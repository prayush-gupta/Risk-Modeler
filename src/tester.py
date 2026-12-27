import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from src.reconcile import InputError, align
from src.reference import drift, profile
from src.schema import convert


def compute_psi(expected, actual, bins=10):
    return drift(
        profile(pd.Series(expected, dtype=float), bins), pd.Series(actual, dtype=float)
    )


def run_model_tester(
    bundle,
    test_df,
    date_col=None,
    target_col=None,
    segment_col=None,
    approve_cutoff_pd=0.2,
    period="M",
    warn=0.10,
    alert=0.25,
    min_sample=30,
    warn_severity="warning",
    alert_severity="critical",
):
    if (
        not 0 <= warn < alert
        or not 0 <= approve_cutoff_pd <= 1
        or period not in ("M", "Q")
        or min_sample < 2
    ):
        raise InputError("Invalid monitoring settings")

    def status(value):
        return "ALERT" if value >= alert else "WARN" if value >= warn else "OK"

    df = test_df.reset_index(drop=True)
    for k in (date_col, segment_col):
        if k and k not in df:
            raise InputError("Missing date or segment column")
    meta = bundle["metadata"]
    x, report = align(
        bundle,
        df,
        meta.get("id_col") if meta.get("id_col") in df else None,
        strict=False,
    )
    rules = (meta.get("data_schema") or {}).get("columns", {})
    processed = set()
    for k, original in [
        (target_col, meta.get("target_col")),
        (date_col, meta.get("date_col")),
        (segment_col, segment_col),
    ]:
        if k in df and original in rules and k not in processed:
            processed.add(k)
            df[k], audit = convert(df[k], rules[original])
            report["conversion_audit"][k] = audit
            if audit["invalid"]:
                report["warnings"].append(
                    dict(
                        code="invalid_outcome"
                        if k == target_col
                        else "invalid_to_missing",
                        feature=k,
                        count=audit["invalid"],
                    )
                )
    warnings = report["warnings"]
    meta = bundle["metadata"]
    ref = bundle["reference"]
    prob = bundle["pipeline"].predict_proba(x)[:, 1]
    psi = drift(ref["score"], prob)
    edges = np.linspace(0, 1, 11)
    distribution = dict(
        labels=[f"{i * 10}–{i * 10 + 10}%" for i in range(10)],
        train_pct=(np.array(ref["hist"]) * 100 / ref["rows"]).tolist(),
        oot_pct=(np.histogram(prob, edges)[0] * 100 / len(df)).tolist(),
    )
    features = []
    for k, p in ref["features"].items():
        value = drift(p, x[k])
        a = p["counts"][-1] * 100 / ref["rows"]
        b = float(x[k].isna().mean() * 100)
        features.append(
            dict(
                feature=k,
                csi=value,
                status=status(value),
                train_mean=p.get("mean"),
                oot_mean=float(x[k].mean()) if "edges" in p and x[k].count() else None,
                train_miss_pct=a,
                oot_miss_pct=b,
                missing_delta_pp=b - a,
            )
        )
    features.sort(key=lambda r: -r["csi"])
    raw = (
        df[target_col]
        if target_col and target_col in df
        else pd.Series(np.nan, index=df.index)
    )
    y = pd.to_numeric(raw, errors="coerce")
    valid = y.isin([0, 1])
    invalid = int((raw.notna() & ~valid).sum())
    if invalid:
        warnings.append(dict(code="invalid_outcome", count=invalid))
    unobserved = int(raw.isna().sum()) - report["conversion_audit"].get(
        target_col, {}
    ).get("invalid", 0)
    if unobserved:
        warnings.append(dict(code="unobserved_outcome", count=unobserved))
    data = pd.DataFrame(dict(pd=prob, y=y.where(valid)))

    def metrics(g):
        obs = g.dropna(subset=["y"])
        labels, scores = obs.y, obs.pd
        return dict(
            count=len(g),
            mean_pd_pct=g.pd.mean() * 100,
            approval_rate_pct=(g.pd <= approve_cutoff_pd).mean() * 100,
            score_psi=drift(ref["score"], g.pd),
            observed_count=len(obs),
            has_target=bool(len(obs)),
            small_sample=len(g) < min_sample or 0 < len(obs) < min_sample,
            observed_bad_rate_pct=labels.mean() * 100 if len(obs) else None,
            observed_defaults=int(labels.sum()) if len(obs) else None,
            expected_defaults=scores.sum() if len(obs) else None,
            roc_auc=roc_auc_score(labels, scores) if labels.nunique() == 2 else None,
            brier_score=((labels - scores) ** 2).mean() if len(obs) else None,
        )

    overall = metrics(data)
    overall.update(n_rows=len(df), mean_pred_pd_pct=overall["mean_pd_pct"], ece=None)
    if overall["small_sample"]:
        warnings.append(dict(code="small_sample", minimum=min_sample))
    if date_col:
        dates = pd.to_datetime(
            df[date_col], format="ISO8601", utc=True, errors="coerce"
        )
        if dates.isna().any():
            warnings.append(
                dict(code="invalid_or_missing_date", count=int(dates.isna().sum()))
            )
        groups = (
            dates.dt.tz_localize(None)
            .dt.to_period(period)
            .astype(str)
            .replace("NaT", "Unknown")
        )
    else:
        groups = [
            f"Batch {i * min(8, max(1, len(df) // 30)) // len(df) + 1}"
            for i in range(len(df))
        ]
    trends = [
        dict(period=str(k), **metrics(g)) for k, g in data.groupby(groups, sort=True)
    ]
    segments = []
    if segment_col:
        for k, g in data.groupby(df[segment_col].astype("string").fillna("(missing)")):
            if len(g) >= 5:
                segments.append(dict(segment=str(k), **metrics(g)))
        peak = max((s["approval_rate_pct"] for s in segments), default=0)
        for seg in segments:
            seg["approval_ratio"] = seg["approval_rate_pct"] / peak if peak else None
        if sum(s["count"] for s in segments) < len(df):
            warnings.append(dict(code="small_segments_suppressed"))
    calibration = None
    sweep = []
    if valid.any():
        obs = data.loc[valid]
        bins = obs.groupby(
            pd.cut(obs.pd, edges, include_lowest=True), observed=True
        ).agg(n=("y", "size"), expected=("pd", "mean"), actual=("y", "mean"))
        overall["ece"] = float(
            np.average(abs(bins.expected - bins.actual), weights=bins.n)
        )
        calibration = dict(
            mean_pred_pct=(100 * bins.expected).tolist(),
            frac_pos_pct=(100 * bins.actual).tolist(),
            counts=bins.n.tolist(),
        )
        for t in range(1, 10):
            cut = t / 10
            prec, rec, f1, _ = precision_recall_fscore_support(
                obs.y, obs.pd > cut, average="binary", zero_division=np.nan
            )
            sweep.append(
                dict(
                    threshold=cut,
                    approval_rate_pct=(prob <= cut).mean() * 100,
                    precision=prec,
                    recall=rec,
                    f1=f1,
                )
            )
    severity = {"WARN": warn_severity, "ALERT": alert_severity}
    alerts = [
        dict(metric=k, value=v, severity=severity[status(v)])
        for k, v in [
            ("prediction_psi", psi),
            *[(r["feature"], r["csi"]) for r in features],
        ]
        if status(v) != "OK"
    ]
    return dict(
        alerts=alerts,
        model_id=meta["model_id"],
        version=meta["version"],
        score_psi=psi,
        psi_status=status(psi),
        score_distribution=distribution,
        csi_table=features,
        trend_analysis=trends,
        overall_metrics=overall,
        calibration=calibration,
        threshold_sweep=sweep,
        segment_breakdown=segments,
        fairness_note="Descriptive approval ratios relative to highest displayed group. Small groups are unstable. No compliance inference.",
        missing_features_in_test=report["missing_added"],
        warnings=warnings,
        schema_alignment=report,
    )
