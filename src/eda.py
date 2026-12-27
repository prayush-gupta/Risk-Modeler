from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd


def parse_duration_to_months(val: Any) -> float:
    """Convert strings like '13 years' -> 156.0, '5 months' -> 5.0."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().lower()
    if not s:
        return np.nan
    if isinstance(val, (float, int, np.number)):
        return float(val) if np.isfinite(val) and val >= 0 else np.nan
    match = re.fullmatch(r"([0-9]+(?:[.][0-9]+)?)\s*(years?|yrs?|y|months?|mos?|m)?(?:\s*([0-9]+)\s*(?:months?|mos?|m))?", s)
    if not match:
        return np.nan
    amount, unit, extra = match.groups()
    years = (unit or "").startswith("y")
    if extra and not years:
        return np.nan
    months = float(amount) * (12 if years else 1) + float(extra or 0)
    return months if np.isfinite(months) else np.nan


def apply_duration_conversion(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = out[col].apply(parse_duration_to_months)
    return out


def flatten_bureau_json(raw_json_text: str, subscriber_filter: str = "") -> pd.DataFrame:
    """
    Generic Credit Bureau JSON -> flat feature table flattener
    (mirrors fairmoney_feature_engg logic cleanly without hardcoded paths).
    """
    payload = json.loads(raw_json_text)
    if isinstance(payload, dict):
        payload = [payload]

    rows: list[dict[str, Any]] = []
    for item in payload:
        app_id = item.get("application_id", item.get("app_id"))
        credit = item.get("data", {}).get("consumerfullcredit") or item.get("data", {}).get("consumer_full_credit") or item

        enquiries = credit.get("enquiryhistorytop") or credit.get("enquiry_history") or []
        agreements = credit.get("creditagreementsummary") or credit.get("credit_agreements") or []
        pay_hist = credit.get("accountmonthlypaymenthistory") or credit.get("monthly_payment_history") or []
        contacts = credit.get("telephonehistory") or credit.get("contact_history") or []

        tot_enq = len(enquiries)
        spec_enq = sum(
            1 for e in enquiries
            if subscriber_filter and (e.get("subscribername") == subscriber_filter or e.get("subscriber_name") == subscriber_filter)
        )
        tot_agg = len(agreements)
        open_agg = sum(1 for a in agreements if str(a.get("accountstatus") or a.get("account_status")).lower() == "open")

        worst_del = 0
        for ph in pay_hist:
            dpd_source = ph.get("monthly_dpd") if isinstance(ph.get("monthly_dpd"), dict) else ph
            for m in range(1, 25):
                raw_v = dpd_source.get(f"m{m:02d}")
                if raw_v in (None, "", "#"):
                    continue
                try:
                    worst_del = max(worst_del, int(raw_v))
                except (ValueError, TypeError):
                    continue

        phones = set()
        for c in contacts:
            p = c.get("mobiletelephonenumber") or c.get("phone_token")
            if p and p not in ("XXX", "MASKED"):
                phones.add(str(p))

        summary = credit.get("creditaccountsummary") or credit.get("credit_account_summary") or {}
        rating = credit.get("accountrating") or credit.get("account_rating") or {}

        row: dict[str, Any] = {
            "application_id": str(app_id) if app_id is not None else None,
            "tot_enq_count": tot_enq,
            "specific_enq_count": spec_enq,
            "tot_agg_count": tot_agg,
            "open_agg_count": open_agg,
            "worst_del_24m": worst_del,
            "tel_cnt": len(phones),
        }
        for k, v in {**rating, **summary}.items():
            if isinstance(v, (int, float)):
                row[k] = v
            elif isinstance(v, str):
                cleaned = v.replace(",", "").strip()
                try:
                    row[k] = float(cleaned)
                except ValueError:
                    continue
        rows.append(row)

    return pd.DataFrame(rows)


def generate_demo_credit_dataframe(n_rows: int = 1000, seed: int = 42, drift: float = 0.0) -> pd.DataFrame:
    """Optional 1-click synthetic tabular dataset so anyone cloning the repo can test immediately."""
    rng = np.random.default_rng(seed)
    ages = np.clip(rng.normal(37 - 2 * drift, 10, n_rows), 20, 72).astype(int)
    checking = np.where(rng.random(n_rows) > 0.25, np.round(rng.normal(140 - 90 * drift, 220, n_rows), 1), np.nan)
    savings = np.where(rng.random(n_rows) > 0.18, np.round(np.exp(rng.normal(4.6 - 0.3 * drift, 1.4, n_rows)), 1), np.nan)
    duration = rng.choice([6, 12, 18, 24, 36, 48], size=n_rows, p=[0.1, 0.3, 0.2, 0.2, 0.15, 0.05])
    amount = np.round(np.exp(rng.normal(7.9 + 0.15 * drift, 0.6, n_rows)), 0)
    emp_months = np.clip(rng.exponential(55, n_rows), 1, 260).astype(int)
    res_months = np.clip(rng.exponential(65, n_rows), 1, 280).astype(int)
    inst_rate = rng.choice([1, 2, 3, 4], size=n_rows)
    existing_credits = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.55, 0.30, 0.10, 0.05])
    worst_del = rng.choice([0, 15, 30, 60, 90], size=n_rows, p=[0.65 - 0.1 * min(drift, 1), 0.15, 0.10, 0.06, 0.04 + 0.1 * min(drift, 1)])
    enq_count = np.clip(rng.poisson(3.0 + 2.5 * drift, n_rows), 0, 18)

    purpose = rng.choice(["radio/tv", "car_new", "car_used", "furniture", "business", "education"], size=n_rows)
    housing = rng.choice(["own", "rent", "free"], size=n_rows, p=[0.60, 0.28, 0.12])
    credit_history = rng.choice(["repaid", "critical", "delayed", "fully_repaid"], size=n_rows, p=[0.50, 0.28, 0.12, 0.10])
    gender = rng.choice(["male", "female"], size=n_rows, p=[0.55, 0.45])
    dates = pd.date_range("2025-01-01", periods=n_rows, freq="6h").strftime("%Y-%m-%d").tolist()

    chk_filled = np.where(np.isnan(checking), 0.0, checking)
    sav_filled = np.where(np.isnan(savings), 50.0, savings)
    logit = (
        -1.5
        + 0.65 * drift
        - 0.002 * chk_filled
        - 0.0012 * sav_filled
        + 0.018 * duration
        + 0.22 * (inst_rate - 2)
        + 0.025 * worst_del
        + 0.12 * np.maximum(0, enq_count - 4)
        - 0.005 * np.minimum(emp_months, 120)
        + np.where(housing == "rent", 0.35, 0.0)
        + np.where(credit_history == "delayed", 0.45, 0.0)
        + rng.normal(0, 0.55, n_rows)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    default = (rng.random(n_rows) < prob).astype(int)

    return pd.DataFrame(
        {
            "app_id": np.arange(1000, 1000 + n_rows),
            "app_date": dates,
            "checking_balance": checking,
            "savings_balance": savings,
            "months_loan_duration": duration,
            "amount": amount,
            "employment_months": emp_months,
            "residence_months": res_months,
            "installment_rate": inst_rate,
            "existing_credits": existing_credits,
            "worst_del_24m": worst_del,
            "tot_enq_count": enq_count,
            "age": ages,
            "purpose": purpose,
            "housing": housing,
            "credit_history": credit_history,
            "gender": gender,
            "default": default,
        }
    )


def compute_eda_summary(df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
    """Generate full data profiling & chart payloads for the Data Analysis UI."""
    warnings = quality_warnings(df, target_col)
    df = df.replace([np.inf, -np.inf], np.nan)
    n_rows, n_cols = df.shape
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    col_profiles: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        miss_cnt = int(s.isna().sum())
        miss_pct = round(100.0 * miss_cnt / max(n_rows, 1), 2)
        prof: dict[str, Any] = {
            "name": col,
            "dtype": str(s.dtype),
            "kind": "numeric" if col in num_cols else "categorical",
            "missing_count": miss_cnt,
            "missing_pct": miss_pct,
            "nunique": int(s.nunique(dropna=True)),
        }
        if col in num_cols and s.dropna().shape[0] > 0:
            prof.update(
                {
                    "mean": round(float(s.mean()), 3),
                    "std": round(float(s.std()), 3) if s.nunique(dropna=True) > 1 else 0.0,
                    "min": round(float(s.min()), 3),
                    "median": round(float(s.median()), 3),
                    "max": round(float(s.max()), 3),
                }
            )
        else:
            top_vals = s.dropna().astype(str).value_counts().head(3).to_dict()
            prof["top_values"] = top_vals
        col_profiles.append(prof)

    # Target summary (if binary target selected)
    target_dist = None
    if target_col and target_col in df.columns:
        vc = df[target_col].dropna().value_counts().to_dict()
        target_dist = {str(int(k)) if k in (0,1) else str(k): int(v) for k, v in vc.items()}

    # Correlation matrix across top 15 numeric columns (by variance/completeness)
    corr_cols = [c for c in num_cols if c != target_col and df[c].nunique(dropna=True) > 1][:16]
    corr_payload: dict[str, Any] = {"columns": [], "matrix": [], "high_pairs": []}
    if len(corr_cols) >= 2:
        cmat = df[corr_cols].corr().fillna(0.0).round(3)
        corr_payload["columns"] = corr_cols
        corr_payload["matrix"] = cmat.values.tolist()
        pairs = []
        for i in range(len(corr_cols)):
            for j in range(i + 1, len(corr_cols)):
                val = float(cmat.iloc[i, j])
                if abs(val) >= 0.35:
                    pairs.append({"col1": corr_cols[i], "col2": corr_cols[j], "corr": val})
        pairs.sort(key=lambda p: abs(p["corr"]), reverse=True)
        corr_payload["high_pairs"] = pairs[:15]

    # Histograms for top 8 numeric columns
    histograms: list[dict[str, Any]] = []
    for col in [c for c in num_cols if c != target_col][:8]:
        vals = df[col].dropna().to_numpy(dtype=float)
        if len(vals) < 2 or np.std(vals) == 0:
            continue
        counts, edges = np.histogram(vals, bins=12)
        labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]
        histograms.append({"column": col, "labels": labels, "counts": counts.tolist()})

    # Categorical breakdown vs Target bad rate
    cat_breakdowns: list[dict[str, Any]] = []
    has_binary_target = (
        target_col
        and target_col in df.columns
        and set(df[target_col].dropna().unique()).issubset({0, 1})
    )
    for col in cat_cols[:8]:
        if df[col].nunique(dropna=True) > 25:
            continue
        temp = pd.DataFrame({"cat": df[col].astype("string").fillna("MISSING")})
        if has_binary_target:
            temp["target"] = df[target_col].astype(float)
            grp = temp.groupby("cat", as_index=False).agg(count=("cat", "count"), bad_rate=("target", "mean"))
            grp["bad_rate_pct"] = (grp["bad_rate"] * 100.0).round(2)
        else:
            grp = temp.groupby("cat", as_index=False).agg(count=("cat", "count"))
            grp["bad_rate_pct"] = None
        grp = grp.sort_values("count", ascending=False).head(10)
        cat_breakdowns.append(
            {
                "column": col,
                "categories": grp["cat"].tolist(),
                "counts": grp["count"].astype(int).tolist(),
                "bad_rate_pct": grp["bad_rate_pct"].astype(object).where(grp["bad_rate_pct"].notna(), None).tolist(),
            }
        )

    preview = df.head(15).replace({np.nan: None}).to_dict(orient="records")

    return {
        "quality_warnings": warnings,
        "rows": int(n_rows),
        "cols": int(n_cols),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "column_profiles": col_profiles,
        "target_distribution": target_dist,
        "correlation": corr_payload,
        "histograms": histograms,
        "categorical_breakdowns": cat_breakdowns,
        "preview": preview,
    }

def quality_warnings(df, target=None, date=None):
    """Review prompts only. No variable selection or target repair."""
    warnings = []

    def flag(issue, action, col=None, count=None):
        warnings.append(dict(issue=issue, column=col, count=count, action=action))

    duplicates = int(df.duplicated().sum())
    if duplicates:
        flag("duplicates", "Check repeated records and group by entity before splitting.", count=duplicates)
    y = None
    if target in df:
        y = pd.to_numeric(df[target], errors="coerce")
        if not y.isin([0, 1]).all() or y.nunique() != 2:
            flag("invalid_target", "Supply complete 0/1 labels with both classes.", target)
        elif y.value_counts(normalize=True).min() < .1:
            flag("imbalance", "Inspect event counts, average precision and recall.", target)
        if y.isin([0, 1]).sum() < 100 or min((y == i).sum() for i in (0, 1)) < 20:
            flag("small_sample", "Collect more events and check fold variability.", target)
    for col, s in df.items():
        name = col.lower()
        clean = s.dropna()
        n = clean.nunique()
        if s.isna().any():
            flag("missing", "Check missingness at decision time.", col, int(s.isna().sum()))
        if n <= 1:
            flag("constant", "Verify data extraction.", col)
        elif clean.value_counts(normalize=True).max() >= .99:
            flag("near_constant", "Check support for rare values.", col)
        if col == target:
            continue
        if name == "id" or name.endswith(("_id", "uuid")) or (n > 20 and n == len(clean) and not pd.api.types.is_float_dtype(s)):
            flag("identifier", "Check uniqueness and exclude record keys.", col)
        if name in ("age", "sex", "race") or re.search("gender|religion|ethnic|nationality|disability|marital", name):
            flag("sensitive", "Review permitted use and fairness with governance.", col)
        if re.search("default|outcome|charge.?off|recover|write.?off|post_|collection", name):
            flag("post_outcome", "Confirm availability before the prediction date.", col)
        if col == date or "date" in name:
            invalid = pd.to_datetime(clean.astype(str), format="mixed", utc=True, errors="coerce").isna().sum()
            if invalid:
                flag("invalid_date", "Use unambiguous ISO dates.", col, int(invalid))
        if not pd.api.types.is_numeric_dtype(s) and n > 50:
            flag("high_cardinality", "Review rare levels or use category grouping.", col)
        num = pd.to_numeric(clean, errors="coerce").astype(float)
        if len(clean) and num.notna().mean() >= .9 and not np.isfinite(num).all():
            flag("invalid_numeric", "Verify units, nonfinite values and parsing.", col, int((~np.isfinite(num)).sum()))
        if y is not None and n == 2 and y.nunique() == 2 and len(clean) == len(s):
            if y.groupby(s, observed=True).nunique().max() == 1:
                flag("target_proxy", "Check for a copy or inversion of the outcome.", col)
        if len(num) and num.notna().all() and np.isfinite(num).all():
            low, high = num.quantile([.25, .75])
            if high > low and ((num < low-3*(high-low)) | (num > high+3*(high-low))).any():
                flag("extreme_values", "Verify units and tails before considering caps.", col)
    return warnings
