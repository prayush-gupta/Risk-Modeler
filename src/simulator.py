from __future__ import annotations

import hashlib
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.modeler import pd_to_score
from src.reconcile import InputError, align
from src.storage import encode


def _local_feature_attribution(
    pipe: Pipeline, X_row: pd.DataFrame, top_k: int = 10
) -> tuple[str, list[dict[str, Any]]]:
    """Works across ALL model families (TreeSHAP for trees, coef*x for linear, perturbation fallback otherwise)."""
    try:
        matrix = np.asarray(pipe[:-1].transform(X_row), dtype=float)
        pre = pipe.named_steps["preprocessor"]
        clf = pipe.named_steps["clf"]
        names = []
        for kind, transform, cols in pre.transformers_:
            if not len(cols):
                continue
            if kind == "num":
                names.extend(cols)
                names.extend(
                    cols[i]
                    for i in transform.named_steps["imputer"].indicator_.features_
                )
            elif kind == "cat":
                if "normalize" in transform.named_steps and hasattr(
                    transform.named_steps["normalize"], "indicator_"
                ):
                    cols = [
                        *cols,
                        *[
                            cols[i]
                            for i in transform.named_steps[
                                "normalize"
                            ].indicator_.features_
                        ],
                    ]
                for col, cats in zip(
                    cols, transform.named_steps["ohe"].categories_, strict=True
                ):
                    names.extend([col] * len(cats))
        if hasattr(clf, "coef_"):
            values = clf.coef_[0] * matrix[0]
            method = "linear decision function terms"
        elif isinstance(
            clf,
            (
                lgb.LGBMClassifier,
                XGBClassifier,
                RandomForestClassifier,
                ExtraTreesClassifier,
                GradientBoostingClassifier,
                DecisionTreeClassifier,
            ),
        ):
            import shap

            raw = shap.TreeExplainer(clf).shap_values(matrix)
            if isinstance(raw, list):
                values = raw[1][0]
            elif np.ndim(raw) == 3:
                values = raw[0, :, 1]
            else:
                values = raw[0]
            method = "TreeSHAP positive class " + (
                "probability"
                if isinstance(
                    clf,
                    (
                        RandomForestClassifier,
                        ExtraTreesClassifier,
                        DecisionTreeClassifier,
                    ),
                )
                else "raw margin"
            )
        else:
            raise ValueError()
        totals = {}
        for name, value in zip(names, values, strict=True):
            totals[name] = totals.get(name, 0) + float(value)
    except Exception:
        method = "approximate PD difference when individually masked"
        baseline = pipe.predict_proba(X_row)[0, 1]
        totals = {}
        for name in X_row:
            masked = X_row.copy()
            masked[name] = np.nan
            totals[name] = float(baseline - pipe.predict_proba(masked)[0, 1])
    return method, [
        dict(feature=k, impact=round(v, 6))
        for k, v in sorted(totals.items(), key=lambda i: -abs(i[1]))[:top_k]
    ]


def policy(low, high):
    if not 0 <= low <= high <= 1:
        raise InputError("Expected 0 <= approve <= review <= 1")
    data = dict(approve_max_pd=float(low), review_max_pd=float(high))
    return dict(**data, version=hashlib.sha256(encode(data).encode()).hexdigest()[:16])


def portfolio(probs, low, high):
    spec = policy(low, high)
    decisions = np.where(
        probs <= low, "APPROVE", np.where(probs <= high, "REVIEW", "DECLINE")
    ).tolist()
    return decisions, dict(
        policy=spec,
        decision_counts={
            k: decisions.count(k) for k in ("APPROVE", "REVIEW", "DECLINE")
        },
    )


def simulate_individual_case(
    bundle: dict[str, Any],
    inputs: dict[str, Any],
    threshold: float = 0.50,
    sensitivity_feature: str | None = None,
    strict=False,
) -> dict[str, Any]:
    """Score a single case, compute local feature drivers, and sweep 1D sensitivity curve."""
    meta = bundle["metadata"]
    pipe: Pipeline = bundle["pipeline"]
    expected_cols: list[str] = meta["feature_cols"]
    schema = {s["name"]: s for s in meta["feature_schema"]}
    key = meta.get("id_col")
    row_df, report = align(
        bundle, pd.DataFrame([inputs]), key if key in inputs else None, strict=strict
    )
    spec = policy(threshold, threshold)
    pd_prob = float(pipe.predict_proba(row_df[expected_cols])[0, 1])
    score = pd_to_score(pd_prob)
    pred_class = int(pd_prob > threshold)

    method, drivers = _local_feature_attribution(pipe, row_df[expected_cols], top_k=10)

    # 1D What-If sensitivity curve across selected numeric feature
    sensitivity_curve: dict[str, Any] | None = None
    if (
        sensitivity_feature
        and sensitivity_feature in schema
        and schema[sensitivity_feature]["kind"] == "numeric"
    ):
        f_min = float(schema[sensitivity_feature]["min"])
        f_max = float(schema[sensitivity_feature]["max"])
        if f_max > f_min:
            grid_vals = np.linspace(f_min, f_max, 25)
            sweep_df = pd.concat(
                [row_df[expected_cols]] * len(grid_vals), ignore_index=True
            )
            sweep_df[sensitivity_feature] = grid_vals
            sweep_pds = pipe.predict_proba(sweep_df)[:, 1]
            sensitivity_curve = {
                "feature": sensitivity_feature,
                "x_values": [round(float(v), 3) for v in grid_vals],
                "pd_pct": [round(float(p) * 100.0, 2) for p in sweep_pds],
                "current_x": inputs.get(sensitivity_feature),
                "current_pd_pct": round(pd_prob * 100.0, 2),
            }

    return {
        "application_id": inputs.get(meta.get("id_col")),
        "pd_probability": pd_prob,
        "pd_pct": round(pd_prob * 100.0, 2),
        "credit_score": score,
        "predicted_class": pred_class,
        "threshold": threshold,
        "drivers": drivers,
        "explanation_method": method,
        "causal": False,
        "schema_alignment": report,
        "warnings": report["warnings"],
        "policy": spec,
        "sensitivity_curve": sensitivity_curve,
    }


def simulate_bulk_cases(
    bundle: dict[str, Any],
    bulk_df: pd.DataFrame,
    id_col: str | None = None,
    approve_max_pd: float = 0.20,
    review_max_pd: float = 0.35,
    policies=(),
) -> dict[str, Any]:
    """
    Schema-aligned batch executor (refactored from model_scoring()):
    - Adds missing training columns as NaN/imputed
    - Ignores unseen columns
    - Scores all rows & generates bulk visual distributions + downloadable CSV
    """
    meta = bundle["metadata"]
    pipe: Pipeline = bundle["pipeline"]
    id_col = id_col or (meta["id_col"] if meta["id_col"] in bulk_df else None)
    X_score, report = align(bundle, bulk_df, id_col)
    probs = pipe.predict_proba(X_score)[:, 1]
    scores = [pd_to_score(float(p)) for p in probs]
    decisions, base = portfolio(probs, approve_max_pd, review_max_pd)
    scenarios = [portfolio(probs, **spec)[1] for spec in policies]
    # PD Histogram (10 buckets)
    edges = np.linspace(0.0, 1.0, 11)
    hist_cnt, _ = np.histogram(probs, bins=edges)
    pd_histogram = {
        "labels": [
            f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%" for i in range(10)
        ],
        "counts": hist_cnt.tolist(),
    }

    dec_counts = {
        "APPROVE": decisions.count("APPROVE"),
        "REVIEW": decisions.count("REVIEW"),
        "DECLINE": decisions.count("DECLINE"),
    }

    id_vals = (
        bulk_df[id_col].astype(str).tolist()
        if id_col and id_col in bulk_df.columns
        else [str(i) for i in range(len(bulk_df))]
    )

    preview_rows = [
        {
            "row_index": i,
            "record_id": id_vals[i],
            "pd_pct": round(float(probs[i]) * 100.0, 2),
            "credit_score": scores[i],
            "decision": decisions[i],
        }
        for i in range(min(150, len(bulk_df)))
    ]

    export_df = pd.DataFrame(
        {
            "record_id": [
                ("'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v)
                for v in id_vals
            ]
        }
    )
    export_df["predicted_pd"] = np.round(probs, 4)
    export_df["credit_score"] = scores
    export_df["decision"] = decisions

    return {
        "model_id": meta["model_id"],
        "total_rows": len(bulk_df),
        "schema_alignment": report,
        "warnings": report["warnings"],
        "policy": base["policy"],
        "scenarios": scenarios,
        "summary": {
            "mean_pd_pct": round(float(np.mean(probs)) * 100.0, 2),
            "median_pd_pct": round(float(np.median(probs)) * 100.0, 2),
            "mean_score": round(float(np.mean(scores)), 1),
            "decision_counts": dec_counts,
        },
        "pd_histogram": pd_histogram,
        "preview_rows": preview_rows,
        "export_csv": export_df.to_csv(index=False),
    }
