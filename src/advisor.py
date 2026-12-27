from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any


def _call_llm(
    system_prompt: str,
    user_prompt: str,
    llm_cfg: dict[str, Any] | None = None,
) -> tuple[str | None, str]:
    """
    Attempt Ollama or OpenAI-compatible chat completion using stdlib urllib.
    Returns (response_text_or_None, source_label). Never crashes if LLM is offline.
    """
    provider = os.getenv("LLM_PROVIDER", "builtin").lower()
    if (llm_cfg or {}).get("provider") == "builtin":
        provider = "builtin"
    model = os.getenv("LLM_MODEL", "llama3.1")
    ollama_url = "http://127.0.0.1:11434"
    api_key = os.getenv("OPENAI_API_KEY", "")
    if provider == "builtin":
        return None, "built-in-advisor"

    # Try OpenAI-compatible endpoint if configured with a key
    if provider == "openai" and api_key:
        endpoint = "https://api.openai.com/v1/chat/completions"
        req_body = json.dumps(
            {
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=req_body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip(), "openai-api"
        except Exception:
            pass

    # Try local Ollama
    if provider == "ollama":
        endpoint = f"{ollama_url}/api/chat"
        req_body = json.dumps(
            {
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data.get("message", {}).get("content", "").strip()
                if content:
                    return content, f"ollama:{model}"
        except Exception:
            pass

    return None, "built-in-advisor"


def advise_modeling_setup(
    eda: dict[str, Any], llm_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Analyze EDA profile and recommend risk-sound modeling setup + plain-English explanation."""
    profiles = eda.get("column_profiles", [])
    rows = int(eda.get("rows", 0))
    high_corr = eda.get("correlation", {}).get("high_pairs", [])

    # Smart deterministic recommendations from actual data
    id_col = next((p["name"] for p in profiles if re.search(r"(^|[ _-])id$", p["name"], re.I)), None)
    date_col = next((p["name"] for p in profiles if "date" in p["name"].lower()), None)
    target_col = next(
        (
            p["name"]
            for p in profiles
            if p["name"].lower() in ("default", "target", "bad", "label", "is_default")
        ),
        next((p["name"] for p in profiles if p["nunique"] == 2), ""),
    )

    protected_keywords = (
        "gender",
        "sex",
        "race",
        "religion",
        "nationality",
        "marital",
        "phone",
        "telephone",
        "email",
        "name",
    )
    exclude_cols = [
        p["name"]
        for p in profiles
        if p["name"] not in (id_col, target_col, date_col)
        and any(kw in p["name"].lower() for kw in protected_keywords)
    ]

    # Pick miss_max high enough not to accidentally drop useful balance fields with 25-35% missingness
    miss_pcts = [p["missing_pct"] for p in profiles if p["missing_pct"] < 70.0]
    rec_miss = 35 if any(25.0 <= m <= 35.0 for m in miss_pcts) else 30
    rec_corr = 0.65 if len(high_corr) > 0 else 0.75
    rec_vif = len(high_corr) >= 2
    rec_split = "Chronological" if date_col else "Random"
    rec_models = ["LR", "LGBM", "XGB", "RNF"] if rows >= 400 else ["LR", "RNF", "GBM"]

    structured = {
        "id_col": id_col or "",
        "target_col": target_col or "",
        "date_col": date_col or "",
        "exclude_cols": exclude_cols,
        "miss_max": rec_miss,
        "corr_max": rec_corr,
        "vif_check": rec_vif,
        "scaling": False,
        "split_mode": rec_split,
        "models": rec_models,
        "tune_preset": "balanced",
    }

    # Build plain-English fallback bullets
    bullets = [
        f"Dataset has {rows:,} records across {eda.get('cols', 0)} columns."
        + (
            f" Chronological validation using '{date_col}' is recommended so the model is tested on newer cases rather than random leakage."
            if date_col
            else " Random stratified splitting is recommended since no date column was detected."
        ),
        f"Protected / PII fields detected ({', '.join(exclude_cols)}): review exclusions and proxy risks."
        if exclude_cols
        else "No obvious protected/PII columns detected to exclude.",
        f"Setting Max Missingness to {rec_miss}% keeps informative fields with partial gaps while dropping mostly empty columns.",
        (
            f"Detected {len(high_corr)} correlated numeric pair(s) (top: {high_corr[0]['col1']} & {high_corr[0]['col2']} at r={high_corr[0]['corr']}). Enabling Correlation Pruning ({rec_corr}) + VIF removes redundant signals."
            if high_corr
            else f"No severe multicollinearity detected; Correlation Cutoff {rec_corr} is safe."
        ),
        "Recommended model mix: Logistic Regression (transparent regulatory baseline) alongside LightGBM & XGBoost (strongest nonlinear risk capture).",
    ]

    sys_p = "You are a senior Credit Risk & Applied AI Advisor explaining ML configuration in clear, concise plain English to non-technical Risk Officers. No jargon without explaining it."
    usr_p = (
        f"Summarize in 4 short plain-English bullet points why these settings fit this dataset:\n"
        f"Rows: {rows}, Cols: {eda.get('cols')}, High-corr pairs: {len(high_corr)}, "
        f"Excluded protected count: {len(exclude_cols)}, Missing max: {rec_miss}%, Split: {rec_split}, Models: {rec_models}."
    )
    llm_text, source = _call_llm(sys_p, usr_p, llm_cfg)

    return {
        "source": source,
        "recommendations": structured,
        "rationale": bullets,
        "advice_markdown": llm_text
        if llm_text
        else "\n".join(f"• {b}" for b in bullets),
    }


PARAM_HELP_BANK: dict[str, str] = {
    "missingness": "Max Missing % decides when a column has too many blanks to be trustworthy. Example: at 35%, any field missing in more than 35% of applications is automatically removed before training.",
    "correlation": "Max Correlation removes duplicate/overlapping signals (e.g., Loan Amount and Monthly Installment moving together). Lowering it (0.60) keeps only the strongest clean driver so the model stays stable.",
    "vif": "VIF (Variance Inflation Factor) catches hidden overlap across 3+ columns at once. Turning it ON is helpful for Logistic Regression scorecards so risk weights don't flip signs.",
    "scaling": "StandardScaler centers numeric features and scales by standard deviation. Tree models (LightGBM, XGBoost, Random Forest) don't need it, while Logistic Regression & Neural Nets automatically use it.",
    "tuning": "Optuna tests settings such as tree depth and learning rate for each chosen model. It uses earlier validation scores to guide later trials. Compare the tuned model with its baseline and check the training–validation AUC gap for signs of overfitting. Improvement is not guaranteed.",
    "psi": "PSI (Population Stability Index) measures if today's applicants look different from the applicants the model was trained on. Below 0.10 = Healthy; 0.10–0.25 = Monitor; Above 0.25 = Significant shift (review cutoffs or retrain).",
    "ks": "KS Statistic measures how cleanly the model separates defaulters from good borrowers. In retail/SME credit, 25–35% is solid and 40%+ is strong separation.",
}


def explain_parameter(
    topic: str, context: str = "", llm_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    key = topic.lower().strip()
    fallback = PARAM_HELP_BANK.get(
        key,
        "This setting controls how the model cleans data, prevents overfitting, or checks stability in production.",
    )

    sys_p = "Explain this risk modeling concept in 2-3 clear sentences for a non-technical Credit Risk Manager. Use a concrete lending example."
    usr_p = f"Topic: {key if key in PARAM_HELP_BANK else 'model validation'}."
    llm_text, source = _call_llm(sys_p, usr_p, llm_cfg)

    return {
        "topic": topic,
        "source": source,
        "explanation": llm_text if llm_text else fallback,
    }


def advise_tester_results(
    tester_res: dict[str, Any], llm_cfg: dict[str, Any] | None = None
) -> dict[str, Any]:
    psi = float(tester_res.get("score_psi", 0.0))
    status = tester_res.get("psi_status", "OK")
    om = tester_res.get("overall_metrics", {})
    csi_top = [c for c in tester_res.get("csi_table", []) if c["status"] != "OK"][:3]

    if status == "ALERT":
        headline = "Action Required: Significant Portfolio Drift Detected"
        rec = "Applicant risk profiles have shifted materially from the training baseline. Investigate feature shifts and independently validate performance."
    elif status == "WARN":
        headline = "Watchlist: Moderate Shift in Incoming Population"
        rec = "Monitor approval rates and early delinquency over the next 2–4 weeks before relaxing credit policy."
    else:
        headline = "Score PSI within configured tolerance"
        rec = "Review outcomes separately before drawing conclusions about performance."

    drift_names = (
        ", ".join(f"{c['feature']} (CSI {c['csi']})" for c in csi_top)
        if csi_top
        else "none"
    )
    fallback_memo = (
        f"• Verdict: {headline} (Score PSI = {psi:.3f}).\n"
        f"• Top Drifted Inputs: {drift_names}.\n"
        f"• Prediction summary: Mean Predicted PD = {om.get('mean_pred_pd_pct', '—')}%"
        + (
            f" vs. Observed Bad Rate = {om.get('observed_bad_rate_pct')}% (Test AUC = {om.get('roc_auc')}).\n"
            if om.get("has_target")
            else ".\n"
        )
        + f"• Recommended Next Step: {rec}"
    )

    sys_p = "You are a Chief Risk Officer's AI Advisor. Write a crisp 3-bullet executive memo interpreting model validation, PSI drift, and feature stability."
    usr_p = (
        f"Score PSI: {psi} ({status}). Overall metrics: {om}. "
        f"Drifted features: count {len(csi_top)}. Trend periods: {len(tester_res.get('trend_analysis', []))}."
    )
    llm_text, source = _call_llm(sys_p, usr_p, llm_cfg)

    return {
        "source": source,
        "headline": headline,
        "status": status,
        "recommendation": rec,
        "memo": llm_text if llm_text else fallback_memo,
    }
