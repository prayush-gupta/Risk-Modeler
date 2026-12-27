from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from src.registry import save_model_to_registry, load_model_bundle, list_registered_models
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from time import perf_counter
from copy import deepcopy
from sklearn.compose import make_column_selector
from src.tuning import search
from src.evaluation import metrics, compute_ks_and_curves, recommend, CalibratedClassifier
from src.validation import partitions
from src.eda import quality_warnings
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBClassifier

from src.schema import IDS, Treatment, configure, fitted_treatment, resolve


ROOT = Path(__file__).resolve().parent.parent
# ---------------------------------------------------------------------------
# LEAK-FREE PREPROCESSING TRANSFORMERS (Fit on Train Only)
# ---------------------------------------------------------------------------

class MissingAndVarianceFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_missing_pct: float = 30.0) -> None:
        self.max_missing_pct = max_missing_pct
        self.keep_cols_: list[str] = []
        self.dropped_cols_: dict[str, str] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> MissingAndVarianceFilter:
        self.keep_cols_ = []
        self.dropped_cols_ = {}
        n_rows = max(len(X), 1)
        for col in X.columns:
            miss_pct = 100.0 * float(X[col].isna().sum()) / n_rows
            if miss_pct > self.max_missing_pct:
                self.dropped_cols_[col] = f"missing={miss_pct:.1f}%"
            elif X[col].dropna().nunique() <= 1:
                self.dropped_cols_[col] = "constant"
            else:
                self.keep_cols_.append(col)
        if not self.keep_cols_:
            raise ValueError("No features remain after missingness and constant filtering.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.keep_cols_].copy()


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Exact rank-frequency + avg-correlation tie-break logic from Automated Modeler V6."""

    def __init__(self, max_corr: float = 0.60) -> None:
        self.max_corr = max_corr
        self.drop_cols_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> CorrelationPruner:
        num_df = X.select_dtypes(include=[np.number])
        if num_df.shape[1] < 2:
            self.drop_cols_ = []
            return self

        cmat = num_df.corr(method="spearman", min_periods=3).abs().fillna(0.0)
        avg_corr = cmat.mean(axis=1)
        cols = list(cmat.columns)

        pairs: list[tuple[str, str]] = []
        freq: dict[str, int] = {c: 0 for c in cols}
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if cmat.iloc[i, j] > self.max_corr:
                    c1, c2 = cols[i], cols[j]
                    pairs.append((c1, c2))
                    freq[c1] += 1
                    freq[c2] += 1

        dropped: set[str] = set()
        for c1, c2 in pairs:
            if c1 in dropped or c2 in dropped:
                continue
            if freq[c1] > freq[c2]:
                dropped.add(c1)
            elif freq[c2] > freq[c1]:
                dropped.add(c2)
            elif avg_corr[c1] >= avg_corr[c2]:
                dropped.add(c1)
            else:
                dropped.add(c2)

        self.drop_cols_ = sorted(dropped)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[c for c in self.drop_cols_ if c in X.columns]).copy()


class VIFPruner(BaseEstimator, TransformerMixin):
    def __init__(self, max_vif: float = 5.0, enabled: bool = False) -> None:
        self.max_vif = max_vif
        self.enabled = enabled
        self.drop_cols_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> VIFPruner:
        self.drop_cols_ = []
        if not self.enabled:
            return self
        num_df = X.select_dtypes(include=[np.number]).astype(float)
        num_df = num_df.fillna(num_df.median(numeric_only=True)).fillna(0.0)
        keep_vars = [c for c in num_df.columns if num_df[c].std() > 0]
        dropped: list[str] = []

        while len(keep_vars) > 1:
            mat = num_df[keep_vars].to_numpy(dtype=float)
            mat = (mat - mat.mean(axis=0)) / mat.std(axis=0)
            with np.errstate(divide="ignore"):
                vifs = [float(variance_inflation_factor(mat, i)) for i in range(mat.shape[1])]
            if np.isnan(vifs).any():
                raise ValueError("Undefined VIF. Check numeric scales and sample size.")
            max_val = max(vifs)
            if max_val > self.max_vif:
                worst = keep_vars[vifs.index(max_val)]
                keep_vars.remove(worst)
                dropped.append(worst)
            else:
                break

        self.drop_cols_ = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=[c for c in self.drop_cols_ if c in X.columns]).copy()


# ---------------------------------------------------------------------------
# MODEL CATALOG, DEFAULT HYPERPARAMETERS & TUNING GRIDS
# ---------------------------------------------------------------------------

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "LGBM": {
        "label": "LightGBM",
        "defaults": {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20},
        "tune_grid": {
            "num_leaves": [15, 25, 31, 50, 75],
            "min_child_samples": [10, 20, 40, 60],
            "learning_rate": [0.02, 0.05, 0.1],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0.0, 0.5, 1.0, 5.0],
        },
    },
    "XGB": {
        "label": "XGBoost",
        "defaults": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.85, "colsample_bytree": 0.85},
        "tune_grid": {
            "n_estimators": [150, 250, 400],
            "max_depth": [3, 4, 5, 7],
            "min_child_weight": [1, 3, 6],
            "learning_rate": [0.02, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0],
            "reg_alpha": [0.0, 0.01, 0.1, 1.0],
        },
    },
    "RNF": {
        "label": "Random Forest",
        "defaults": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 3},
        "tune_grid": {
            "n_estimators": [200, 400, 600],
            "max_depth": [6, 10, 16, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 3, 6],
            "max_features": ["sqrt", 0.5, 0.8],
        },
    },
    "GBM": {
        "label": "Gradient Boosting",
        "defaults": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3},
        "tune_grid": {
            "n_estimators": [100, 150, 250],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "subsample": [0.8, 1.0],
        },
    },
    "ET": {
        "label": "Extra Trees",
        "defaults": {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 3},
        "tune_grid": {
            "n_estimators": [200, 400],
            "max_depth": [6, 10, 16, None],
            "min_samples_leaf": [1, 3, 6],
        },
    },
    "LR": {
        "label": "Logistic Regression",
        "defaults": {"C": 1.0, "max_iter": 1000},
        "tune_grid": {"C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
    },
    "DT": {
        "label": "Decision Tree",
        "defaults": {"max_depth": 6, "min_samples_leaf": 8},
        "tune_grid": {"max_depth": [3, 5, 7, 10], "min_samples_leaf": [2, 5, 10, 20]},
    },
    "MLPC": {
        "label": "Neural Net (MLP)",
        "defaults": {"hidden_layer_sizes": [64, 32], "max_iter": 300, "alpha": 0.001},
        "tune_grid": {"alpha": [0.0001, 0.001, 0.01, 0.1]},
    },
    "LDA": {
        "label": "Linear Discriminant",
        "defaults": {},
        "tune_grid": {"solver": ["lsqr"], "shrinkage": ["auto", 0.05, 0.1, 0.25, 0.5]},
    },
    "NB": {
        "label": "Gaussian Naive Bayes",
        "defaults": {},
        "tune_grid": {"var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3]},
    },
    "AB": {
        "label": "AdaBoost",
        "defaults": {"n_estimators": 100, "learning_rate": 0.1},
        "tune_grid": {"n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1, 0.5, 1.0]},
    },
}


def _build_estimator(code: str, params: dict[str, Any], seed: int) -> Any:
    p = {**MODEL_CATALOG[code]["defaults"], **params}
    if code == "LGBM":
        return lgb.LGBMClassifier(**p, subsample_for_bin=5000, random_state=seed, verbose=-1, n_jobs=2)
    if code == "XGB":
        return XGBClassifier(**p, eval_metric="logloss", random_state=seed, n_jobs=2)
    if code == "RNF":
        return RandomForestClassifier(**p, random_state=seed, n_jobs=2)
    if code == "GBM":
        return GradientBoostingClassifier(**p, random_state=seed)
    if code == "ET":
        return ExtraTreesClassifier(**p, random_state=seed, n_jobs=2)
    if code == "LR":
        return LogisticRegression(**p, random_state=seed)
    if code == "DT":
        return DecisionTreeClassifier(**p, random_state=seed)
    if code == "MLPC":
        hls = tuple(p.pop("hidden_layer_sizes", [64, 32]))
        return MLPClassifier(hidden_layer_sizes=hls, **p, random_state=seed)
    if code == "LDA":
        return LinearDiscriminantAnalysis(**p)
    if code == "NB":
        return GaussianNB(**p)
    if code == "AB":
        return AdaBoostClassifier(**p, random_state=seed)
    raise ValueError(f"Unknown model code: {code}")


def _categories(frame):
    return frame.astype("string").radd("value:").fillna("missing").astype(object)


def _build_preprocessor(apply_scaling, min_frequency, rules):
    num_cols = make_column_selector(dtype_include=np.number)
    cat_cols = make_column_selector(dtype_exclude=np.number)
    num_steps: list[tuple[str, Any]] = [
        ("imputer", Treatment(rules, True)),
    ]
    if apply_scaling:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("normalize", Treatment(rules, False)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency, sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _extract_feature_importances(pipe: Pipeline) -> list[dict[str, Any]]:
    pre: ColumnTransformer = pipe.named_steps["preprocessor"]
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        vals = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        vals = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return []
    total = float(np.sum(vals)) or 1.0
    rows = [{"feature": n, "importance": round(float(v) / total, 4)} for n, v in zip(names, vals)]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:25]


def _audit(pipe):
    steps = pipe.named_steps
    miss = steps["miss"]
    corr, vif = steps["corr"].drop_cols_, steps["vif"].drop_cols_
    return dict(treatment=fitted_treatment(pipe),total_input_features=len(miss.keep_cols_) + len(miss.dropped_cols_),
                retained_features=[c for c in miss.keep_cols_ if c not in corr + vif],
                dropped_missing_or_const=miss.dropped_cols_, dropped_correlation=corr, dropped_vif=vif)


def _pipeline(code, params, cfg, seed):
    if code not in MODEL_CATALOG:
        raise ValueError(f"Unknown model {code}")
    allowed = _build_estimator(code, {}, seed).get_params()
    invalid = set(params) - set(allowed) | (set(params) & {"n_jobs", "random_state", "seed"})
    if invalid:
        raise ValueError(f"Unknown or reserved parameters: {sorted(invalid)}")
    return Pipeline([
        ("miss", MissingAndVarianceFilter(float(cfg.get("miss_max", 30)))),
        ("corr", CorrelationPruner(float(cfg.get("corr_max", .6)))),
        ("vif", VIFPruner(float(cfg.get("max_vif", 5)), cfg.get("vif_check", False))),
        ("preprocessor", _build_preprocessor(cfg.get("scaling") or code in ("LR", "MLPC", "LDA"),
                                              cfg.get("min_frequency"), cfg["resolved_rules"])),
        ("clf", _build_estimator(code, params, seed)),
    ])


OBJECTIVES = {name: (name, 1) for name in
              ("roc_auc", "accuracy", "precision", "recall", "average_precision", "f1")}
OBJECTIVES.update(neg_log_loss=("log_loss", -1), neg_brier_score=("brier", -1))


def _evaluate(code, params, cfg, seed, X, y, folds, objective):
    records = []
    for a, b in folds:
        pipe = _pipeline(code, params, cfg, seed)
        start = perf_counter()
        pipe.fit(X.iloc[a], y.iloc[a])
        fitted = perf_counter()
        train = metrics(y.iloc[a], pipe.predict_proba(X.iloc[a])[:, 1])
        valid = metrics(y.iloc[b], pipe.predict_proba(X.iloc[b])[:, 1])
        records.append(dict(train=train, validation=valid, selection_audit=_audit(pipe),
                            fit_time=fitted-start, score_time=perf_counter()-fitted))
    means = {part: {key: float(np.mean([r[part][key] for r in records])) for key in records[0][part]}
             for part in ("train", "validation")}
    v = means["validation"]
    key, sign = OBJECTIVES[objective]
    row = dict(model_label=MODEL_CATALOG[code]["label"], scoring_metric=objective,
               fit_time_s=float(np.mean([r["fit_time"] for r in records])),
               score_time_s=float(np.mean([r["score_time"] for r in records])),
               train_cv_roc=means["train"]["roc_auc"], cv_roc=v["roc_auc"],
               cv_score=sign*v[key], cv_acc=v["accuracy"], cv_precision=v["precision"],
               cv_recall=v["recall"], cv_brier=v["brier"], cv_bias=v["calibration_bias"],
               roc_gap=means["train"]["roc_auc"]-v["roc_auc"],
               cv_roc_std=float(np.std([r["validation"]["roc_auc"] for r in records], ddof=1)))
    return row, dict(**means, folds=records)


def _json_params(value):
    if isinstance(value, dict):
        return {k: _json_params(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_params(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def run_modeling_pipeline(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = configure(cfg)
    seed = int(cfg.get("seed", 384))
    id_col, date_col = cfg.get("id_col"), cfg.get("date_col")
    target_col = cfg["target_col"]
    duration_cols = list(cfg.get("duration_cols", []))
    categorical_override = list(cfg.get("categorical_cols", []))
    if not df.columns.is_unique or target_col not in df:
        raise ValueError("Provide unique column names and a valid target.")
    if target_col in duration_cols + [date_col, id_col, cfg.get("group_col")]:
        raise ValueError("Target cannot also be a duration, date, ID or group.")
    df = df.reset_index(drop=True)
    # Determine the split before inspecting any predictor values.
    keys, _, _ = resolve(df, cfg, only={"target", "date", *IDS})
    y_all = pd.to_numeric(keys[target_col], errors="coerce")
    if not y_all.isin([0, 1]).all() or y_all.nunique() != 2:
        raise ValueError("Target requires complete binary 0/1 values and both classes.")
    y_all = y_all.astype(int)
    calibration = cfg.get("calibration")
    if calibration not in (None, "sigmoid", "isotonic"):
        raise ValueError("Choose sigmoid, isotonic or null calibration.")
    objective = cfg.get("scoring_metric", "roc_auc")
    if objective not in OBJECTIVES:
        raise ValueError(f"Choose scoring_metric from {list(OBJECTIVES)}")
    if not (0 <= float(cfg.get("miss_max", 30)) <= 100 and
            0 <= float(cfg.get("corr_max", .6)) <= 1 and
            float(cfg.get("max_vif", 5)) >= 1):
        raise ValueError("Check missing percentage, correlation and VIF limits.")
    train, test, cal, folds = partitions(keys, y_all, cfg, seed)
    df, schema, audit = resolve(df, cfg, train)
    cfg["resolved_rules"] = schema["columns"]
    excluded = {target_col, id_col, cfg.get("group_col"), *cfg.get("drop_cols", [])}
    excluded.update(k for k, rule in schema["columns"].items() if rule["role"] in IDS | {"excluded"})
    if cfg.get("exclude_date_from_features", True):
        excluded.add(date_col)
    feature_cols = [c for c in df if c not in excluded]
    if not feature_cols:
        raise ValueError("No independent feature columns remain after exclusions.")
    warnings = quality_warnings(df.iloc[train][feature_cols + [target_col]], target_col, date_col)
    for k in feature_cols:
        count = audit[k]["training_invalid"]
        if count:
            warnings.append(dict(issue="invalid_value", column=k, count=count, action="Converted to missing"))
    X_train, y_train = df.iloc[train][feature_cols], y_all.iloc[train]
    X_test, y_test = df.iloc[test][feature_cols], y_all.iloc[test]
    selected = cfg.get("models", ["LGBM", "XGB", "RNF", "GBM", "ET", "MLPC"])
    candidates, detailed, failures, trials, leaderboard = {}, {}, [], [], []
    custom = cfg.get("custom_params", {})

    def evaluate(code, extra):
        params = {**custom.get(code, {}), **extra}
        return _evaluate(code, params, cfg, seed, X_train, y_train, folds, objective)

    def register(code, extra, result, variant):
        cid = code if variant == "Base" else code + "__Tuned"
        row, cv = result
        pipe = _pipeline(code, {**custom.get(code, {}), **extra}, cfg, seed)
        pipe.fit(X_train, y_train)
        estimator = pipe.named_steps["clf"]
        detail = dict(cv=cv, selection_audit=_audit(pipe), params=_json_params(estimator.get_params()),
                      feature_importance=_extract_feature_importances(pipe),
                      training=metrics(y_train, pipe.predict_proba(X_train)[:, 1]),
                      calibration=dict(method=calibration, rows=len(cal), events=int(y_all.iloc[cal].sum()),
                                       cv_calibrated=False))
        if calibration:
            matrix = pipe[:-1].transform(df.iloc[cal][feature_cols])
            wrapper = CalibratedClassifier(estimator, calibration).calibrate(matrix, y_all.iloc[cal])
            pipe.steps[-1] = ("clf", wrapper)
        candidates[cid] = pipe
        detailed[cid] = detail
        leaderboard.append(dict(**row, candidate_id=cid, variant=variant))

    for code in dict.fromkeys(selected):
        try:
            register(code, {}, evaluate(code, {}), "Base")
        except Exception as exc:
            failures.append(dict(candidate_id=code, error=str(exc)))
    if not leaderboard:
        raise ValueError(f"No successful models: {failures}")
    leaderboard.sort(key=lambda r: -r["cv_score"])
    scope = cfg.get("tune_scope", "best")
    tune_code = cfg.get("tune_model_code", "AUTO")
    ranked = [row["candidate_id"] for row in leaderboard]
    targets = {"best": ranked[:1], "top3": ranked[:3], "all": ranked}[scope]
    if tune_code != "AUTO":
        targets = [tune_code]
    if not cfg.get("tune", True):
        targets = []
    winners, skipped = {}, {}
    for code in targets:
        tuned_id = code + "__Tuned"
        try:
            if code not in candidates:
                raise ValueError("Select a successful base model for tuning.")
            grid = cfg.get("custom_tune_grid", {}).get(code) or MODEL_CATALOG[code]["tune_grid"]
            if not grid:
                skipped[code] = "No default search space. Supply a custom grid."
                continue
            results = search(code, grid, cfg.get("iterations", 20), seed, evaluate, trials)
            for _, params, result, record in results:
                try:
                    register(code, params, result, "Tuned")
                except Exception as exc:
                    failures.append(dict(candidate_id=tuned_id, params=params, error=str(exc)))
                    continue
                record["selected"] = True
                winners[code] = params
                break
            else:
                raise ValueError("No successful search settings. Review trials.")
        except Exception as exc:
            failures.append(dict(candidate_id=tuned_id, error=str(exc)))

    leaderboard.sort(key=lambda r: -r["cv_score"])
    recommendation = recommend(leaderboard, warnings)
    if calibration:
        recommendation["warnings"].append(
            "Training and CV assess the underlying classifier. Holdout metrics include calibration. "
            "Review calibration sample size and event support, especially for isotonic regression.")
    if failures or any("error" in t for t in trials):
        recommendation["warnings"].append("Some candidates or tuning settings failed. Review the search log.")
    selection_audit = detailed[leaderboard[0]["candidate_id"]]["selection_audit"]
    for row in leaderboard:
        cid = row["candidate_id"]
        prob = candidates[cid].predict_proba(X_test)[:, 1]
        bundle = compute_ks_and_curves(y_test, prob, int(cfg.get("ks_table_rows", 10)))
        detailed[cid].update(**bundle, holdout=bundle)
        row.update(test_roc=bundle["roc_auc"], test_gini=bundle["gini"],
                   test_ks=bundle["ks_stat"], test_brier=bundle["brier"])
    rows = {r["candidate_id"]: r for r in leaderboard}
    comparisons = []
    for code, params in winners.items():
        tuned_id = code + "__Tuned"
        comparison = dict(base_id=code, tuned_id=tuned_id, best_params=params, scoring_metric=objective)
        for prefix, cid in (("base", code), ("tuned", tuned_id)):
            for metric in ("cv_score", "cv_roc", "test_roc", "test_ks", "test_gini", "roc_gap"):
                comparison[prefix + "_" + metric] = rows[cid][metric]
        comparisons.append(comparison)

    # Build lightweight raw training profile for Tester (PSI/CSI) & Simulator (ranges/categories)
    feature_schema: list[dict[str, Any]] = []
    for col in feature_cols:
        s = X_train[col]
        if pd.api.types.is_numeric_dtype(s):
            clean = s.dropna()
            feature_schema.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "min": round(float(clean.min()), 4) if len(clean) else 0.0,
                    "median": round(float(clean.median()), 4) if len(clean) else 0.0,
                    "max": round(float(clean.max()), 4) if len(clean) else 1.0,
                    "mean": round(float(clean.mean()), 4) if len(clean) else 0.0,
                }
            )
        else:
            cats = s.dropna().astype(str).value_counts().head(25).index.tolist()
            feature_schema.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "categories": cats or ["MISSING"],
                    "default": cats[0] if cats else "MISSING",
                }
            )

    return {
        "reference_population": dict(source="estimator training rows", rows=len(train),
                                     events=int(y_train.sum()), mean_target=float(y_train.mean())),
        "data_schema": schema, "conversion_audit": audit,
        "training_config": deepcopy({k: v for k, v in cfg.items() if k != "resolved_rules"}), "seed": seed, "model_stage": "evaluated_development",
        "development_candidates": candidates, "y_train": y_train,
        "split_info": dict(mode=cfg.get("split_mode", "Random"), train=train.tolist(),
                           holdout=test.tolist(), calibration=cal.tolist(),
                           folds=[dict(train=train[a].tolist(), validation=train[b].tolist()) for a, b in folds]),
        "quality_warnings": warnings, "recommendation": recommendation,
        "failures": failures, "trials": trials, "scoring_metric": objective,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_bad_rate_pct": round(float(y_train.mean()) * 100.0, 2),
        "test_bad_rate_pct": round(float(y_test.mean()) * 100.0, 2),
        "id_col": id_col,
        "target_col": target_col,
        "date_col": date_col,
        "feature_cols": feature_cols,
        "duration_cols": duration_cols,
        "categorical_override": categorical_override,
        "feature_schema": feature_schema,
        "selection_audit": selection_audit,
        "leaderboard": leaderboard,
        "tuned_comparison": comparisons[0] if comparisons else None,
        "tuned_comparisons": comparisons,
        "tuning": dict(method="Optuna TPE", targets=targets, skipped=skipped, scope=scope),
        "detailed": detailed,
        "candidates": candidates,
        "X_train": X_train,
        "X_all": df[feature_cols],
        "y_all": y_all,
    }


def pd_to_score(pd_prob: float, base_points: int = 600, pdo: int = 20, base_odds: float = 19.0) -> int:
    p = float(np.clip(pd_prob, 1e-4, 1.0 - 1e-4))
    odds = (1.0 - p) / p
    factor = pdo / math.log(2.0)
    offset = base_points - factor * math.log(base_odds)
    return int(np.clip(round(offset + factor * math.log(odds)), 300, 850))