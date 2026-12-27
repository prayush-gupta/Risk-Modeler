import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score
from src.eda import compute_eda_summary, parse_duration_to_months
from src.modeler import (run_modeling_pipeline, save_model_to_registry, load_model_bundle,
                         compute_ks_and_curves, CorrelationPruner, VIFPruner)
from src.simulator import simulate_individual_case


def data():
    i = np.arange(240)
    return pd.DataFrame(dict(date=pd.date_range("2020", periods=120).repeat(2),
                             x=np.random.default_rng(42).normal(size=len(i)) + i % 2,
                             cat=np.resize(["a", "b", None, "c"], len(i)), y=i % 2))


def run(df, **options):
    return run_modeling_pipeline(df, dict(dict(target_col="y", date_col="date",
        models=["LR"], tune=False, cv_folds=3, split_mode="Chronological"), **options))


def test_temporal_fold_schema_and_holdout_independence():
    df = data()
    df["late"] = df.x ** 2
    df.loc[:44, "late"] = np.nan
    df = df.sample(frac=1, random_state=5).reset_index(drop=True)
    first = run(df, corr_max=1)
    split = first["split_info"]
    for fold in [*split["folds"], dict(train=split["train"], validation=split["holdout"])]:
        assert df.date.iloc[fold["train"]].max() < df.date.iloc[fold["validation"]].min()
    audits = first["detailed"]["LR"]["cv"]["folds"]
    assert "late" in audits[0]["selection_audit"]["dropped_missing_or_const"]
    assert "late" in first["selection_audit"]["retained_features"]
    df.loc[split["holdout"], "cat"] = "unseen"
    df.loc[split["holdout"], "y"] ^= 1
    second = run(df, corr_max=1)
    assert first["recommendation"] == second["recommendation"]
    assert first["leaderboard"][0]["cv_score"] == second["leaderboard"][0]["cv_score"]
    np.testing.assert_allclose(first["candidates"]["LR"].named_steps["clf"].coef_,
                               second["candidates"]["LR"].named_steps["clf"].coef_)


def test_groups():
    df = data().assign(customer=np.arange(240)//4)
    split = run(df, split_mode="Random", group_col="customer")["split_info"]
    for f in split["folds"] + [dict(train=split["train"], validation=split["holdout"])]:
        assert set(df.customer.iloc[f["train"]]).isdisjoint(df.customer.iloc[f["validation"]])
    with pytest.raises(ValueError, match="groups cross"):
        run(df.assign(customer=np.arange(240)%4), group_col="customer")


@pytest.mark.parametrize("bad", [None, .5, 2, "bad"])
def test_bad_target(bad):
    df = data()
    df["y"] = df.y.astype(object)
    df.loc[1, "y"] = bad
    with pytest.raises(ValueError, match="binary"):
        run(df)


def test_invalid_partitions_and_empty_features():
    with pytest.raises(ValueError, match="dates"):
        run(data().assign(date=pd.NaT))
    with pytest.raises(ValueError, match="distinct"):
        run(data().assign(date="2024-01-01"))
    with pytest.raises(ValueError, match="both classes"):
        run(data().assign(y=np.arange(240)>200))
    with pytest.raises(ValueError, match="No features"):
        run(data().assign(x=1, cat=None))
    sparse = data().assign(y=(np.arange(240)%20 == 0).astype(int))
    result = run(sparse, split_mode="Random", scoring_metric="average_precision")
    assert "imbalance" in {w["issue"] for w in result["quality_warnings"]}
    with pytest.raises(ValueError, match="Insufficient"):
        run(sparse, split_mode="Random", cv_folds=10)


def test_tuning_objective_and_metrics():
    df = data()
    opts = dict(models=["LR", "DT", "unknown"], tune=True, tune_model_code="LR",
                scoring_metric="neg_log_loss", custom_tune_grid={"LR": {"C": [-1, .1, 1]}})
    r = run(df, **opts)
    assert len(r["trials"]) == 3 and sum("error" in t for t in r["trials"]) == 1
    assert r["failures"][0]["candidate_id"] == "unknown"
    assert r["tuned_comparison"] == run(df, **opts)["tuned_comparison"]
    rows = r["leaderboard"]
    assert len(rows) == 3 and rows == sorted(rows, key=lambda x: -x["cv_score"])
    for row in rows:
        d = r["detailed"][row["candidate_id"]]
        assert row["cv_score"] == -d["cv"]["validation"]["log_loss"]
        assert row["cv_roc"] == d["cv"]["validation"]["roc_auc"]
        for key, name in [("cv_acc", "accuracy"), ("cv_precision", "precision"), ("cv_recall", "recall")]:
            assert row[key] == np.mean([f["validation"][name] for f in d["cv"]["folds"]])
        test = df.iloc[r["split_info"]["holdout"]]
        pred = r["candidates"][row["candidate_id"]].predict_proba(test[r["feature_cols"]])[:, 1] >= .5
        for metric in (accuracy_score, precision_score, recall_score):
            assert d["holdout"][metric.__name__[:-6]] == metric(test.y, pred)


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_registry(tmp_path, monkeypatch, method):
    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    r = run(data(), calibration=method)
    s = r["split_info"]
    assert max(s["train"]) < min(s["calibration"]) <= max(s["calibration"]) < min(s["holdout"])
    assert all(set(f["validation"]).isdisjoint(s["calibration"]) for f in s["folds"])
    meta = save_model_to_registry("cal", "LR", r, refit_on_full=False)
    bundle = load_model_bundle(meta["model_id"])
    case = dict(x=.1, cat="a")
    p = simulate_individual_case(bundle, case)["pd_probability"]
    assert p == pytest.approx(r["candidates"]["LR"].predict_proba(pd.DataFrame([case]))[0, 1], abs=.0001)


def test_diagnostics_and_filters():
    d = compute_ks_and_curves([0, 1, 0, 1], [.2, .2, .2, .2])
    assert len(d["ks_table"]) == 1 and d["ks_stat"] == 0
    assert compute_ks_and_curves([0, 1], [.1, .9], 1)["ks_stat"] == 100
    x = np.arange(20)
    assert len(CorrelationPruner(.99).fit(pd.DataFrame(dict(x=x, z=x**4))).drop_cols_) == 1
    assert len(VIFPruner(enabled=True).fit(pd.DataFrame(dict(x=x, z=x+30))).drop_cols_) == 1
    assert parse_duration_to_months("1 year 3 months") == 15
    assert np.isnan(parse_duration_to_months("12 bananas"))
    df = data().assign(gender="a", recovery=data().y, amount=np.inf)
    issues = {w["issue"] for w in compute_eda_summary(df, "y")["quality_warnings"]}
    assert {"target_proxy", "sensitive", "invalid_numeric", "post_outcome"} <= issues


def test_failed_search_and_missing_scoring_values():
    df = data()
    df.loc[::10, "x"] = np.nan
    r = run(df, tune=True, min_frequency=3, custom_tune_grid={"LR": {"C": [-1]}})
    assert list(r["candidates"]) == ["LR"]
    assert r["failures"] and r["tuned_comparison"] is None
    pipe = r["candidates"]["LR"]
    assert np.isfinite(pipe.predict_proba(pd.DataFrame(dict(x=[np.nan, 0.], cat=[None, "new"])))).all()
    assert len(pipe.named_steps["preprocessor"].named_transformers_["num"]["imputer"].indicator_.features_) == 1


@pytest.mark.parametrize("scope, size", [("best", 1), ("top3", 3), ("all", 4)])
def test_adaptive_tuning_scope(scope, size):
    result = run(data(), models=["LR", "DT", "LDA", "NB"], tune=True,
                 tune_scope=scope, iterations=4)
    bases = [r["candidate_id"] for r in result["leaderboard"] if r["variant"] == "Base"]
    assert result["tuning"]["targets"] == bases[:size]
    assert not result["tuning"]["skipped"]
    rows = {r["candidate_id"]: r for r in result["leaderboard"]}
    assert len(result["tuned_comparisons"]) == size
    for c in result["tuned_comparisons"]:
        trials = [t for t in result["trials"] if t["model_code"] == c["base_id"]]
        assert len({str(t["params"]) for t in trials}) == len(trials) == 4
        assert c["tuned_cv_score"] == max(t["score"] for t in trials)
        assert [t["params"] for t in trials if t.get("selected")] == [c["best_params"]]
        estimator = result["candidates"][c["tuned_id"]].named_steps["clf"]
        for key, value in c["best_params"].items():
            assert estimator.get_params()[key] == value
        for metric in ("test_roc", "test_ks", "test_gini", "roc_gap"):
            for prefix in ("base", "tuned"):
                assert c[prefix + "_" + metric] == rows[c[prefix + "_id"]][metric]


def test_adaptive_search_reproducible_and_exhausts_small_grid():
    opts = dict(tune=True, iterations=12, custom_tune_grid={"LR": {"C": [.01, .1, 1, 2, 5, 5]}})
    first = run(data(), **opts)
    assert len(first["trials"]) == 5
    assert first["trials"] == run(data(), **opts)["trials"]
