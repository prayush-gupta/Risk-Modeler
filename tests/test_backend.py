import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.eda import generate_demo_credit_dataframe
from src.reference import reference
from src.registry import load_model_bundle
from src.runs import restore
from src.simulator import simulate_bulk_cases
from src.tester import compute_psi, run_model_tester


def test_drift():
    assert compute_psi([1, 1], [1, 1]) == 0
    assert compute_psi([1, 1], [2, 2]) > 0
    assert compute_psi([np.nan], [1]) > 0
    with pytest.raises(ValueError):
        compute_psi([], [])


def test_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    with TestClient(app) as c:

        def post(path, **data):
            r = c.post("/api/" + path, json=data)
            assert r.is_success, r.text[:300]
            return r.json()

        ds = post("ingest/demo", n_rows=300)["dataset"]["dataset_id"]
        cfg = dict(
            dataset_id=ds,
            id_col="app_id",
            date_col="app_date",
            target_col="default",
            models=["LR"],
            tune=False,
            cv_folds=3,
        )
        run = post("modeler/run", **cfg)
        j = post("v1/jobs", **cfg)
        assert j["experiment_id"] != run["experiment_id"]
        assert c.get("/api/v1/jobs/" + j["id"]).json()["state"] == "succeeded"
        args = dict(run_id=run["run_id"], model_name="same", candidate_id="LR")
        a = post("modeler/save", **args)["saved"]
        b = post("modeler/save", **args, refit_on_full=True)["saved"]
        assert (
            b["version"] == 3
            and b["parent_model_id"]
            and not b["metrics"]
            and a["metrics"]
        )
        saved = restore(run["run_id"])
        for m, k in [(a, "X_train"), (b, "X_all")]:
            obj = load_model_bundle(m["model_id"])
            assert obj["reference"] == reference(obj["pipeline"], saved[k])
        key = a["model_id"]
        space = post("v1/workspaces", name="other")["id"]
        assert (
            c.get(
                "/api/v1/history/models/" + key, headers={"X-Workspace-ID": space}
            ).status_code
            == 404
        )
        assert (
            c.post(
                "/api/simulator/individual", json=dict(model_id=key, inputs={})
            ).status_code
            == 422
        )
        case = post(
            "simulator/individual",
            model_id=key,
            inputs=saved["X_train"].fillna(0).iloc[0].to_dict(),
            changes={"age": 44},
        )
        assert "pd_delta" in case
        export = post("simulator/bulk", model_id=key, dataset_id=ds)["export_id"]
        df = generate_demo_credit_dataframe(n_rows=150, seed=10, drift=0.1)
        with pytest.raises(ValueError):
            simulate_bulk_cases(obj, df, approve_max_pd=0.8)
        df.loc[:49, "default"] = np.nan
        assert (
            run_model_tester(obj, df, target_col="default")["overall_metrics"][
                "observed_count"
            ]
            == 100
        )
        assert not post("tester/run", model_id=key, dataset_id=ds)["overall_metrics"][
            "has_target"
        ]
        val = post(
            "v1/validations",
            model_id=key,
            dataset_id=post("ingest/demo", n_rows=200, drift=0.6)["dataset"][
                "dataset_id"
            ],
            target_col="default",
        )
        post(
            "v1/models/" + key + "/status",
            status="approved",
            validation_id=val["id"],
            reason="review",
        )
    with TestClient(app) as c:
        assert (
            c.get("/api/simulator/download", params=dict(export_id=export)).status_code
            == 200
        )
        assert c.get("/api/v1/history/models/" + key).json()["status"] == "approved"


def test_recovery_and_integrity(tmp_path, monkeypatch):
    from src import storage as st

    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    with st.db(True) as db:
        j = st.put(
            db, "jobs", {"state": "running", "progress": None, "experiment_id": "test"}
        )
        item = st.put(db, "exports", {}, "csv")
        path = (
            tmp_path
            / db.execute(
                "SELECT artifact FROM records WHERE kind='exports'"
            ).fetchone()[0]
        )
    path.write_bytes(b"damaged")
    with TestClient(app) as c:
        assert c.get("/api/v1/jobs/" + j["id"]).json()["state"] == "failed"
        assert (
            c.get(
                "/api/simulator/download", params={"export_id": item["id"]}
            ).status_code
            == 500
        )
        bad = c.post(
            "/api/ingest/upload-csv",
            json=dict(dataset_name="bad", csv_content="id,id\n1,2"),
        )
        assert bad.status_code == 422 and "detail" in bad.json()


def test_offline(monkeypatch):
    import urllib.request

    from src.advisor import explain_parameter

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **kw: pytest.fail("Unexpected external request"),
    )
    assert (
        explain_parameter("psi", llm_cfg={"provider": "openai"})["source"]
        == "built-in-advisor"
    )


def test_cancel_before_start(tmp_path, monkeypatch):
    from src import runs

    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    with TestClient(app) as c:
        ds = c.get("/api/workspace").json()["datasets"][0]["dataset_id"]
        job = runs.prepare(dict(dataset_id=ds, target_col="default"))
        path = "/api/v1/jobs/" + job["id"]
        assert c.post(path + "/cancel").json()["state"] == "cancelled"
        assert runs.execute(job["id"])["state"] == "cancelled"
        assert c.get("/api/v1/history/runs").json()["items"] == []


def test_concurrent_versions_and_schema(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from src.modeler import run_modeling_pipeline
    from src.registry import save_model_to_registry

    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    df = generate_demo_credit_dataframe(n_rows=250, seed=10, drift=0.1)
    run = run_modeling_pipeline(
        df,
        dict(
            target_col="default",
            date_col="app_date",
            id_col="app_id",
            models=["LR"],
            tune=False,
            cv_folds=3,
        ),
    )

    def save(_):
        return save_model_to_registry("same", "LR", run)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, range(2)))
    assert sorted(m["version"] for m in results) == [1, 2]
    bundle = load_model_bundle(results[0]["model_id"])
    with pytest.raises(ValueError):
        simulate_bulk_cases(bundle, df.assign(app_id=1))
    with pytest.raises(ValueError):
        simulate_bulk_cases(bundle, df.assign(age="bad"))
    shift = df.assign(housing="unseen_type", default=9)
    report = run_model_tester(
        bundle, shift, target_col="default", date_col="app_date", period="Q"
    )
    assert report["overall_metrics"]["roc_auc"] is None
    assert report["calibration"] is None
    assert {"invalid_outcome", "unseen_category"} <= {
        w["code"] for w in report["warnings"]
    }
    periods = [r["period"] for r in report["trend_analysis"]]
    assert periods == sorted(periods)
