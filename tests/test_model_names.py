from fastapi.testclient import TestClient

from src.api import app
from src.registry import load_model_bundle


def test_rename_keeps_versions_and_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_HOME", str(tmp_path))
    with TestClient(app) as client:
        run = client.post("/api/modeler/run", json=dict(
            dataset_id="sample_credit_1000", target_col="default", id_col="app_id",
            date_col="app_date", models=["LR"], tune=False, cv_folds=2,
        )).json()

        def save(name):
            return client.post("/api/modeler/save", json=dict(
                run_id=run["run_id"], candidate_id="LR", model_name=name,
            )).json()["saved"]

        first, second = save("Personal loans"), save("Personal loans")
        save("Cards")
        path = f"/api/v1/models/{second['model_id']}/rename"

        def rename(name):
            return client.post(path, json=dict(previous_name="Personal loans", model_name=name))

        for invalid in ("  ", "x" * 121, "Cards"):
            assert rename(invalid).status_code == 422
        assert rename("  Retail loans  ").json()["model_name"] == "Retail loans"
        assert rename("Stale edit").status_code == 422
        for item in (first, second):
            meta = load_model_bundle(item["model_id"])["metadata"]
            assert meta["model_name"] == "Retail loans"
            assert meta["version"] == item["version"]
        assert save("Retail loans")["version"] == 3
