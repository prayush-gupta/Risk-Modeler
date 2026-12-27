"""Generate the Pages fixture from the same synthetic scenarios as test.mjs."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient


def generate(client):
    def post(path, **payload):
        response = client.post("/api/" + path, json=payload)
        if not response.is_success:
            print(response.text[:400], flush=True)
        response.raise_for_status()
        return response.json()

    ds = post("ingest/demo", dataset_name="December portfolio", n_rows=400)["dataset"]
    dataset = ds["dataset_id"]
    cfg = dict(
        dataset_id=dataset,
        target_col="default",
        id_col="app_id",
        date_col="app_date",
        cv_folds=3,
    )
    tuned = post(
        "modeler/run",
        **cfg,
        models=["LR", "DT", "NB"],
        tune=True,
        tune_scope="top3",
        iterations=3,
    )
    baseline = post("modeler/run", **cfg, models=["LR"], tune=False)
    model = post(
        "modeler/save",
        run_id=baseline["run_id"],
        candidate_id="LR",
        model_name="Existing baseline",
        refit_on_full=True,
    )["saved"]
    mid = model["model_id"]
    workspace = client.get("/api/workspace").json()
    workspace["datasets"] = [ds]
    fields = model["feature_schema"]
    from src import runs

    inputs = (
        runs.dataset(dataset)[[f["name"] for f in fields]].dropna().iloc[0].to_dict()
    )
    feature = next(f["name"] for f in fields if f["kind"] == "numeric")
    return {
        "inputs": inputs,
        "/api/workspace": workspace,
        "/api/eda": post("eda", dataset_id=dataset, target_col="default"),
        "/api/v1/history/runs": {"items": [baseline, tuned]},
        "/api/v1/history/datasets": {"items": [ds]},
        "/original-models": [],
        "/api/tester/run": post(
            "tester/run",
            model_id=mid,
            use_demo_oot=True,
            date_col="app_date",
            target_col="default",
            segment_col="housing",
        ),
        "/api/simulator/individual": post(
            "simulator/individual",
            model_id=mid,
            inputs=inputs,
            sensitivity_feature=feature,
        ),
        "/api/simulator/bulk": post("simulator/bulk", model_id=mid, dataset_id=dataset),
    }


if __name__ == "__main__":
    with TemporaryDirectory() as home:
        os.environ.update(RISK_HOME=home, LLM_PROVIDER="builtin")
        from src.api import app

        with TestClient(app) as client:
            fixture = generate(client)
        Path("frontend_v2/demo.json").write_text(json.dumps(fixture, allow_nan=False))
