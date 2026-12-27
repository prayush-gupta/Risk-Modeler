from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.eda import flatten_bureau_json, generate_demo_credit_dataframe, parse_duration_to_months
from src.modeler import run_modeling_pipeline, save_model_to_registry
from src.simulator import simulate_bulk_cases, simulate_individual_case
from src.tester import run_model_tester


def test_duration_parser_and_json_flattener() -> None:
    assert parse_duration_to_months("13 years") == 156.0
    assert parse_duration_to_months("5 months") == 5.0

    raw_json = """
    [{
      "application_id": 101,
      "data": {
        "consumerfullcredit": {
          "enquiryhistorytop": [{"subscribername": "MyLender"}, {"subscribername": "Other"}],
          "creditagreementsummary": [{"accountstatus": "Open"}, {"accountstatus": "Closed"}],
          "accountmonthlypaymenthistory": [{"m01": "0", "m02": "30", "m03": "#"}],
          "telephonehistory": [{"mobiletelephonenumber": "XXX"}, {"mobiletelephonenumber": "999111"}]
        }
      }
    }]
    """
    df = flatten_bureau_json(raw_json, subscriber_filter="MyLender")
    assert df.loc[0, "tot_enq_count"] == 2
    assert df.loc[0, "specific_enq_count"] == 1
    assert df.loc[0, "open_agg_count"] == 1
    assert df.loc[0, "worst_del_24m"] == 30
    assert df.loc[0, "tel_cnt"] == 1


def test_end_to_end_modeler_tester_and_simulator() -> None:
    df = generate_demo_credit_dataframe(n_rows=400, seed=11, drift=0.0)
    run_res = run_modeling_pipeline(
        df,
        {
            "id_col": "app_id",
            "target_col": "default",
            "date_col": "app_date",
            "drop_cols": ["gender"],
            "models": ["LGBM", "LR"],
            "cv_folds": 3,
            "tune": True,
            "iterations": 3,
            "ks_table_rows": 5,
        },
    )
    assert "gender" not in run_res["feature_cols"]
    assert len(run_res["leaderboard"]) >= 2

    top_cid = run_res["leaderboard"][0]["candidate_id"]
    meta = save_model_to_registry("pytest_model", top_cid, run_res)

    from src.modeler import load_model_bundle
    bundle = load_model_bundle(meta["model_id"])

    # Tester on drifted OOT batch
    oot_df = generate_demo_credit_dataframe(n_rows=200, seed=99, drift=0.8)
    t_res = run_model_tester(bundle, oot_df, date_col="app_date", target_col="default", segment_col="housing")
    assert t_res["score_psi"] >= 0.0
    assert len(t_res["trend_analysis"]) >= 1
    assert len(t_res["segment_breakdown"]) >= 1

    # Individual Simulator
    ind = simulate_individual_case(bundle, {"age": 35, "checking_balance": 100}, sensitivity_feature="age")
    assert 0.0 <= ind["pd_probability"] <= 1.0
    assert len(ind["sensitivity_curve"]["x_values"]) == 25

    # Bulk Simulator with missing & extra columns
    bulk_df = oot_df.drop(columns=["savings_balance"]).assign(unseen_col=123)
    bulk = simulate_bulk_cases(bundle, bulk_df, id_col="app_id")
    assert "savings_balance" in bulk["schema_alignment"]["missing_added"]
    assert "unseen_col" in bulk["schema_alignment"]["extra_ignored"]
    assert bulk["total_rows"] == 200


def test_api_routes() -> None:
    client = TestClient(app)
    ws = client.get("/api/workspace")
    assert ws.status_code == 200
    assert len(ws.json()["datasets"]) >= 1

    eda = client.post("/api/eda", json={"dataset_id": "sample_credit_1000", "target_col": "default"})
    assert eda.status_code == 200
    assert eda.json()["rows"] == 1000