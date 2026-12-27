"""Synthetic regressions for the source-to-scoring contract."""

import csv
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app, parse
from src.modeler import run_modeling_pipeline
from src.reconcile import align
from src.registry import load_model_bundle
from src.schema import InputError, resolve
from src.simulator import simulate_bulk_cases, simulate_individual_case
from src.tester import run_model_tester


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_HOME", str(tmp_path))


def test_missing_and_numeric_inference():
    raw = pd.DataFrame(
        {"salary": ["125.50"] * 9995 + ["typo", "unknown", "-", "inf", "oops"]}
    )
    _, schema, a = resolve(raw, {}, review=True)
    assert schema["columns"]["salary"]["logical_type"] == "decimal"
    assert a["salary"]["invalid"] == 5
    raw = pd.DataFrame(
        {
            "x": [
                "",
                " ",
                "NULL",
                "null",
                "NaN",
                "N/A",
                "None",
                "NA",
                "0",
                "-999",
                "12.5",
                "inf",
            ],
            "blank": [None] * 12,
        }
    )
    df, _, a = resolve(
        raw,
        {
            "data_schema": {
                "defaults": {
                    "missing_tokens": ["NULL", "null", "NaN", "N/A", "None", "-999"]
                },
                "columns": {"x": {"logical_type": "integer"}},
            }
        },
        review=True,
    )
    assert a["x"]["original_missing"] == 2 and a["x"]["placeholders"] == 6
    assert a["x"]["invalid"] == 3 and df.x.dropna().tolist() == [0]
    assert a["blank"]["sparse"] and df.blank.isna().all()
    assert resolve(raw, {}, review=True)[0].x.iloc[7:10].tolist() == ["NA", "0", "-999"]


def test_formats():
    raw = parse(
        'id,code,day,term,amount,flag,cat\n0001,001,03/04/2025,2,"1.234,5%",Yes, A \n1,01,31/02/2025,3 months,0,no,a\nNA,1,01/01/2025,bananas,abc,?,NA'
    )
    cols = {
        "day": {"logical_type": "date", "date_format": "%d/%m/%Y"},
        "term": {"logical_type": "duration", "unit": "years"},
        "amount": {
            "logical_type": "decimal",
            "decimal": ",",
            "thousands": ".",
            "percent": True,
        },
        "flag": {"logical_type": "boolean"},
        "cat": {"trim": True, "ignore_case": True},
        "code": {"logical_type": "categorical"},
    }
    cfg = {"id_col": "id", "data_schema": {"columns": cols}}
    df, _, a = resolve(raw, cfg, review=True)
    assert df.id.tolist() == ["0001", "1", "NA"]
    assert df.code.tolist() == ["001", "01", "1"]
    assert df.cat.tolist() == ["a", "a", "na"]
    assert df.day[0] == "2025-04-03" and a["day"]["invalid"] == 1
    assert df.term[:2].tolist() == [24, 3] and a["term"]["invalid"] == 1
    assert df.amount[0] == pytest.approx(12.345) and a["amount"]["invalid"] == 1
    assert df.flag[:2].tolist() == ["1", "0"] and a["flag"]["invalid"] == 1
    cols["amount"]["invalid"] = "reject"
    with pytest.raises(InputError):
        resolve(raw, cfg)


def chronological():
    return pd.DataFrame(
        {
            "day": pd.date_range("2020", periods=100),
            "x": np.random.default_rng(126).permutation(100),
            "y": np.arange(100) % 2,
        }
    )


def train(raw, **kw):
    return run_modeling_pipeline(
        parse(raw.to_csv(index=False)),
        dict(
            date_col="day",
            target_col="y",
            split_mode="Chronological",
            models=["LR"],
            cv_folds=5,
            tune=False,
            **kw,
        ),
    )


def test_mrm002():
    raw = chronological()
    clean = train(raw)
    raw["x"] = raw.x.astype(str)
    raw.loc[99, "x"] = "typo"
    broken = train(raw)
    assert broken["conversion_audit"]["x"]["invalid"] == 1
    assert clean["recommendation"] == broken["recommendation"]
    assert (
        clean["detailed"]["LR"]["cv"]["validation"]
        == broken["detailed"]["LR"]["cv"]["validation"]
    )
    assert broken["leaderboard"][0]["cv_roc"] == pytest.approx(0.6)
    for result in (clean, broken):
        assert result["data_schema"]["columns"]["x"]["logical_type"] == "integer"
        assert result["candidates"]["LR"]["clf"].n_features_in_ == 1
    for attr in ("coef_", "intercept_"):
        np.testing.assert_array_equal(
            getattr(clean["candidates"]["LR"]["clf"], attr),
            getattr(broken["candidates"]["LR"]["clf"], attr),
        )
    assert clean["selection_audit"] == broken["selection_audit"]


def test_fold_fills():
    raw = chronological()
    raw.loc[::10, "x"] = np.nan
    raw["cat"] = np.resize(["z", None, "a", "z"], 100)
    result = train(
        raw,
        data_schema={
            "columns": {
                "x": {"imputation": "mean"},
                "cat": {"imputation": "most_frequent", "indicator": True},
            }
        },
    )
    for split, detail in zip(
        result["split_info"]["folds"],
        result["detailed"]["LR"]["cv"]["folds"],
        strict=True,
    ):
        t = detail["selection_audit"]["treatment"]
        assert t["x"]["fill"] == pytest.approx(raw.iloc[split["train"]].x.mean())
        assert t["cat"] == {"strategy": "most_frequent", "fill": "z", "indicator": True}
    assert result["selection_audit"]["treatment"]["x"]["fill"] == pytest.approx(
        raw.x[:70].mean()
    )


def test_api_mrm001_ux004():
    ids = [
        "000001",
        "000123",
        "123",
        "AB001",
        "001-XYZ",
        "123456789012345678901234",
        "00000000000000000001",
        "1E10",
        "NA",
        "0001",
        "1",
        "=2+2",
    ]
    raw = pd.DataFrame(
        {
            "id": ids + [f"A{i}" for i in range(108)],
            "customer_id": np.arange(120) // 2,
            "a": np.arange(120) % 3,
            "x": np.arange(120) % 11,
            "y": (np.arange(120) % 3 == 1).astype(int),
        }
    )
    raw["x"] = raw.x.astype(str)
    raw.loc[4, "x"] = "typo"
    raw.loc[5, "x"] = "-999"
    with TestClient(app) as c:

        def post(path, **args):
            r = c.post("/api/" + path, json=args)
            assert r.status_code == 200, r.text[:200]
            return r.json()

        ds = post(
            "ingest/upload-csv",
            dataset_name="fixture",
            csv_content=raw.to_csv(index=False),
        )["dataset"]["id"]
        cfg = {"dataset_id": ds, "id_col": "id", "target_col": "y"}
        review = post("eda", **cfg)
        assert review["raw_preview"][0]["id"] == "000001"
        assert review["conversion_audit"]["x"]["invalid"] == 1
        spec = {
            "columns": {
                "customer_id": {"role": "customer_id"},
                "a": {"logical_type": "numeric_category"},
                "x": {
                    "logical_type": "decimal",
                    "missing_tokens": ["-999"],
                    "invalid": "convert_to_missing",
                    "imputation": "constant",
                    "constant": 7,
                    "indicator": False,
                },
            }
        }
        review = post("eda", **cfg, data_schema=spec)
        assert review["conversion_audit"]["x"]["missing"] == 2
        run = post(
            "modeler/run",
            **cfg,
            data_schema=spec,
            models=["LR"],
            tune=False,
            cv_folds=3,
        )
        assert run["feature_cols"] == ["a", "x"]
        saved = post(
            "modeler/save", run_id=run["id"], model_name="test", candidate_id="LR"
        )["saved"]
        key = saved["model_id"]
    with TestClient(app) as c:
        bundle = load_model_bundle(key)
        assert bundle["metadata"]["data_schema"] == run["data_schema"]
        single = parse("a,x\n0,0")
        batch = parse("a,x\n0,0\n,0")

        def predict(df):
            return bundle["pipeline"].predict_proba(align(bundle, df)[0])[:, 1]

        p = predict(single)[0]
        assert p == pytest.approx(predict(batch)[0])
        assert p == pytest.approx(predict(batch.iloc[::-1])[1])
        for v in (0, 0.0, "0", "0.0"):
            assert simulate_individual_case(bundle, {"a": v, "x": 0})[
                "pd_probability"
            ] == pytest.approx(p)
        assert (
            post(
                "simulator/individual",
                model_id=key,
                inputs={"id": "0001", "a": 0, "x": 0},
            )["application_id"]
            == "0001"
        )
        assert run_model_tester(bundle, batch)["overall_metrics"][
            "mean_pd_pct"
        ] == pytest.approx(100 * predict(batch).mean())
        assert simulate_bulk_cases(bundle, batch)["preview_rows"][0]["pd_pct"] == round(
            100 * p, 2
        )
        assert align(bundle, parse("a,x\n9,bad"))[1]["unknown_categories"] == {"a": 1}
        assert align(bundle, parse("a,x\n0,bad"))[1]["model_imputed"] == {"x": 1}
        assert post("simulator/individual", model_id=key, inputs={"a": 0, "x": None})[
            "pd_probability"
        ] == pytest.approx(predict(parse("a,x\n0,7"))[0])
        numeric_ids = ["0001", "0002", "0003", "0100"]
        score = post(
            "simulator/bulk",
            model_id=key,
            csv_content="id,a,x\n"
            + "\n".join(f"{key_id},0,0" for key_id in numeric_ids),
        )
        downloaded = c.get(
            "/api/simulator/download", params={"export_id": score["export_id"]}
        )
        assert [
            row["record_id"] for row in csv.DictReader(io.StringIO(downloaded.text))
        ] == numeric_ids
        out = post("simulator/bulk", model_id=key, dataset_id=ds)
        res = c.get("/api/simulator/download", params={"export_id": out["export_id"]})
        exported = list(csv.DictReader(io.StringIO(res.text)))
        assert [row["record_id"] for row in exported] == ids[:-1] + [
            "'=2+2"
        ] + raw.id.tolist()[12:]
        np.testing.assert_allclose(
            [float(row["predicted_pd"]) for row in exported],
            predict(raw),
            atol=0.000051,
        )
        with pytest.raises(InputError):
            simulate_bulk_cases(bundle, raw.assign(id="0001"))


def test_identifier_constraints_and_date_ambiguity():
    raw = parse("key,client,when\n0001,NA,04/05/2025\n1,NA,05/06/2025")
    cfg = {
        "id_col": "key",
        "date_col": "when",
        "split_mode": "Chronological",
        "data_schema": {"columns": {"client": {"role": "customer_id"}}},
    }
    review = resolve(raw, cfg, review=True)[2]
    assert review["when"]["invalid"] == 2
    with pytest.raises(InputError, match="dates"):
        resolve(raw, cfg)
    cfg["data_schema"]["columns"]["when"] = {"date_format": "%d/%m/%Y"}
    assert resolve(raw, cfg)[0]["when"].tolist() == ["2025-05-04", "2025-06-05"]
    for change in ({"key": "1"}, {"key": " "}, {"client": ""}):
        with pytest.raises(InputError, match="identifiers"):
            resolve(raw.assign(**change), cfg)


def test_scoring_only_missing_and_legacy():
    from src.reference import reference

    raw = chronological()
    raw["a"] = np.arange(100) % 3
    r = train(raw, categorical_cols=["a"])
    pipe = r["candidates"]["LR"]
    meta = {
        k: r[k]
        for k in (
            "data_schema",
            "feature_schema",
            "feature_cols",
            "duration_cols",
            "date_col",
            "id_col",
        )
    }
    meta["retained_features"] = r["selection_audit"]["retained_features"]
    bundle = {
        "metadata": meta,
        "reference": reference(pipe, r["X_train"]),
        "pipeline": pipe,
    }
    frame = parse("x,a\n,0.0\n1,\n3,2")
    x, report = align(bundle, frame)
    assert report["model_imputed"] == {"x": 1, "a": 1}
    assert not report["unknown_categories"]
    assert np.isfinite(pipe.predict_proba(x)).all()
    assert (
        align(bundle, parse("a\n0"))[1]["conversion_audit"]["x"]["absent_column"] == 1
    )
    assert simulate_individual_case(bundle, {"x": None, "a": 0})[
        "pd_probability"
    ] == pytest.approx(pipe.predict_proba(x)[0, 1])
    meta.pop("data_schema")
    legacy, report = align(bundle, frame)
    assert report["legacy"] and "legacy_schema_retrain" in {
        w["code"] for w in report["warnings"]
    }
    assert str(legacy.a.iloc[0]) == "0.0"


def test_datetime_and_custom_token_override():
    raw = parse("dt,c\n2025-10-01T22:00:00-03:00,NULL\n2025-10-02T01:00:00Z,Unknown")
    df, _, a = resolve(
        raw,
        {"data_schema": {"columns": {"c": {"missing_tokens": ["Unknown"]}}}},
        review=True,
    )
    assert a["dt"]["suggested"] == "datetime" and df.dt.nunique() == 1
    assert df.c[0] == "NULL" and pd.isna(df.c[1])
