from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel as Schema
from pydantic import ConfigDict, Field
from starlette.exceptions import HTTPException as HTTPError

from src import registry, runs
from src import storage as st
from src.advisor import advise_modeling_setup, advise_tester_results, explain_parameter
from src.eda import (
    apply_duration_conversion,
    compute_eda_summary,
    flatten_bureau_json,
    generate_demo_credit_dataframe,
)
from src.modeler import (
    MODEL_CATALOG,
    ROOT,
    list_registered_models,
    load_model_bundle,
    save_model_to_registry,
)
from src.schema import DataSchema, InputError, configure, resolve
from src.simulator import simulate_bulk_cases, simulate_individual_case
from src.tester import run_model_tester

FRONTEND_DIR = ROOT / "frontend_v2" / "dist"


class BaseModel(Schema):
    model_config = ConfigDict(allow_inf_nan=False)


@asynccontextmanager
async def lifespan(app):
    runs.interrupt()
    yield


app = FastAPI(lifespan=lifespan)


def error(status, detail):
    return JSONResponse(dict(code=f"http_{status}", detail=detail), status_code=status)


@app.exception_handler(HTTPError)
async def http_error(request, e):
    return error(e.status_code, e.detail)


@app.exception_handler(RequestValidationError)
async def invalid(request, e):
    return error(422, "Invalid request fields or bounds")


@app.middleware("http")
async def scope(request: Request, call_next):
    key = request.headers.get("X-Workspace-ID", "local")
    token = st.workspace_id.set(key)
    try:
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdigit():
                return error(411, "Content-Length required")
            if int(size) > int(os.getenv("RISK_MAX_BYTES", "10485760")):
                return error(413, "Request too large")
        if key != "local":
            with st.db() as c:
                if not c.execute(
                    "SELECT 1 FROM records WHERE workspace='local' AND kind='workspaces' AND id=?",
                    (key,),
                ).fetchone():
                    return error(404, "Unknown workspace")
        return await call_next(request)
    except FileNotFoundError:
        return error(404, "Resource not found")
    except InputError as e:
        return error(422, str(e))
    except (ValueError, KeyError):
        return error(422, "Invalid input or lifecycle transition")
    except Exception as e:
        logging.error('{"event":"request_failure","type":"%s"}', type(e).__name__)
        return error(500, "Operation failed")
    finally:
        st.workspace_id.reset(token)


def check(df):
    if df.empty or not df.columns.is_unique:
        raise InputError("Empty or duplicate columns")
    if len(df) > 100000 or len(df.columns) > 500 or df.size > 3000000:
        raise HTTPException(413, "Dataset too large")
    return df.reset_index(drop=True)


def parse(raw):
    try:
        reader = csv.reader(
            io.StringIO(raw.removeprefix("\ufeff"), newline=""), strict=True
        )
        header = next(reader)
        if (
            len(set(header)) != len(header)
            or not all(k.strip() for k in header)
            or not header
        ):
            raise ValueError()

        def records():
            for i, row in enumerate(reader, 1):
                if i > 100000 or len(header) > 500 or i * len(header) > 3000000:
                    raise HTTPException(413, "Dataset too large")
                if not row:
                    row = [""] * len(header)
                if len(row) != len(header):
                    raise InputError("Inconsistent column counts")
                yield row

        frame = check(pd.DataFrame.from_records(records(), columns=header))
        frame.attrs["raw_csv"] = True
        return frame
    except HTTPException:
        raise
    except Exception:
        raise InputError("Invalid CSV or inconsistent column counts")


def register(c, name, df, key=None):
    key = key or st.uid()
    df = check(df)
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(df, index=False).sort_values().values.tobytes()
    ).hexdigest()
    return st.put(
        c,
        "datasets",
        dict(
            fingerprint=fingerprint,
            dataset_id=key,
            name=name,
            rows=len(df),
            cols=len(df.columns),
            columns=list(df),
            raw_csv=df.attrs.get("raw_csv", False),
            dtypes=df.dtypes.astype(str).to_dict(),
        ),
        df,
        key,
    )


def _ensure_default_dataset():
    with st.db(True) as c:
        key = "sample_credit_1000"
        try:
            st.get(c, "datasets", key)
        except FileNotFoundError:
            register(
                c,
                key,
                generate_demo_credit_dataframe(n_rows=1000, seed=42, drift=0),
                key,
            )


class Record(Schema):
    model_config = ConfigDict(extra="allow")
    id: str
    created_at: str


class Job(Record):
    state: Literal["queued", "running", "cancelled", "failed", "succeeded"]
    experiment_id: str
    progress: int | None
    run_id: str | None = None


class Run(Record):
    run_id: str
    experiment_id: str
    dataset_id: str
    leaderboard: list[dict]
    detailed: dict
    selection_audit: dict


class Model(Record):
    model_id: str
    version: int
    model_name: str
    stage: str
    status: str
    metrics: dict
    feature_schema: list[dict]


class Saved(Schema):
    saved: Model
    registered_models: list[Model]


class Report(Record):
    model_id: str
    score_psi: float
    psi_status: str
    warnings: list[dict]
    overall_metrics: dict
    trend_analysis: list[dict]
    csi_table: list[dict]


class Named(BaseModel):
    name: str = Field(min_length=1, max_length=120)


@app.post("/api/v1/workspaces", status_code=201)
def create_workspace(req: Named):
    if st.workspace_id.get() != "local":
        raise HTTPException(409, "Use local workspace")
    with st.db(True) as c:
        return st.put(c, "workspaces", req.model_dump())


@app.post("/api/v1/experiments", status_code=201)
def experiment(req: Named):
    with st.db(True) as c:
        return st.put(c, "experiments", req.model_dump())


@app.get("/api/v1/history/{kind}")
def history(
    kind: str,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    model_id: str | None = None,
):
    with st.db() as c:
        return {"items": st.history(c, kind, limit, offset, model_id)}


@app.get("/api/v1/history/{kind}/{key}")
def detail(kind: str, key: str):
    with st.db() as c:
        return st.get(c, kind, key)


class Change(BaseModel):
    status: str
    reason: str
    validation_id: str | None = None


@app.post("/api/v1/models/{key}/status", response_model=Model)
def change(key: str, req: Change):
    return registry.transition(key, **req.model_dump())


class UploadCsvReq(BaseModel):
    dataset_name: str
    csv_content: str
    duration_cols: list[str] = Field(default_factory=list)


class FlattenJsonReq(BaseModel):
    dataset_name: str = "bureau_features"
    json_content: str
    subscriber_filter: str = ""


class DemoReq(BaseModel):
    dataset_name: str = "sample_credit_1000"
    n_rows: int = Field(default=1000, ge=100, le=5000)
    drift: float = Field(default=0.0, ge=0.0, le=2.0)


class EdaReq(BaseModel):
    data_schema: DataSchema | None = None
    id_col: str | None = None
    date_col: str | None = None
    dataset_id: str
    target_col: str | None = None


class ModelerRunReq(BaseModel):
    data_schema: DataSchema | None = None
    experiment_id: str | None = None
    group_col: str | None = None
    seed: int = 384
    calibration: str | None = None
    calibration_fraction: float = 0.2
    min_class_count: int = 1
    min_frequency: int | float | None = None
    dataset_id: str
    id_col: str | None = None
    target_col: str
    date_col: str | None = None
    exclude_date_from_features: bool = True
    drop_cols: list[str] = Field(default_factory=list)
    categorical_cols: list[str] = Field(default_factory=list)
    duration_cols: list[str] = Field(default_factory=list)
    miss_max: float = 35.0
    corr_max: float = 0.65
    vif_check: bool = False
    max_vif: float = 5.0
    scaling: bool = False
    split_mode: str = "Random"
    train_fraction: float = 0.70
    cv_folds: int = 5
    ks_table_rows: int = 10
    models: list[str] = Field(default_factory=lambda: ["LR", "LGBM", "XGB", "RNF"])
    custom_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    custom_tune_grid: dict[str, dict[str, list[Any]]] = Field(default_factory=dict)
    tune: bool = True
    tune_model_code: str = "AUTO"
    tune_scope: Literal["best", "top3", "all"] = "best"
    iterations: int = 12
    scoring_metric: str = "roc_auc"


class RenameModelReq(BaseModel):
    model_name: str
    previous_name: str


@app.post("/api/v1/models/{key}/rename", response_model=Model)
def rename_model(key: str, req: RenameModelReq):
    return registry.rename_model(key, **req.model_dump())


class SaveModelReq(BaseModel):
    model_name: str
    candidate_id: str
    refit_on_full: bool = False
    run_id: str | None = None
    description: str = ""


class TesterRunReq(BaseModel):
    warn_severity: Literal["info", "warning", "critical"] = "warning"
    alert_severity: Literal["info", "warning", "critical"] = "critical"
    period: str = "M"
    warn: float = 0.1
    alert: float = 0.25
    min_sample: int = 30
    compare_model_id: str | None = None
    model_id: str
    dataset_id: str | None = None
    csv_content: str | None = None
    use_demo_oot: bool = False
    drift: float = Field(0.6, ge=0, le=2)
    date_col: str | None = None
    target_col: str | None = None
    segment_col: str | None = None
    approve_cutoff_pd: float = 0.20
    llm_config: dict[str, Any] = Field(default_factory=dict)


class IndividualSimReq(BaseModel):
    model_id: str
    changes: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any]
    threshold: float = 0.30
    sensitivity_feature: str | None = None


class Policy(BaseModel):
    approve_max_pd: float
    review_max_pd: float


class BulkSimReq(BaseModel):
    policies: list[Policy] = Field(default_factory=list, max_length=20)
    model_id: str
    dataset_id: str | None = None
    csv_content: str | None = None
    use_demo_bulk: bool = False
    id_col: str | None = None
    approve_max_pd: float = 0.20
    review_max_pd: float = 0.35


class AdviseSetupReq(BaseModel):
    dataset_id: str
    target_col: str | None = None
    llm_config: dict[str, Any] = Field(default_factory=dict)


class ExplainParamReq(BaseModel):
    topic: str
    context: str = ""
    llm_config: dict[str, Any] = Field(default_factory=dict)


@app.get("/original-models")
def original_models():
    return []


@app.get("/api/workspace")
def workspace() -> dict[str, Any]:
    _ensure_default_dataset()
    return {
        "datasets": history("datasets", 100, 0)["items"],
        "model_catalog": MODEL_CATALOG,
        "registered_models": list_registered_models(),
    }


@app.post("/api/ingest/upload-csv")
def upload_csv(req: UploadCsvReq) -> dict[str, Any]:
    df = parse(req.csv_content)
    df.attrs["duration_cols"] = req.duration_cols
    converted = apply_duration_conversion(
        df.filter(items=req.duration_cols), req.duration_cols
    )
    if any(
        k not in df or (df[k].str.strip().ne("") & converted[k].isna()).any()
        for k in req.duration_cols
    ):
        raise InputError("Invalid duration column")
    with st.db(True) as c:
        return {"dataset": register(c, req.dataset_name, df)}


@app.post("/api/ingest/flatten-json")
def flatten_json(req: FlattenJsonReq):
    try:
        df = flatten_bureau_json(
            req.json_content, subscriber_filter=req.subscriber_filter
        )
    except Exception:
        raise InputError("Invalid bureau JSON")
    with st.db(True) as c:
        return {"dataset": register(c, req.dataset_name, df)}


@app.post("/api/ingest/demo")
def generate_demo(req: DemoReq):
    df = generate_demo_credit_dataframe(
        n_rows=req.n_rows, seed=42 + int(req.drift * 100), drift=req.drift
    )
    with st.db(True) as c:
        return {"dataset": register(c, req.dataset_name, df)}


@app.post("/api/eda")
def eda(req: EdaReq) -> dict[str, Any]:
    _ensure_default_dataset()
    raw = runs.dataset(req.dataset_id)
    cfg = configure(req.model_dump(exclude_unset=True))
    df, rules, audit = resolve(raw, cfg, review=True)
    summary = compute_eda_summary(df, target_col=cfg.get("target_col"))
    return st.clean(
        dict(
            **summary,
            data_schema=rules,
            conversion_audit=audit,
            raw_preview=raw.head(10).to_dict("records"),
        )
    )


@app.post("/api/advisor/recommend-setup")
def advisor_recommend_setup(req: AdviseSetupReq) -> dict[str, Any]:
    _ensure_default_dataset()
    eda_sum = compute_eda_summary(
        resolve(runs.dataset(req.dataset_id), req.model_dump(), review=True)[0],
        target_col=req.target_col,
    )
    return advise_modeling_setup(eda_sum, llm_cfg=req.llm_config)


@app.post("/api/advisor/explain-param")
def advisor_explain_param(req: ExplainParamReq) -> dict[str, Any]:
    return explain_parameter(req.topic, context=req.context, llm_cfg=req.llm_config)


def submit(req):
    _ensure_default_dataset()
    config = configure(
        {
            **req.model_dump(),
            "data_schema": req.data_schema.model_dump(exclude_unset=True)
            if req.data_schema
            else None,
        }
    )
    if not req.models or set(req.models) - MODEL_CATALOG.keys():
        raise InputError("Choose supported models")
    for group in (req.custom_params, req.custom_tune_grid):
        for code, params in group.items():
            if code not in MODEL_CATALOG or any(
                "__" in k
                or k
                in {
                    "callbacks",
                    "model_file",
                    "init_model",
                    "cache_prefix",
                    "device",
                    "n_jobs",
                    "nthread",
                }
                for k in params
            ):
                raise InputError("Unsupported estimator override")
    return runs.prepare(config)


@app.post("/api/v1/jobs", response_model=Job, status_code=202)
def job(req: ModelerRunReq, tasks: BackgroundTasks):
    j = submit(req)
    tasks.add_task(runs.execute, j["id"])
    return j


@app.get("/api/v1/jobs/{key}", response_model=Job)
def status(key: str):
    return detail("jobs", key)


@app.post("/api/v1/jobs/{key}/cancel", response_model=Job)
def cancel(key: str):
    with st.db(True) as c:
        j = st.get(c, "jobs", key)
        if j["state"] not in ("queued", "running"):
            raise HTTPException(409, "Already finished")
        j.update(state="cancelled")
        st.update(c, "jobs", j)
        st.put(c, "audit", dict(action="cancelled", job_id=key))
        return j


@app.post("/api/modeler/run", response_model=Run)
def run_modeler(req: ModelerRunReq):
    j = submit(req)
    result = runs.execute(j["id"])
    if not result:
        raise InputError("Training failed or cancelled. See job " + j["id"])
    return result


def latest(kind, key):
    if key:
        return key
    with st.db() as c:
        rows = st.history(c, kind, 1)
        if not rows:
            raise FileNotFoundError()
        return rows[0]["id"]


@app.post("/api/modeler/save", response_model=Saved)
def save(req: SaveModelReq):
    run = runs.restore(latest("runs", req.run_id))
    meta = save_model_to_registry(
        req.model_name, req.candidate_id, run, req.refit_on_full, req.description
    )
    return dict(saved=meta, registered_models=list_registered_models())


def sample(req, demo):
    if sum([bool(req.dataset_id), req.csv_content is not None, demo]) != 1:
        raise InputError("Select exactly one data source")
    if demo:
        return generate_demo_credit_dataframe(
            n_rows=450, seed=777, drift=getattr(req, "drift", 0.25)
        )
    if req.csv_content is not None:
        return parse(req.csv_content)
    return runs.dataset(req.dataset_id)


@app.post("/api/tester/run", response_model=Report)
@app.post("/api/v1/validations", response_model=Report)
def test_model(req: TesterRunReq, request: Request):
    kind = "validations" if request.url.path.endswith("validations") else "monitoring"
    df = sample(req, req.use_demo_oot)
    settings = req.model_dump(
        exclude={
            "model_id",
            "dataset_id",
            "csv_content",
            "use_demo_oot",
            "llm_config",
            "compare_model_id",
            "drift",
        }
    )
    result = st.clean(run_model_tester(load_model_bundle(req.model_id), df, **settings))
    if req.compare_model_id:
        other = run_model_tester(
            load_model_bundle(req.compare_model_id), df, **settings
        )
        result["comparison"] = dict(
            model_id=req.compare_model_id,
            overall_metrics=other["overall_metrics"],
            score_psi=other["score_psi"],
        )
    if kind == "validations" and not req.dataset_id:
        raise InputError("Register a validation dataset first")
    if req.csv_content is not None:
        result["input_digest"] = hashlib.sha256(req.csv_content.encode()).hexdigest()
    if req.use_demo_oot:
        result["demo_drift"] = req.drift
    result.update(
        source="demo" if req.use_demo_oot else "dataset" if req.dataset_id else "csv",
        ai_memo=advise_tester_results(result, req.llm_config),
        dataset_id=req.dataset_id,
        settings=settings,
    )
    with st.db(True) as c:
        prev = st.history(c, kind, 1, model_id=req.model_id)
        if prev:
            old = prev[0]
            result["previous"] = dict(
                id=old["id"],
                score_psi=old["score_psi"],
                overall_metrics=old["overall_metrics"],
            )
            if old["settings"]["target_col"] == req.target_col:
                result["changes"] = {
                    k: result["overall_metrics"][k] - old["overall_metrics"][k]
                    for k in (
                        "roc_auc",
                        "brier_score",
                        "ece",
                        "observed_bad_rate_pct",
                        "mean_pred_pd_pct",
                    )
                    if old["overall_metrics"][k] is not None
                    and result["overall_metrics"][k] is not None
                }
        return st.put(c, kind, result)


@app.post("/api/simulator/individual")
def individual(req: IndividualSimReq):
    bundle = load_model_bundle(req.model_id)
    out = simulate_individual_case(
        bundle, req.inputs, req.threshold, req.sensitivity_feature, strict=True
    )
    out["model_id"] = req.model_id
    if req.changes:
        if set(req.changes) - set(bundle["metadata"]["retained_features"]):
            raise InputError("Change retained features only")
        modified = simulate_individual_case(
            bundle, {**req.inputs, **req.changes}, req.threshold, strict=True
        )
        out.update(
            modified=modified,
            pd_delta=modified["pd_probability"] - out["pd_probability"],
        )
    if os.getenv("RISK_SIM_HISTORY") == "1":
        with st.db(True) as c:
            st.put(
                c,
                "simulations",
                {k: out[k] for k in ("model_id", "policy", "pd_probability")},
            )
    return st.clean(out)


@app.post("/api/simulator/bulk")
def bulk(req: BulkSimReq):
    df = sample(req, req.use_demo_bulk)
    out = simulate_bulk_cases(
        load_model_bundle(req.model_id),
        df,
        req.id_col,
        req.approve_max_pd,
        req.review_max_pd,
        [p.model_dump() for p in req.policies],
    )
    with st.db(True) as c:
        summary = {
            k: out[k]
            for k in ("model_id", "policy", "summary", "scenarios", "total_rows")
        }
        out["export_id"] = st.put(c, "exports", summary, out.pop("export_csv"))["id"]
        if os.getenv("RISK_SIM_HISTORY") == "1":
            st.put(c, "simulations", dict(**summary, export_id=out["export_id"]))
    return st.clean(out)


@app.get("/api/simulator/download")
def download_bulk(export_id: str | None = None):
    key = latest("exports", export_id)
    with st.db() as c:
        csv_txt = st.get(c, "exports", key, True)[1]
    return Response(
        csv_txt,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=scored_simulation.csv"},
    )


# Keep API-only installations usable without Node or a compiled UI.
if (FRONTEND_DIR / "index.html").is_file():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="studio")
