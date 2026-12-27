"""Persist candidates and positional splits. Rebuild inputs from immutable snapshots."""

import logging

import numpy as np
import pandas as pd

from src import schema
from src import storage as store
from src.eda import apply_duration_conversion
from src.modeler import run_modeling_pipeline


def dataset(key):
    with store.db() as c:
        return store.get(c, "datasets", key, True)[1]


def prepare(config):
    with store.db(True) as c:
        store.get(c, "datasets", config["dataset_id"])
        eid = config.pop("experiment_id", None)
        if eid:
            store.get(c, "experiments", eid)
        else:
            eid = store.put(c, "experiments", {"name": "Training experiment"})["id"]
        return store.put(
            c,
            "jobs",
            dict(state="queued", experiment_id=eid, training_config=config, progress=0),
        )


def execute(key):
    with store.db(True) as c:
        job = store.get(c, "jobs", key)
        if job["state"] != "queued":
            return job
        job.update(state="running", progress=None)
        store.update(c, "jobs", job)
    cfg = job["training_config"]
    try:
        df = dataset(cfg["dataset_id"])
        r = run_modeling_pipeline(df, cfg)
        rid = store.uid()
        r.update(
            software=store.software(),
            run_id=rid,
            dataset_id=cfg["dataset_id"],
            experiment_id=job["experiment_id"],
            job_id=key,
        )
        if cfg.get("date_col") in df:
            df[cfg["date_col"]] = schema.convert(
                df[cfg["date_col"]], r["data_schema"]["columns"][cfg["date_col"]]
            )[0]
            dates = pd.to_datetime(
                df[cfg["date_col"]].astype(str),
                format="mixed",
                errors="coerce",
                utc=True,
            )
            r["date_ranges"] = {}
            for stage, s in [
                ("evaluated", dates.iloc[r["split_info"]["train"]]),
                ("refitted", dates),
            ]:
                if s.count():
                    r["date_ranges"][stage] = [s.min().isoformat(), s.max().isoformat()]
        for k in ("X_train", "X_all", "y_train", "y_all", "development_candidates"):
            r.pop(k, None)
        for group in ("failures", "trials"):
            for record in r.get(group, []):
                if "error" in record and record["error"]:
                    record["error"] = "Candidate fit failed"
        candidates = r.pop("candidates")
        split = r.pop("split_info")
        with store.db(True) as c:
            if store.get(c, "jobs", key)["state"] == "cancelled":
                return None
            result = store.put(
                c, "runs", r, dict(candidates=candidates, split_info=split), rid
            )
            job.update(state="succeeded", run_id=rid, progress=100)
            store.update(c, "jobs", job)
            return result
    except Exception as exc:
        logging.getLogger(__name__).warning(
            '{"event":"training_failed","job_id":"%s","type":"%s"}',
            key,
            type(exc).__name__,
        )
        with store.db(True) as c:
            if store.get(c, "jobs", key)["state"] != "cancelled":
                job.update(
                    state="failed",
                    error=str(exc)
                    if isinstance(exc, schema.InputError)
                    else "Training failed. Check target, split, features and estimator settings.",
                )
                store.update(c, "jobs", job)


def restore(key):
    with store.db() as c:
        r, obj = store.get(c, "runs", key, True)
    df = dataset(r["dataset_id"])
    if r.get("data_schema"):
        df = schema.restore(df, r["data_schema"])
        x = df[r["feature_cols"]]
    else:
        x = apply_duration_conversion(df, r["duration_cols"])[
            r["feature_cols"]
        ].replace([np.inf, -np.inf], np.nan)
        for k in x:
            if k in r["categorical_override"] or pd.api.types.is_bool_dtype(x[k]):
                x[k] = x[k].astype(object)
    return dict(
        **r,
        **obj,
        X_all=x,
        X_train=x.iloc[obj["split_info"]["train"]],
        y_all=pd.to_numeric(df[r["target_col"]]).astype(int),
    )


def interrupt():
    with store.db(True) as c:
        c.execute("""UPDATE records SET data=json_set(data,'$.state','failed','$.error','Interrupted by restart')
        WHERE kind='jobs' AND json_extract(data,'$.state') IN ('queued','running')""")
