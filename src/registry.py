"""Versioned registration. Candidate objects remain fitted on their original partition."""

from sklearn.base import clone

from src import storage as store
from src.reconcile import InputError
from src.reference import reference
from src.schema import fitted_treatment


def _checked_name(model_name):
    name = model_name.strip()
    if not name or len(name) > 120:
        raise InputError("Enter a model name of 1 to 120 characters.")
    return name


def rename_model(key, model_name, previous_name):
    """Names group versions. Change the group atomically without moving artifacts."""
    name = _checked_name(model_name)
    with store.db(True) as c:
        model = store.get(c, "models", key)
        if model["model_name"] != previous_name:
            raise InputError("This model was renamed. Refresh the library first.")
        if name == previous_name:
            return model
        rows = c.execute(
            """SELECT id, json_extract(data,'$.model_name') AS name FROM records
            WHERE workspace=? AND kind='models' AND name IN (?,?)""",
            (store.workspace_id.get(), previous_name, name),
        ).fetchall()
        if any(row["name"] == name for row in rows):
            raise InputError("That name belongs to another model. Choose a different name.")
        for row in rows:
            version = store.get(c, "models", row["id"])
            version["model_name"] = name
            store.update(c, "models", version)
            store.put(c, "audit", dict(action="renamed", model_id=version["id"],
                                       previous_name=previous_name, model_name=name))
        return store.get(c, "models", key)


def save_model_to_registry(
    model_name, candidate_id, run_res, refit_on_full=False, description=""
):
    name = _checked_name(model_name)
    r = run_res
    if candidate_id not in r["candidates"]:
        raise FileNotFoundError("Candidate")
    evaluated = r["candidates"][candidate_id]
    row = next(x for x in r["leaderboard"] if x["candidate_id"] == candidate_id)
    versions = [(evaluated, "evaluated", r["X_train"])]
    if refit_on_full:
        if r["detailed"][candidate_id].get("calibration", {}).get("method"):
            raise InputError(
                "Calibrated models require a separate calibration partition"
            )
        fitted = clone(evaluated).fit(r["X_all"], r["y_all"])
        versions.append((fitted, "refitted", r["X_all"]))
    prepared = []
    for pipe, stage, x in versions:
        ref = reference(pipe, x)
        original = stage == "evaluated"
        schema = []
        for field in r["feature_schema"]:
            col = field["name"]
            p = ref["features"][col]
            if "categories" in p:
                cats = p["categories"][:25]
                schema.append(
                    dict(
                        name=col,
                        kind="categorical",
                        categories=cats,
                        default=cats[0] if cats else None,
                    )
                )
            else:
                s = x[col]
                schema.append(
                    dict(
                        name=col,
                        kind="numeric",
                        min=s.min(),
                        max=s.max(),
                        mean=s.mean(),
                        median=s.median(),
                    )
                )
        retained = list(pipe.named_steps["preprocessor"].feature_names_in_)
        meta = {
            k: r.get(k)
            for k in (
                "id_col",
                "target_col",
                "date_col",
                "feature_cols",
                "duration_cols",
                "categorical_override",
                "run_id",
                "dataset_id",
                "experiment_id",
                "training_config",
                "data_schema",
                "conversion_audit",
            )
        }
        meta.update(
            model_id=store.uid(),
            model_name=name,
            description=description,
            candidate_id=candidate_id,
            model_label=row["model_label"],
            variant=row["variant"],
            stage=stage,
            status="registered",
            validation_status="unreviewed",
            approval_history=[],
            feature_schema=schema,
            retained_features=retained,
            selection_audit=r["detailed"][candidate_id].get(
                "selection_audit", r["selection_audit"]
            )
            if original
            else {"retained_features": retained, "treatment": fitted_treatment(pipe)},
            metrics=row if original else {},
            detailed_eval=r["detailed"][candidate_id] if original else {},
            metrics_provenance="development CV and holdout" if original else None,
            parameters=r["detailed"][candidate_id]["params"]
            if original
            else pipe.named_steps["clf"].get_params(),
            calibration=r["detailed"][candidate_id].get("calibration")
            if original
            else None,
            training_date_range=r.get("date_ranges", {}).get(stage),
            reference_population=dict(
                source="training partition" if original else "all labeled rows",
                rows=len(x),
            ),
            software=store.software(),
        )
        prepared.append((meta, dict(pipeline=pipe, reference=ref)))
    with store.db(True) as c:
        previous = c.execute(
            """SELECT count(*) FROM records WHERE workspace=? AND kind='models'
            AND json_extract(data,'$.model_name')=?""",
            (store.workspace_id.get(), name),
        ).fetchone()[0]
        parent = None
        for i, (meta, obj) in enumerate(prepared, previous + 1):
            meta.update(version=i, parent_model_id=parent)
            result = store.put(c, "models", meta, obj, meta["model_id"])
            parent = meta["model_id"]
        return result


def load_model_bundle(model_id):
    with store.db() as c:
        meta, obj = store.get(c, "models", model_id, True)
    if not meta.get("data_schema"):
        meta["schema_warning"] = (
            "Legacy preprocessing. Retrain from original data to guarantee stable types and identifiers."
        )
    return dict(metadata=meta, **obj)


def list_registered_models():
    with store.db() as c:
        return store.history(c, "models", -1)


def transition(key, status, reason, validation_id=None):
    allowed = {
        "registered": ["approved", "retired"],
        "approved": ["active", "retired"],
        "active": ["retired"],
        "retired": ["archived"],
    }
    with store.db(True) as c:
        m = store.get(c, "models", key)
        if status not in allowed.get(m["status"], []) or not reason.strip():
            raise ValueError("Invalid lifecycle change")
        if status == "approved":
            v = store.get(c, "validations", validation_id)
            if (
                v["model_id"] != key
                or v["overall_metrics"]["roc_auc"] is None
                or v["dataset_id"] == m["dataset_id"]
            ):
                raise InputError(
                    "Review a separate labeled validation sample for this version"
                )
            training = store.get(c, "datasets", m["dataset_id"])
            sample = store.get(c, "datasets", v["dataset_id"])
            if (
                training.get("fingerprint") == sample.get("fingerprint")
                or v["settings"]["target_col"] != m["target_col"]
            ):
                raise InputError(
                    "Validation requires distinct data and matching target"
                )
            m["validation_status"] = "reviewed"
        if status == "active" and any(
            x["model_name"] == m["model_name"] and x["status"] == "active"
            for x in store.history(c, "models", -1)
        ):
            raise ValueError("Retire the current active version first")
        event = store.put(
            c,
            "audit",
            dict(
                action=status,
                previous=m["status"],
                model_id=key,
                reason=reason,
                validation_id=validation_id,
            ),
        )
        m["approval_history"].append(event)
        m["status"] = status
        store.update(c, "models", m)
        return m
