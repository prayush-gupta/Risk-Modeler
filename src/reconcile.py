import io

import numpy as np
import pandas as pd

from src.eda import apply_duration_conversion
from src.schema import InputError, convert


def align(bundle, df, id_col=None, strict=True):
    if df.empty or not df.columns.is_unique:
        raise InputError("Empty sample or duplicate columns")
    meta = bundle["metadata"]
    cols = meta["feature_cols"]
    retained = meta["retained_features"]
    schema = meta.get("data_schema")
    if schema and schema.get("version") != 1:
        raise InputError("Unsupported model schema version")
    rules = schema["columns"] if schema else {}
    id_rule = rules.get(meta.get("id_col"))
    if id_col in df and id_rule:
        if convert(df[id_col], id_rule)[0].isna().any():
            raise InputError("Missing identifiers")
    if id_col and (
        id_col not in df
        or df[id_col].isna().any()
        or df[id_col].astype(str).duplicated().any()
        or df[id_col].astype(str).str.strip().eq("").any()
    ):
        raise InputError("Missing or duplicate identifiers")
    missing = [k for k in cols if k not in df]
    extra = [k for k in df if k not in cols]
    warnings = []

    def warn(code, col, n):
        if n:
            warnings.append(dict(code=code, feature=col, count=int(n)))

    for k, r in rules.items():
        if k in df and r["role"] == "customer_id":
            warn("missing_customer_id", k, convert(df[k], r)[1]["missing"])
    if meta.get("id_col") and not id_col:
        warn("application_id_absent", meta["id_col"], len(df))
    for k in missing:
        warn("missing_column", k, len(df))
    for k in extra:
        warn("ignored", k, len(df))
    x = df.reindex(columns=cols)
    audit = {}
    if not schema:
        warn("legacy_schema_retrain", None, 1)
        if df.attrs.get("raw_csv"):
            x = pd.read_csv(
                io.StringIO(df.to_csv(index=False)), skip_blank_lines=False
            ).reindex(columns=cols)
            x.index = df.index
        legacy_input = x
        x = apply_duration_conversion(legacy_input, meta["duration_cols"])
    for k in cols:
        p = bundle["reference"]["features"][k]
        s = x[k]
        if schema:
            if any(isinstance(v, (list, dict)) for v in s):
                raise InputError("Provide scalar feature values")
            s, audit[k] = convert(s, rules[k])
            if k in missing:
                audit[k].update(original_missing=0, absent_column=len(df))
            if audit[k]["invalid"] and rules[k]["scoring_invalid"] == "reject":
                raise InputError("Invalid feature values for saved type")
            warn("invalid_to_missing", k, audit[k]["invalid"])
            x[k] = s
        elif k in meta["duration_cols"] and (legacy_input[k].notna() & s.isna()).any():
            raise InputError("Invalid duration")
        if (
            k == meta.get("date_col")
            and pd.to_datetime(s.dropna(), format="ISO8601", errors="coerce")
            .isna()
            .any()
        ):
            raise InputError("Invalid date feature")
        if "edges" in p:
            v = pd.to_numeric(s, errors="coerce")
            if (v.isna() & s.notna()).any() or not np.isfinite(v.dropna()).all():
                raise InputError("Invalid numeric feature")
            if p["edges"]:
                warn(
                    "outside_reference_range",
                    k,
                    ((v < p["edges"][0]) | (v > p["edges"][-1])).sum(),
                )
            x[k] = v
        else:
            if any(
                not isinstance(a, (str, int, float, bool, np.number))
                for a in s.dropna()
            ):
                raise InputError("Invalid categorical value")
            if (
                schema
                and rules[k].get("unknown") == "reject"
                and (~s.dropna().astype(str).isin(p["categories"])).any()
            ):
                raise InputError("Unseen category")
            warn(
                "unseen_category",
                k,
                (~s.dropna().astype(str).isin(p["categories"])).sum(),
            )
            x[k] = s.astype(object).where(s.notna(), np.nan)
    sparse = x[retained].isna().mean(axis=1) > 0.5
    if (
        not schema
        and (x[retained].isna().all(axis=1).any() or (strict and sparse.any()))
    ) or not any(k in df for k in retained):
        raise InputError("Insufficient retained features supplied")
    warn("incomplete_scenario", None, sparse.sum())
    imputed = {k: int(x[k].isna().sum()) for k in retained if x[k].isna().any()}
    for k, n in imputed.items():
        warn("model_imputation", k, n)
    return x, dict(
        expected=len(cols),
        expected_columns=cols,
        matched_columns=[k for k in cols if k in df],
        conversion_audit=audit,
        legacy=not bool(schema),
        datatype_mismatches={k: a["invalid"] for k, a in audit.items() if a["invalid"]},
        unknown_categories={
            w["feature"]: w["count"] for w in warnings if w["code"] == "unseen_category"
        },
        matched=len(cols) - len(missing),
        missing_added=missing,
        extra_ignored=extra,
        supplied={k: int(x[k].count()) for k in cols},
        model_imputed=imputed,
        application_defaults={},
        warnings=warnings,
    )
