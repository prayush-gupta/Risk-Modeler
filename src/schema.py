"""Lossless source cells -> versioned logical columns -> fold-local treatment."""

import re
from decimal import Decimal
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from sklearn.base import BaseEstimator, TransformerMixin

from src.eda import parse_duration_to_months


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    missing_tokens: list[str] = Field(default_factory=list)
    invalid: Literal["convert_to_missing", "reject"] = "convert_to_missing"


class Defaults(Options):
    missing_tokens: list[str] = ["NULL", "null", "NaN", "N/A", "None"]
    text_length: int = Field(default=80, ge=1)
    numeric_rate: float = Field(default=0.95, gt=0, le=1)
    sparse_rate: float = Field(default=0.5, ge=0, le=1)
    code_levels: int = Field(default=12, ge=1)
    numeric: Literal["median", "mean", "most_frequent"] = "median"
    categorical: Literal["missing", "most_frequent"] = "missing"


class Column(Options):
    logical_type: str = ""
    role: Literal[
        "application_id", "customer_id", "target", "date", "predictor", "excluded"
    ] = "predictor"
    date_format: str = ""
    unit: Literal["years", "months"] = "months"
    decimal: Literal[".", ","] = "."
    thousands: Literal["", ",", ".", " "] = ""
    percent: bool = False
    trim: bool = False
    ignore_case: bool = False
    unknown: Literal["ignore", "reject"] = "ignore"
    imputation: str | None = None
    constant: str | float = ""
    indicator: bool = False
    automatic: bool = False
    scoring_invalid: Literal["convert_to_missing", "reject"] = "reject"


class DataSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    defaults: Defaults = Field(default_factory=Defaults)
    columns: dict[str, Column] = Field(default_factory=dict)


DEFAULTS = Defaults().model_dump(exclude={"invalid"})
NUMERIC = {"integer", "decimal", "duration"}
IDS = {"application_id", "customer_id"}
TYPES = NUMERIC | {
    "categorical",
    "numeric_category",
    "boolean",
    "date",
    "datetime",
    "identifier",
    "text",
}


class InputError(ValueError):
    """Only raise with safe messages, never applicant values."""


def role_for(k):
    k = k.lower()
    if k in ("id", "application_id", "app_id"):
        return "application_id"
    if k in ("customer_id", "client_id"):
        return "customer_id"
    if k in ("default", "target", "default_flag", "bad", "label"):
        return "target"
    if k in ("date", "application_date", "app_date"):
        return "date"
    if re.search(r"(_id|name|email|phone|account_number)$", k):
        return "excluded"
    return "predictor"


def configure(cfg):
    cfg = dict(cfg)
    for k, o in (cfg.get("data_schema") or {}).get("columns", {}).items():
        role = o.get("role")
        if role in ("application_id", "target", "date"):
            field = {
                "application_id": "id_col",
                "target": "target_col",
                "date": "date_col",
            }[role]
            if cfg.get(field) and cfg[field] != k:
                raise InputError("Conflicting column roles")
            cfg[field] = k
    keys = [cfg.get(k) for k in ("id_col", "target_col", "date_col") if cfg.get(k)]
    if len(set(keys)) != len(keys):
        raise InputError("Choose different ID, target and date columns")
    return cfg


def cells(s, r):
    raw = s.astype("string")
    blank = raw.isna() | raw.str.strip().eq("")
    token = ~blank & raw.str.strip().isin(r["missing_tokens"])
    v = raw.mask(blank | token)
    if r.get("trim"):
        v = v.str.strip()
    if r.get("ignore_case"):
        v = v.str.casefold()
    return v, blank, token


def numbers(v, r):
    a = v.str.strip()
    sep = r.get("decimal", ".")
    group = r.get("thousands", "")
    if group and group == sep:
        raise InputError("Choose different separators")
    if r.get("percent"):
        a = a.str.removesuffix("%")
    if group:
        g = re.escape(group)
        valid = a.str.fullmatch(
            r"[+-]?(?:\d{1,3}(?:" + g + r"\d{3})+|\d+)(?:" + re.escape(sep) + r"\d+)?"
        )
        a = a.where(valid).str.replace(group, "", regex=False)
    if sep != ".":
        a = a.where(~a.str.contains(".", regex=False)).str.replace(
            sep, ".", regex=False
        )
    n = pd.to_numeric(a, errors="coerce").astype(float)
    n = n.where(np.isfinite(n))
    return a, n / 100 if r.get("percent") else n


def dates(v, r):
    fmt = r.get("date_format") or "ISO8601"
    if fmt != "ISO8601" and not ("%Y" in fmt and "%m" in fmt and "%d" in fmt):
        raise InputError("Use a full date format such as %d/%m/%Y")
    try:
        return pd.to_datetime(v, format=fmt, utc=True, errors="coerce")
    except (ValueError, re.error) as exc:
        raise InputError("Check date format") from exc


def infer(v, k, r, d):
    v = v.dropna()
    _, n = numbers(v, r)
    rate = n.notna().mean() if len(v) else 0
    date_like = r["role"] == "date" or bool(
        len(v) and v.str.match(r"\d{1,4}[-/]\d{1,2}[-/]\d").mean() >= d["numeric_rate"]
    )
    dr = float(dates(v, r).notna().mean()) if date_like and len(v) else None
    zeros = bool(v.str.match(r"0\d").any())
    codes = bool(
        rate >= d["numeric_rate"]
        and n.nunique() <= d["code_levels"]
        and n.nunique() < len(v)
        and (n.dropna() % 1 == 0).all()
    )
    if (
        r["role"] in IDS
        or role_for(k) in IDS
        or re.search(r"postal|zip|account_number|_id$", k, re.IGNORECASE)
    ):
        t = "text"
    elif date_like:
        t = "datetime" if v.str.contains(":").any() else "date"
    elif not len(v):
        t = "text"
    elif v.str.lower().isin(["true", "false", "yes", "no"]).all():
        t = "boolean"
    elif zeros and r["role"] != "target":
        t = "categorical"
    elif r.get("percent"):
        t = "decimal"
    elif rate >= d["numeric_rate"]:
        t = "integer" if (n.dropna() % 1 == 0).all() else "decimal"
        if (
            codes
            and re.search("status|code|type", k, re.IGNORECASE)
            and r["role"] != "target"
        ):
            t = "numeric_category"
    elif (
        v.str.contains(r"(?i)\d\s*(?:years?|months?|yrs?|mos?)").mean()
        >= d["numeric_rate"]
    ):
        t = "duration"
    elif v.str.len().median() > d["text_length"]:
        t = "text"
    else:
        t = "categorical"
    return t, {
        "numeric_rate": float(rate),
        "date_rate": dr,
        "leading_zeros": zeros,
        "possible_codes": codes,
        "unique": len(v.unique()),
        "samples": v.unique()[:4].tolist(),
        "possible_id": bool(len(v) and v.is_unique),
    }


def convert(s, r, review=False):
    v, blank, token = cells(s, r)
    t = r["logical_type"]
    if t in ("integer", "decimal", "numeric_category"):
        a, out = numbers(v, r)
        if t == "integer":
            out = out.where(out % 1 == 0)
        if t == "numeric_category":

            def code(x):
                num = Decimal(x)
                if not num:
                    return "0"
                if num.adjusted() < -324:
                    raise InputError("Numeric code out of range")
                value = format(num, "f")
                return value.rstrip("0").rstrip(".") if "." in value else value

            out = a.where(out.notna()).map(code, na_action="ignore")
    elif t == "duration":
        if r.get("unit") == "years":
            v = v.where(~v.str.strip().str.fullmatch(r"\d+(?:\.\d+)?"), v + " years")
        out = v.map(parse_duration_to_months).astype(float)
    elif t in ("date", "datetime"):
        dt = dates(v, r)
        if t == "date":
            dt = dt.where(dt == dt.dt.normalize())
        out = dt.map(
            lambda x: x.isoformat() if t == "datetime" else x.date().isoformat(),
            na_action="ignore",
        )
    elif t == "boolean":
        out = v.str.lower().map(
            {
                "true": "1",
                "false": "0",
                "yes": "1",
                "no": "0",
                "1": "1",
                "0": "0",
                "1.0": "1",
                "0.0": "0",
            }
        )
    else:
        out = v
    if t not in NUMERIC:
        out = out.astype(object).where(out.notna(), np.nan)
    if r["role"] == "target":
        target = pd.to_numeric(out, errors="coerce")
        out = target.where(target.isin([0, 1])).astype(float)
    bad = v.notna() & out.isna()
    count = int(bad.sum())
    if count and not review and r["invalid"] == "reject" and r["role"] != "excluded":
        raise InputError("Invalid entries for confirmed type. Review column settings.")
    audit = {
        "rows": len(s),
        "non_missing": int(out.count()),
        "original_missing": int(blank.sum()),
        "placeholders": int(token.sum()),
        "invalid": count,
        "invalid_pct": round(100 * count / max(len(s), 1), 2),
        "missing": int(out.isna().sum()),
        "missing_pct": round(100 * out.isna().mean(), 2),
        "converted": int(out.count())
        if t not in ("text", "identifier", "categorical")
        else 0,
    }
    if review:
        audit.update(
            problem_rows=(np.flatnonzero(bad)[:4] + 1).tolist(),
            examples=s[bad].head(4).astype(str).tolist(),
            duplicate=bool(out.dropna().duplicated().any()),
        )
    return out, audit


def resolve(df, cfg, train=None, review=False, only=None):
    """Review all source rows or freeze automatic predictor types on train positions."""
    spec = cfg.get("data_schema") or {}
    d = {**DEFAULTS, **spec.get("defaults", {})}
    overrides = spec.get("columns", {})
    if set(overrides) - set(df):
        raise InputError("Unknown schema column")
    if any(
        cfg.get(key) and cfg[key] not in df
        for key in ("id_col", "date_col", "target_col")
    ):
        raise InputError("Missing selected role column")
    roles = {
        cfg.get("group_col"): "customer_id",
        cfg.get("id_col"): "application_id",
        cfg.get("date_col"): "date",
        cfg.get("target_col"): "target",
    }
    rules, report, data = {}, {}, {}
    for k in df:
        o = overrides.get(k, {})
        role = roles.get(k, o.get("role", "predictor"))
        if only and role not in only:
            continue
        if role == "predictor" and (
            k in cfg.get("drop_cols", []) or o.get("logical_type") == "identifier"
        ):
            role = "excluded"
        ident = (
            role in IDS
            or o.get("logical_type") == "identifier"
            or (role_for(k) in IDS and not o.get("logical_type"))
        )
        r = {
            "missing_tokens": [] if ident else d["missing_tokens"],
            "invalid": d.get("invalid", "convert_to_missing"),
        }
        r.update(o, role=role)
        r.setdefault("scoring_invalid", o.get("invalid", d.get("invalid", "reject")))
        if ident:
            r.update(trim=False, ignore_case=False)
        s = df[k] if train is None else df[k].iloc[train]
        v, *_ = cells(s, r)
        if review or not o.get("logical_type"):
            t, info = infer(v, k, r, d)
        else:
            t = o["logical_type"]
        if k in cfg.get("duration_cols", []) or k in df.attrs.get("duration_cols", []):
            t = "duration"
        if k in cfg.get("categorical_cols", []):
            t = "numeric_category" if t in NUMERIC else "categorical"
        kind = "text" if role in IDS else o.get("logical_type") or t
        if r.get("percent") and kind != "decimal":
            raise InputError("Select decimal for percentage values")
        if kind not in TYPES:
            raise InputError("Unknown logical type")
        numeric = kind in NUMERIC
        strategy = o.get("imputation") or d["numeric" if numeric else "categorical"]
        if strategy not in (
            {"mean", "median", "most_frequent", "constant"}
            if numeric
            else {"missing", "most_frequent", "constant"}
        ):
            raise InputError("Incompatible missing treatment")
        if strategy == "constant":
            try:
                if numeric and not np.isfinite(float(r["constant"])):
                    raise ValueError()
                if not numeric and not str(r["constant"]):
                    raise ValueError()
            except (KeyError, ValueError, TypeError):
                raise InputError("Provide a valid fill value")
        r.update(
            logical_type=kind,
            imputation=strategy,
            indicator=o.get("indicator", numeric),
            automatic=not bool(o.get("logical_type")),
        )
        if role in IDS | {"target", "excluded"} or (
            role == "date" and cfg.get("exclude_date_from_features", True)
        ):
            r.update(imputation=None, indicator=False)
        if role == "date" and kind not in ("date", "datetime"):
            raise InputError("Choose date or datetime for the date column")
        data[k], audit = convert(df[k], r, review)
        if train is not None:
            audit["training_missing"] = int(data[k].iloc[train].isna().sum())
            audit["training_invalid"] = int(
                (data[k].iloc[train].isna() & v.notna()).sum()
            )
        if (
            not review
            and role == "date"
            and audit["invalid"]
            and cfg.get("split_mode") == "Chronological"
        ):
            raise InputError("Check dates and supply an explicit date format")
        if (
            not review
            and role in IDS
            and (
                audit["missing"]
                or role == "application_id"
                and data[k].duplicated().any()
            )
        ):
            raise InputError("Missing or duplicate identifiers")
        rules[k] = r
        report[k] = audit
        if review:
            audit.update(
                info,
                suggested=t,
                suggested_role=role_for(k),
                sparse=v.isna().mean() >= d["sparse_rate"],
            )
    return pd.DataFrame(data, index=df.index), {"version": 1, "columns": rules}, report


def restore(df, schema):
    return pd.DataFrame(
        {k: convert(df[k], r)[0] for k, r in schema["columns"].items()}, index=df.index
    )


class Treatment(TransformerMixin, BaseEstimator):
    """Fit only inside the estimator pipeline, after fold-specific selection."""

    def __init__(self, rules, numeric):
        self.rules = rules
        self.numeric = numeric

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.statistics_ = []
        indicators = []
        for i, k in enumerate(X):
            r = self.rules[k]
            s = X[k].dropna()
            method = r["imputation"]
            if method == "constant":
                fill = float(r["constant"]) if self.numeric else str(r["constant"])
            elif method == "most_frequent":
                fill = s.mode().iloc[0]
            elif self.numeric:
                fill = s.mean() if method == "mean" else s.median()
            else:
                fill = None
            self.statistics_.append(fill)
            if r["indicator"] and X[k].isna().any():
                indicators.append(i)
        self.indicator_ = SimpleNamespace(features_=np.array(indicators, dtype=int))
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(
            [
                *self.feature_names_in_,
                *[
                    "missingindicator_" + self.feature_names_in_[i]
                    for i in self.indicator_.features_
                ],
            ],
            dtype=object,
        )

    def transform(self, X):
        values = []
        for k, fill in zip(self.feature_names_in_, self.statistics_):
            s = X[k]
            if self.numeric:
                s = s.fillna(fill)
            else:
                s = s.astype("string").radd("value:")
                s = s.fillna("missing" if fill is None else "value:" + fill)
            values.append(s.to_numpy())
        for i in self.indicator_.features_:
            flag = X[self.feature_names_in_[i]].isna()
            values.append(
                flag.to_numpy() if self.numeric else flag.astype(str).to_numpy()
            )
        return np.column_stack(values)


def fitted_treatment(pipe):
    """Report only the columns and indicators fitted on this partition."""
    treatment = {}
    for name, pipeline, cols in pipe.named_steps["preprocessor"].transformers_:
        if not len(cols) or name not in ("num", "cat"):
            continue
        fitted = pipeline.steps[0][1]
        if not isinstance(fitted, Treatment):
            continue
        for i, k in enumerate(cols):
            treatment[k] = {
                "strategy": fitted.rules[k]["imputation"],
                "fill": fitted.statistics_[i],
                "indicator": i in fitted.indicator_.features_,
            }
    return treatment
