"""Workspace-scoped SQLite repository. Only the local service may write RISK_HOME."""

import hashlib
import io
import json
import math
import os
import platform
import sqlite3
import uuid
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

workspace_id = ContextVar("workspace_id", default="local")


def software():
    return {
        "python": platform.python_version(),
        **{
            k: version(k)
            for k in (
                "scikit-learn",
                "numpy",
                "pandas",
                "lightgbm",
                "xgboost",
                "joblib",
                "statsmodels",
                "scipy",
            )
        },
    }


def uid():
    return uuid.uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def encode(x):
    return json.dumps(clean(x), allow_nan=False, default=str)


def home():
    root = Path(os.environ.get("RISK_HOME", Path.home() / ".risk-studio"))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


# Append migrations in order. user_version advances in the same transaction.
MIGRATIONS = [
    [
        """CREATE TABLE records (
seq INTEGER PRIMARY KEY, workspace TEXT NOT NULL, kind TEXT NOT NULL,
id TEXT NOT NULL, data TEXT NOT NULL, artifact TEXT, digest TEXT,
UNIQUE(workspace,kind,id))""",
        "CREATE INDEX history ON records(workspace,kind,seq)",
        "CREATE INDEX related ON records(workspace,kind,json_extract(data,'$.model_id'),seq)",
    ]
]


@contextmanager
def db(write=False):
    with closing(sqlite3.connect(home() / "studio.sqlite", timeout=30)) as conn, conn:
        conn.row_factory = sqlite3.Row
        if conn.execute("pragma user_version").fetchone()[0] != len(MIGRATIONS):
            conn.execute("BEGIN IMMEDIATE")
            version = conn.execute("pragma user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise RuntimeError("Unsupported database version")
            for migration in MIGRATIONS[version:]:
                for statement in migration:
                    conn.execute(statement)
            conn.execute(f"pragma user_version={len(MIGRATIONS)}")
            conn.commit()
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn


def put(c, kind, data, obj=None, key=None):
    key = key or uid()
    item = {**data, "id": key, "created_at": now()}
    artifact = digest = None
    if obj is not None:
        artifact = uid()
        buf = io.BytesIO()
        joblib.dump(obj, buf, compress=3)
        digest = hashlib.sha256(buf.getbuffer()).hexdigest()
        with (home() / artifact).open("xb") as f:
            f.write(buf.getbuffer())
            f.flush()
            os.fsync(f.fileno())
    c.execute(
        "INSERT INTO records(workspace,kind,id,data,artifact,digest) VALUES(?,?,?,?,?,?)",
        (workspace_id.get(), kind, key, encode(item), artifact, digest),
    )
    if kind != "audit":
        put(c, "audit", dict(action="created", kind=kind, resource_id=key))
    return clean(item)


def update(c, kind, item):
    if kind not in ("models", "jobs"):
        raise ValueError("Immutable resource")
    c.execute(
        "UPDATE records SET data=? WHERE workspace=? AND kind=? AND id=?",
        (encode(item), workspace_id.get(), kind, item["id"]),
    )


def get(c, kind, key, load=False):
    row = c.execute(
        "SELECT * FROM records WHERE workspace=? AND kind=? AND id=?",
        (workspace_id.get(), kind, key),
    ).fetchone()
    if not row:
        raise FileNotFoundError(kind)
    item = json.loads(row["data"])
    if not load:
        return item
    if kind in ("models", "runs") and item.get("software") != software():
        raise RuntimeError("Restore the original model environment before loading")
    path = home() / row["artifact"]
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Artifact unavailable")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["digest"]:
        raise RuntimeError("Integrity failure")
    return item, joblib.load(io.BytesIO(raw))


def history(c, kind, limit=100, offset=0, model_id=None):
    query = "SELECT data FROM records WHERE workspace=? AND kind=?"
    params = [workspace_id.get(), kind]
    if model_id:
        query += " AND json_extract(data,'$.model_id')=?"
        params.append(model_id)
    return [
        json.loads(r[0])
        for r in c.execute(
            query + " ORDER BY seq DESC LIMIT ? OFFSET ?", [*params, limit, offset]
        )
    ]
