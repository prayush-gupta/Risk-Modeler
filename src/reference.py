"""Stable reference buckets, including separate underflow, overflow and nulls."""

import numpy as np
import pandas as pd


def counts(s, profile):
    s = pd.Series(s)
    valid = s.dropna()
    if "edges" in profile:
        edges = profile["edges"]
        # Keep atoms (including min/max) distinct for discrete or constant data.
        if profile["discrete"]:
            ids = np.searchsorted(edges, valid, side="left") + np.searchsorted(
                edges, valid, side="right"
            )
            size = 2 * len(edges) + 1
        else:
            ids = np.searchsorted(edges, valid, side="right")
            ids[valid.to_numpy() == edges[-1]] -= 1
            size = len(edges) + 1
    else:
        cats = profile["categories"]
        ids = pd.Categorical(valid.astype(str), categories=cats).codes.astype(int) + 1
        size = len(cats) + 1
    return [*np.bincount(ids, minlength=size).tolist(), int(s.isna().sum())]


def profile(s, bins=10):
    s = pd.Series(s)
    if s.empty or bins < 1:
        raise ValueError("Empty reference or invalid bins")
    valid = s.dropna()
    if pd.api.types.is_numeric_dtype(s):
        discrete = valid.nunique() <= bins
        edges = np.unique(
            valid if discrete else np.quantile(valid, np.linspace(0, 1, bins + 1))
        )
        p = dict(
            edges=edges.tolist(),
            discrete=discrete,
            mean=float(valid.mean()) if len(valid) else None,
        )
    else:
        p = dict(categories=valid.astype(str).value_counts().index.tolist())
    p["counts"] = counts(s, p)
    return p


def drift(p, s):
    if not len(s):
        raise ValueError("Empty monitoring sample")

    def proportions(values):
        x = np.maximum(np.array(values) / sum(values), 1e-4)
        return x / x.sum()

    a, b = proportions(p["counts"]), proportions(counts(s, p))
    return round(float(((b - a) * np.log(b / a)).sum()), 6)


def reference(pipe, x):
    prob = pipe.predict_proba(x)[:, 1]
    return dict(
        rows=len(x),
        score=profile(prob),
        hist=np.histogram(prob, np.linspace(0, 1, 11))[0].tolist(),
        features={k: profile(x[k]) for k in x},
    )
