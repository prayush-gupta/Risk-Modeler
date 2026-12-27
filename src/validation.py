"""Positional partitions. Keep timestamps intact and fail closed on unusable folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     StratifiedKFold, TimeSeriesSplit, train_test_split)


def partitions(frame, y, cfg, seed):
    mode = cfg.get("split_mode", "Random")
    group = cfg.get("group_col")
    date = cfg.get("date_col")
    k = int(cfg.get("cv_folds", 5))
    minimum = int(cfg.get("min_class_count", 1))
    if mode not in ("Random", "Chronological", "Group") or (mode == "Group" and not group):
        raise ValueError("Choose Random, Chronological or Group with group_col.")
    if not 2 <= k <= 20 or minimum < 1:
        raise ValueError("Use 2–20 folds and a positive minimum class count.")
    if group and (group not in frame or frame[group].isna().any()):
        raise ValueError("Provide a complete group column.")
    groups = pd.factorize(frame[group])[0] if group else None
    dates = None
    indices = np.arange(len(y))
    if mode == "Chronological":
        if not date or date not in frame:
            raise ValueError("Chronological validation requires date_col.")
        dates = pd.to_datetime(frame[date].astype(str), format="mixed", utc=True, errors="coerce")
        if dates.isna().any():
            raise ValueError("Invalid or missing dates. Supply complete ISO dates.")
        indices = dates.sort_values(kind="stable").index.to_numpy()

    def check(a, b, label):
        if groups is not None and np.intersect1d(groups[a], groups[b]).size:
            raise ValueError(f"{label}: groups cross time boundaries. Use non-overlapping cohorts.")
        for ix in (a, b):
            if np.bincount(y.iloc[ix], minlength=2).min() < minimum:
                raise ValueError(f"{label}: insufficient observations of both classes. "
                                 "Review event counts, time coverage and fold count.")

    def split(ix, fraction, label):
        if not 0 < fraction < 1:
            raise ValueError("Split fractions must be between zero and one.")
        if dates is not None:
            boundaries = np.flatnonzero(~dates.iloc[ix].duplicated().to_numpy())[1:]
            if not len(boundaries):
                raise ValueError("Need distinct dates for " + label)
            cut = boundaries[np.argmin(abs(boundaries - fraction * len(ix)))]
            a, b = ix[:cut], ix[cut:]
        elif group:
            left, right = next(GroupShuffleSplit(1, train_size=fraction, random_state=seed)
                               .split(ix, groups=groups[ix]))
            a, b = ix[left], ix[right]
        else:
            a, b = train_test_split(ix, train_size=fraction, stratify=y.iloc[ix], random_state=seed)
        check(a, b, label)
        return a, b

    train, test = split(indices, float(cfg.get("train_fraction", .7)), "Holdout")
    cal = np.array([], dtype=int)
    if cfg.get("calibration"):
        train, cal = split(train, 1 - float(cfg.get("calibration_fraction", .2)), "Calibration")
    if dates is not None:
        codes, unique = pd.factorize(dates.iloc[train])
        if len(unique) <= k:
            raise ValueError("Need more distinct training dates than folds.")
        folds = [(np.flatnonzero(np.isin(codes, a)), np.flatnonzero(np.isin(codes, b)))
                 for a, b in TimeSeriesSplit(k).split(unique)]
    elif group:
        folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed)
                     .split(train, y.iloc[train], groups[train]))
    else:
        if y.iloc[train].value_counts().min() < k * minimum:
            raise ValueError("Insufficient observations per class. Reduce folds or collect more events.")
        folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(train, y.iloc[train]))
    for i, (a, b) in enumerate(folds):
        check(train[a], train[b], f"Fold {i+1}")
    return train, test, cal, folds
