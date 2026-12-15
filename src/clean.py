"""M2: label-free cleaning that may run before the split.

* drops `label` (after checking it equals type != normal) and keeps identifiers aside,
* replaces "-" by "missing" in categorical columns and fixes dtypes,
* computes the duplicate group id g = sha1(feature values) used by the grouped split.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from common import (ART, CLASSES, DATA_CSV, EXCLUDED, IDENTIFIERS, NUMERIC, TARGET,
                    log, save_json)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in feature_columns(df) if c not in NUMERIC]


def group_ids(X: pd.DataFrame) -> np.ndarray:
    """Identical feature vectors share a group (sha1 of the joined string values)."""
    joined = X.astype(str).agg("\x1f".join, axis=1)
    return np.array([hashlib.sha1(s.encode()).hexdigest()[:16] for s in joined])


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, np.ndarray]:
    # D2: the binary label is redundant with the multiclass target
    mism = int(((raw["label"] == 1) != (raw[TARGET] != "normal")).sum())
    assert mism == 0, f"label/type mismatch in {mism} rows"
    assert set(raw[TARGET].unique()) == set(CLASSES)

    feats = feature_columns(raw)
    X = raw[feats].copy()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="raise").astype("float64")
    cats = categorical_columns(raw)
    for c in cats:
        s = X[c].astype(str).replace("-", "missing")
        X[c] = pd.Categorical(s, categories=sorted(s.unique()))
    y = pd.Series(pd.Categorical(raw[TARGET], categories=CLASSES).codes, name=TARGET)
    ids = raw[IDENTIFIERS].copy()
    g = group_ids(X)
    return X, y, ids, g


def main():
    log("reading CSV")
    raw = pd.read_csv(DATA_CSV, low_memory=False)
    X, y, ids, g = clean(raw)
    pd.to_pickle({"X": X, "y": y, "ids": ids, "g": g}, ART / "clean.pkl")
    save_json({"n_rows": len(X), "n_features": X.shape[1],
               "numeric": [c for c in X.columns if c in NUMERIC],
               "categorical": [c for c in X.columns if c not in NUMERIC],
               "n_groups": int(pd.Series(g).nunique())}, ART / "clean_summary.json")
    log(f"clean data: {X.shape}, {pd.Series(g).nunique()} groups")


if __name__ == "__main__":
    main()
