"""T1: preprocessing units."""
import numpy as np
import pandas as pd

from clean import clean
from common import DATA_CSV
from models import bin_dst_port
from split import greedy_group_folds


def test_T1_clean_and_group_ids():
    raw = pd.read_csv(DATA_CSV, low_memory=False).groupby("type").head(50)
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)       # an exact duplicate
    X, y, ids, g = clean(raw)
    assert "-" not in set(X["service"].astype(str))
    assert "missing" in set(X["service"].astype(str))
    assert g[0] == g[-1]                                             # duplicate -> same group
    assert X.shape[1] == 38 and len(y) == len(raw)


def test_greedy_folds_keep_groups_together():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 300, 3000).astype(str)
    y = rng.integers(0, 10, 3000)
    fold, share = greedy_group_folds(y, g, 5)
    for gg in np.unique(g):
        assert len(np.unique(fold[g == gg])) == 1
    assert np.allclose(share.sum(0)[np.bincount(y, minlength=10) > 0], 1)


def test_bin_dst_port():
    out = bin_dst_port(np.array([80, 81, 5000, 60000, -1]), {80})
    assert list(out) == ["80", "well_known_other", "registered_other", "dynamic_other",
                         "well_known_other"]
