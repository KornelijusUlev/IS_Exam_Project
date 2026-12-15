"""T3 (overfit), L3 (shuffled labels), L4 (preprocessing fitted on training rows), T5."""
import numpy as np
import pandas as pd
import pytest

from common import ART
from metrics import macro_f1
from models import S1, S1Plus

P = {"learning_rate": 0.3, "max_depth": 8, "min_child_weight": 1, "subsample": 1.0,
     "colsample_bytree": 1.0}


@pytest.fixture(scope="module")
def data():
    d = pd.read_pickle(ART / "clean.pkl")
    s = pd.read_pickle(ART / "dev_splits.pkl")
    return d["X"], d["y"].to_numpy(), np.asarray(d["g"]), s


def test_T3_can_overfit_500_rows(data):
    X, y, g, s = data
    # 50 rows per class from groups with a single label, so the task is learnable
    ct = pd.crosstab(g, y).gt(0).sum(axis=1)
    pure = pd.Series(g).isin(ct[ct == 1].index).to_numpy()
    rng = np.random.default_rng(0)
    in_dev = np.zeros(len(y), bool)
    in_dev[s["dev_idx"]] = True
    idx = np.concatenate([rng.choice(np.flatnonzero(pure & (y == k) & in_dev), 50, replace=False)
                          for k in range(10)])
    m = S1Plus(P, alpha=1.0, n_jobs=2).fit(X.iloc[idx], y[idx], n_rounds=60)
    assert macro_f1(y[idx], m.predict_proba(X.iloc[idx]).argmax(1)) > 0.95


def test_L3_shuffled_labels_give_chance(data):
    X, y, g, s = data
    tr, va = s["inner_sub"][1]
    rng = np.random.default_rng(1)
    tr, va = rng.choice(tr, 10000, replace=False), rng.choice(va, 10000, replace=False)
    assert len(np.unique(y[tr])) == 10            # rows of the file are sorted by class
    ys = rng.permutation(y[tr])
    m = S1Plus(P, alpha=1.0, n_jobs=2).fit(X.iloc[tr], ys, n_rounds=30)
    assert macro_f1(y[va], m.predict_proba(X.iloc[va]).argmax(1)) <= 0.15


def test_L4_s1_preprocessing_fitted_on_training_rows_only(data):
    X, y, g, s = data
    tr, va = s["inner_sub"][1]
    tr = np.random.default_rng(3).choice(tr, 5000, replace=False)
    m = S1(P, smote_k=3, n_jobs=2).fit_transformers(X.iloc[tr], y[tr])
    mm = m.ct_.named_transformers_["mm"]
    num = X.iloc[tr][mm.feature_names_in_]
    assert np.allclose(mm.data_min_, num.min().to_numpy())
    assert np.allclose(mm.data_max_, num.max().to_numpy())
    assert m.transform(X.iloc[va[:777]]).shape == (777, 20)


def test_T5_same_seed_same_predictions(data):
    X, y, g, s = data
    tr, va = s["inner_sub"][1]
    rng = np.random.default_rng(2)
    tr, va = rng.choice(tr, 8000, replace=False), rng.choice(va, 3000, replace=False)
    a = S1Plus({**P, "subsample": 0.7}, alpha=0.5, seed=3, n_jobs=2).fit(X.iloc[tr], y[tr], n_rounds=30)
    b = S1Plus({**P, "subsample": 0.7}, alpha=0.5, seed=3, n_jobs=2).fit(X.iloc[tr], y[tr], n_rounds=30)
    assert np.allclose(a.predict_proba(X.iloc[va]), b.predict_proba(X.iloc[va]), atol=1e-4)
