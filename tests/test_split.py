"""L1, L2 and fold composition."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import ART, ROOT
from split import check_no_overlap


def _load():
    d = pd.read_pickle(ART / "clean.pkl")
    s = pd.read_pickle(ART / "dev_splits.pkl")
    return d["y"].to_numpy(), np.asarray(d["g"]), s, np.load(ART / "test_idx.npy")


def test_L1_no_group_in_dev_and_test():
    y, g, s, test = _load()
    assert len(np.intersect1d(s["dev_idx"], test)) == 0
    assert len(s["dev_idx"]) + len(test) == len(y)
    assert check_no_overlap(s["dev_idx"], test, g)
    for tr, va in s["inner"] + s["inner_sub"]:
        assert check_no_overlap(tr, va, g)
        assert np.isin(tr, s["dev_idx"]).all() and np.isin(va, s["dev_idx"]).all()


def test_every_class_in_test_and_inner_folds():
    y, g, s, test = _load()
    assert set(np.unique(y[test])) == set(range(10))
    for _, va in s["inner"]:
        assert set(np.unique(y[va])) == set(range(10))


def test_L2_only_evaluate_final_reads_test_indices():
    readers = []
    for f in (ROOT / "src").glob("*.py"):
        if re.search(r"np\.load\([^)]*test_idx", f.read_text()):
            readers.append(f.name)
    assert set(readers) <= {"evaluate_final.py"}, readers
    log = ART / "test_access.log"
    if log.exists():   # every access goes through evaluate_final.load_test; none from tuning
        purposes = [line.split("\t")[1] for line in log.read_text().splitlines()]
        assert all(p.startswith(("evaluate_final", "s1_raw_diagnostic")) for p in purposes)
        assert not any("tune" in p for p in purposes)
