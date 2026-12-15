"""D1-D3: right file, right target, identifiers kept out of the model input."""
import numpy as np
import pandas as pd
import pytest

from common import ART, CLASSES, DATA_CSV, EXCLUDED, EXPECTED_ROWS, EXPECTED_SHA256, sha256


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA_CSV, low_memory=False)


def test_D1_file_and_counts(raw):
    assert sha256(DATA_CSV) == EXPECTED_SHA256
    assert len(raw) == EXPECTED_ROWS
    vc = raw["type"].value_counts()
    assert vc["normal"] == 300_000 and vc["mitm"] == 1_043
    assert all(vc[c] == 20_000 for c in CLASSES if c not in ("normal", "mitm"))


def test_D2_label_equals_type_not_normal(raw):
    assert int(((raw["label"] == 1) != (raw["type"] != "normal")).sum()) == 0


def test_D3_excluded_columns_not_in_features():
    X = pd.read_pickle(ART / "clean.pkl")["X"]
    assert not set(EXCLUDED) & set(X.columns)
    assert X.shape[1] == 38
