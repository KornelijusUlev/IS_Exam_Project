"""T2: metric code against the hand calculations of the plan (Section 7)."""
import numpy as np
import pytest
from sklearn.feature_selection import chi2

from metrics import far_mar, irreducible_accuracy, multiclass_log_loss, summary
from models import class_weights

# toy test set: rows true Normal/DoS/MITM, columns predicted
CM = np.array([[90, 3, 2], [4, 40, 1], [3, 1, 6]])


def toy():
    y, p = [], []
    for i in range(3):
        for j in range(3):
            y += [i] * CM[i, j]
            p += [j] * CM[i, j]
    return np.array(y), np.array(p)


def test_T2_toy_metrics():
    y, p = toy()
    s = summary(y, p, n_classes=3)
    assert s["macro_f1"] == pytest.approx(0.823, abs=5e-4)
    assert s["balanced_acc"] == pytest.approx(0.812, abs=5e-4)
    assert s["mcc"] == pytest.approx(0.813, abs=5e-4)
    assert s["accuracy"] == pytest.approx(136 / 150)
    far, mar = far_mar(y, p, normal=0)
    assert far == pytest.approx(5 / 95) and mar == pytest.approx(7 / 55)


def test_logloss_example():
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.8, 0.2]])
    y = np.array([0, 1, 1])
    assert multiclass_log_loss(y, proba, n_classes=2) == pytest.approx(0.742, abs=5e-4)


def test_chi2_example():
    # 2x2 table O = [[30, 10], [20, 40]] as a binary feature vs a binary class
    x = np.array([1] * 30 + [1] * 10 + [0] * 20 + [0] * 40).reshape(-1, 1)
    y = np.array([0] * 30 + [1] * 10 + [0] * 20 + [1] * 40)
    # sklearn's chi2 uses only the x=1 column; the full 2x2 statistic is checked by hand
    O = np.array([[30, 10], [20, 40]])
    E = O.sum(1, keepdims=True) * O.sum(0, keepdims=True) / O.sum()
    assert ((O - E) ** 2 / E).sum() == pytest.approx(16.67, abs=5e-3)
    assert chi2(x, y)[0][0] > 0


def test_class_weight_example():
    y = np.repeat(np.arange(10), [300_000] + [20_000] * 4 + [1_043] + [20_000] * 4)
    w = class_weights(y, 1.0)
    assert w[y == 5][0] == pytest.approx(44.2, abs=0.05)
    assert w[y == 0][0] == pytest.approx(0.154, abs=5e-4)
    assert class_weights(y, 0.5)[y == 5][0] == pytest.approx(6.65, abs=5e-3)
    assert np.all(class_weights(y, 0.0) == 1)


def test_irreducible_accuracy():
    g = np.array(["a", "a", "a", "b"])
    y = np.array([0, 0, 1, 1])
    assert irreducible_accuracy(g, y) == pytest.approx(0.75)
