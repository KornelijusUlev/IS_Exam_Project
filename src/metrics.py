"""Evaluation metrics (Section 7 of the plan). scikit-learn does the core work;
the formulas are restated in the report and checked by test T2."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support)

from common import NORMAL


def far_mar(y_true, y_pred, normal=NORMAL):
    """False-alarm rate = normal flows flagged as any attack / normal flows.
    Missed-attack rate = attack flows predicted normal / attack flows."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_norm = y_true == normal
    far = float(np.mean(y_pred[is_norm] != normal)) if is_norm.any() else np.nan
    mar = float(np.mean(y_pred[~is_norm] == normal)) if (~is_norm).any() else np.nan
    return far, mar


def summary(y_true, y_pred, n_classes=10) -> dict:
    labels = list(range(n_classes))
    far, mar = far_mar(y_true, y_pred)
    return {"macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),
            "far": far, "mar": mar,
            "mcc": matthews_corrcoef(y_true, y_pred)}


def per_class(y_true, y_pred, n_classes=10):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(n_classes)),
                                                 zero_division=0)
    return {"precision": p, "recall": r, "f1": f, "support": s}


def macro_f1(y_true, y_pred, n_classes=10):
    return f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro",
                    zero_division=0)


def multiclass_log_loss(y_true, proba, n_classes=10):
    return log_loss(y_true, proba, labels=list(range(n_classes)))


def stratified_bootstrap_indices(y, B, seed=2026):
    """B stratified resamples of the test rows (same class counts in every resample)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pools = [np.flatnonzero(y == k) for k in np.unique(y)]
    for _ in range(B):
        yield np.concatenate([rng.choice(p, size=len(p), replace=True) for p in pools])


def paired_bootstrap(y, pred_a, pred_b, metric=macro_f1, B=2000, seed=2026):
    """Distribution of metric(b) - metric(a) over paired stratified resamples."""
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    diffs = np.empty(B)
    for i, idx in enumerate(stratified_bootstrap_indices(y, B, seed)):
        diffs[i] = metric(y[idx], pred_b[idx]) - metric(y[idx], pred_a[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs, float(lo), float(hi)


def bootstrap_class_recall(y, pred, B=2000, seed=2026, n_classes=10):
    y, pred = np.asarray(y), np.asarray(pred)
    rec = np.empty((B, n_classes))
    for i, idx in enumerate(stratified_bootstrap_indices(y, B, seed)):
        cm = confusion_matrix(y[idx], pred[idx], labels=list(range(n_classes)))
        rec[i] = np.diag(cm) / np.maximum(cm.sum(1), 1)
    return np.percentile(rec, [2.5, 97.5], axis=0)


def irreducible_accuracy(groups, y):
    """Highest accuracy any function of the features can reach: each group of identical
    feature vectors can only get one prediction, so at most its majority class is right."""
    import pandas as pd
    t = pd.crosstab(groups, y)
    return float(t.max(axis=1).sum() / len(y))
