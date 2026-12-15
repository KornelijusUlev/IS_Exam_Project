"""M4: the compared solutions and their ablation switches.

S0   majority-class predictor (lowest baseline)
S3   Dharini et al. (2026) approximation: wrapper (forward) selection of 5 flow-size
     features + decision tree
S1   Gad et al. (2021/2022) approximation: one-hot + Min-Max + Chi2 top-20 + SMOTE + XGBoost
S1+  improved: no Chi2, native categorical XGBoost, class weights w_k = (N/(K N_k))^alpha,
     every fitted step inside the training fold

Each model object is fitted on training rows only. Validation rows (if given) are used
for XGBoost early stopping and nothing else.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from common import NUMERIC

N_CLASSES = 10
OHE_MIN_FREQ = 0.0005   # categories seen in <0.05% of training rows share one column


def class_weights(y, alpha: float, n_classes: int = N_CLASSES) -> np.ndarray:
    """Per-row weights w_k = (N / (K * N_k))^alpha, N_k counted in the training rows."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = (len(y) / (n_classes * np.maximum(counts, 1))) ** alpha
    return w[y]


def _cats(X):
    return [c for c in X.columns if c not in NUMERIC]


def _nums(X):
    return [c for c in X.columns if c in NUMERIC]


def onehot_minmax(X):
    """Column transformer of S1: one-hot for categoricals, Min-Max for numeric fields."""
    return ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=OHE_MIN_FREQ, sparse_output=True), _cats(X)),
        ("mm", MinMaxScaler(clip=True), _nums(X))], sparse_threshold=1.0)


def _as_str(X):
    X = X.copy()
    for c in _cats(X):
        X[c] = X[c].astype(str)
    return X


def bin_dst_port(port, common_ports):
    """C3 ablation: keep frequent ports as their own value, bin the rest by IANA range."""
    port = pd.to_numeric(pd.Series(port), errors="coerce").fillna(-1).astype(int).to_numpy()
    out = np.where(port < 1024, "well_known_other",
                   np.where(port < 49152, "registered_other", "dynamic_other")).astype(object)
    m = np.isin(port, list(common_ports))
    out[m] = port[m].astype(str)
    return out


class XGBBase:
    """Shared XGBoost fitting with early stopping or a fixed number of rounds."""

    def __init__(self, params: dict, seed: int = 0, n_jobs: int = 2, max_rounds: int = 600,
                 patience: int = 30):
        self.params, self.seed, self.n_jobs = dict(params), seed, n_jobs
        self.max_rounds, self.patience = max_rounds, patience
        self.best_iteration_ = None
        self.evals_result_ = None

    def _xgb(self, n_rounds=None, early=False):
        p = {k: v for k, v in self.params.items() if k in
             ("learning_rate", "max_depth", "min_child_weight", "subsample",
              "colsample_bytree", "reg_lambda", "gamma")}
        return xgb.XGBClassifier(objective="multi:softprob", num_class=N_CLASSES,
                                 tree_method="hist", n_estimators=n_rounds or self.max_rounds,
                                 early_stopping_rounds=self.patience if early else None,
                                 eval_metric="mlogloss", random_state=self.seed,
                                 n_jobs=self.n_jobs, enable_categorical=True,
                                 max_cat_to_onehot=1, **p)

    def _fit_xgb(self, Xtr, ytr, w, Xva, yva, n_rounds):
        early = Xva is not None and n_rounds is None
        self.clf = self._xgb(n_rounds, early)
        eval_set = [(Xtr, ytr), (Xva, yva)] if Xva is not None else None
        self.clf.fit(Xtr, ytr, sample_weight=w, eval_set=eval_set, verbose=False)
        if early:
            self.best_iteration_ = int(self.clf.best_iteration) + 1
        else:
            self.best_iteration_ = int(n_rounds or self.max_rounds)
        if eval_set is not None:
            self.evals_result_ = self.clf.evals_result()
        return self


class S1Plus(XGBBase):
    """Improved solution. Switches: alpha (C1), add_dst_port (C3), use_chi2 (C4)."""

    def __init__(self, params, alpha=1.0, add_dst_port=False, use_chi2=False, **kw):
        super().__init__(params, **kw)
        self.alpha, self.add_dst_port, self.use_chi2 = alpha, add_dst_port, use_chi2

    def _prep(self, X, ids, fit):
        X = X.copy()
        if self.add_dst_port:
            if fit:
                vc = pd.to_numeric(ids["dst_port"], errors="coerce").value_counts()
                self.common_ports_ = set(vc.index[:30].astype(int))
                self.port_levels_ = None
            b = bin_dst_port(ids["dst_port"].to_numpy(), self.common_ports_)
            if fit:
                self.port_levels_ = sorted(set(b))
            X["dst_port_bin"] = pd.Categorical(b, categories=self.port_levels_)
        if self.use_chi2:
            Xs = _as_str(X)
            if fit:
                self.ct_ = onehot_minmax(Xs).fit(Xs)
                Z = self.ct_.transform(Xs)
                self.sel_ = SelectKBest(chi2, k=20).fit(Z, self._y)
            Z = self.sel_.transform(self.ct_.transform(Xs))
            return np.asarray(Z.todense()) if hasattr(Z, "todense") else Z
        return X

    def fit(self, X, y, ids=None, X_val=None, y_val=None, ids_val=None, n_rounds=None):
        y = np.asarray(y)
        self._y = y
        Xtr = self._prep(X, ids, fit=True)
        Xva = self._prep(X_val, ids_val, fit=False) if X_val is not None else None
        return self._fit_xgb(Xtr, y, class_weights(y, self.alpha), Xva,
                             None if y_val is None else np.asarray(y_val), n_rounds)

    def predict_proba(self, X, ids=None):
        return self.clf.predict_proba(self._prep(X, ids, fit=False))


class S1(XGBBase):
    """Gad et al. approximation: OHE + MinMax + Chi2(20) + SMOTE(k) + XGBoost, no weights.

    chi2_on_raw=False (main S1): Min-Max scaling before Chi2, the order listed in the plan.
    chi2_on_raw=True  (post-hoc diagnostic S1-raw, added after check T4 failed): Chi2 scores
    the unscaled numeric fields; Min-Max is applied after selection.
    """

    def __init__(self, params, smote_k=5, chi2_on_raw=False, **kw):
        super().__init__(params, **kw)
        self.smote_k = int(smote_k)
        self.chi2_on_raw = chi2_on_raw

    def fit_transformers(self, X, y):
        Xs = _as_str(X)
        if self.chi2_on_raw:
            self.ct_ = ColumnTransformer([
                ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                      min_frequency=OHE_MIN_FREQ, sparse_output=True), _cats(Xs)),
                ("raw", "passthrough", _nums(Xs))], sparse_threshold=1.0).fit(Xs)
            Z = self.ct_.transform(Xs)
            self.sel_ = SelectKBest(chi2, k=20).fit(Z, y)
            self.mm_ = MinMaxScaler(clip=True).fit(np.asarray(self.sel_.transform(Z).todense()))
        else:
            self.ct_ = onehot_minmax(Xs).fit(Xs)
            self.sel_ = SelectKBest(chi2, k=20).fit(self.ct_.transform(Xs), y)
            self.mm_ = None
        return self

    def transform(self, X):
        Z = self.sel_.transform(self.ct_.transform(_as_str(X)))
        Z = np.asarray(Z.todense(), dtype=np.float32)
        if self.mm_ is not None:
            Z = self.mm_.transform(Z).astype(np.float32)
        return Z

    def selected_features(self):
        return list(self.ct_.get_feature_names_out()[self.sel_.get_support()])

    def fit(self, X, y, ids=None, X_val=None, y_val=None, ids_val=None, n_rounds=None,
            prefitted=False, presampled=None):
        y = np.asarray(y)
        if not prefitted:
            self.fit_transformers(X, y)
        if presampled is not None:            # used only by the leaky C2 demonstration
            Ztr, ytr = presampled
        else:
            Ztr, ytr = SMOTE(k_neighbors=self.smote_k, random_state=self.seed).fit_resample(
                self.transform(X), y)
        Zva = self.transform(X_val) if X_val is not None else None
        return self._fit_xgb(Ztr, ytr, None, Zva, None if y_val is None else np.asarray(y_val),
                             n_rounds)

    def predict_proba(self, X, ids=None):
        return self.clf.predict_proba(self.transform(X))


class S3:
    """Dharini et al. approximation: decision tree on 5 wrapper-selected flow-size features."""

    def __init__(self, params, features, seed=0, **kw):
        self.params, self.features, self.seed = dict(params), list(features), seed
        self.best_iteration_ = None

    def fit(self, X, y, ids=None, X_val=None, y_val=None, ids_val=None, n_rounds=None):
        p = {k: v for k, v in self.params.items() if k in
             ("max_depth", "min_samples_leaf", "criterion", "class_weight")}
        self.clf = DecisionTreeClassifier(random_state=self.seed, **p)
        self.clf.fit(X[self.features].to_numpy(), np.asarray(y))
        return self

    def predict_proba(self, X, ids=None):
        P = np.zeros((len(X), N_CLASSES))
        P[:, self.clf.classes_] = self.clf.predict_proba(X[self.features].to_numpy())
        return P


class S0:
    def __init__(self, *a, seed=0, **kw):
        self.best_iteration_ = None

    def fit(self, X, y, **kw):
        self.clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y), 1)), y)
        return self

    def predict_proba(self, X, ids=None):
        P = np.zeros((len(X), N_CLASSES))
        P[:, self.clf.classes_] = self.clf.predict_proba(np.zeros((len(X), 1)))
        return P
