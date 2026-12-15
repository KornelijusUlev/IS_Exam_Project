"""Focused test of the dataset challenge (H2, Table D) and check T4.

H2: S1+ (tuned configuration, seed 0) is trained and tested under four protocols:
    split  {random stratified 70/30, grouped by identical feature vector (~1/3 test)}
  x inputs {with identifiers (ts, src_ip, dst_ip, src_port, dst_port), without}.
T4: the S1 re-implementation under the papers' own protocol (random 70/30, no identifiers),
    whose accuracy is compared with Gad et al. (0.978-0.983).

These protocols use their own splits of the whole file and never read the protected test
indices; their results are not used to choose any model setting.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ART, TAB, load_config, log, save_json
from metrics import per_class, summary
from models import S1, S1Plus
from split import greedy_group_folds


def with_identifiers(X, ids):
    X = X.copy()
    for c in ("src_ip", "dst_ip"):
        X[c] = pd.Categorical(ids[c].astype(str))
    for c in ("src_port", "dst_port", "ts"):
        X[c] = pd.to_numeric(ids[c], errors="coerce").astype(float)
    return X


def main():
    cfg = load_config()
    d = pd.read_pickle(ART / "clean.pkl")
    X, y, ids, g = d["X"], d["y"].to_numpy(), d["ids"], np.asarray(d["g"])
    tp = json.load(open(ART / "tune_S1plus.json"))
    t1 = json.load(open(ART / "tune_S1.json"))
    bp = {k: v for k, v in tp["best_params"].items() if k != "alpha"}
    b1 = {k: v for k, v in t1["best_params"].items() if k != "smote_k"}
    kw = dict(n_jobs=cfg["n_jobs"], max_rounds=cfg["max_rounds"], patience=cfg["patience"])

    idx = np.arange(len(y))
    r_tr, r_te = train_test_split(idx, test_size=0.3, stratify=y, random_state=2026)
    fold, share = greedy_group_folds(y, g, 3, 2026)
    k = int(np.argmin(np.abs(share - 1 / 3).max(1)))
    g_tr, g_te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    Xid = with_identifiers(X, ids)
    rows, perclass = [], []
    for split_name, (tr, te) in {"random 70/30": (r_tr, r_te),
                                 "grouped": (g_tr, g_te)}.items():
        overlap = float(np.isin(g[te], np.unique(g[tr])).mean())
        for inp, XX in {"with identifiers": Xid, "without identifiers": X}.items():
            m = S1Plus(bp, alpha=tp["best_params"]["alpha"], seed=0, **kw)
            m.fit(XX.iloc[tr], y[tr], n_rounds=tp["n_rounds"])
            pred = m.predict_proba(XX.iloc[te]).argmax(1)
            r = {"split": split_name, "inputs": inp, "model": "S1plus", "n_test": len(te),
                 "test_rows_with_copy_in_train": round(overlap, 4), **summary(y[te], pred)}
            rows.append(r)
            pc = per_class(y[te], pred)
            perclass.append({"split": split_name, "inputs": inp,
                             **{f"recall_{c}": round(v, 4) for c, v in
                                zip(range(10), pc["recall"])}})
            log(f"H2 {split_name} / {inp}: macro-F1 {r['macro_f1']:.4f} acc {r['accuracy']:.4f}")
    # T4: S1 under its own (paper) protocol
    m = S1(b1, smote_k=t1["best_params"]["smote_k"], seed=0, **kw)
    m.fit(X.iloc[r_tr], y[r_tr], n_rounds=t1["n_rounds"])
    pred = m.predict_proba(X.iloc[r_te]).argmax(1)
    r = {"split": "random 70/30", "inputs": "without identifiers", "model": "S1 (T4)",
         "n_test": len(r_te), "test_rows_with_copy_in_train": round(float(np.isin(g[r_te], np.unique(g[r_tr])).mean()), 4),
         **summary(y[r_te], pred)}
    rows.append(r)
    log(f"T4 S1 random 70/30: acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f}")
    pd.DataFrame(rows).to_csv(TAB / "D_h2.csv", index=False)
    pd.DataFrame(perclass).to_csv(TAB / "D_h2_recall.csv", index=False)
    save_json({"grouped_test_share": share[k].round(4).tolist()}, ART / "h2_split.json")


if __name__ == "__main__":
    main()
