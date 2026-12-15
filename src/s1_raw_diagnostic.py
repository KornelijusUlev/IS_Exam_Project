"""Post-hoc diagnostic added after check T4 failed (S1 accuracy 0.56 vs 0.978-0.983 in the
paper). Hypothesis: Min-Max scaling before Chi2 removes every flow-size field. The variant
S1-raw scores Chi2 on unscaled values and keeps S1's tuned hyperparameters (no new tuning).

It is evaluated (a) under the paper's own protocol (random 70/30) and (b) on the protected
test set with 3 seeds, labelled as post-hoc. It does not replace S1 in the pre-registered
H1 test.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ART, TAB, load_config, log, save_json
from evaluate_final import PRED, load_test
from metrics import summary
from models import S1


def main():
    cfg = load_config()
    d = pd.read_pickle(ART / "clean.pkl")
    X, y = d["X"], d["y"].to_numpy()
    t1 = json.load(open(ART / "tune_S1.json"))
    b1 = {k: v for k, v in t1["best_params"].items() if k != "smote_k"}
    kw = dict(n_jobs=cfg["n_jobs"], max_rounds=cfg["max_rounds"], patience=cfg["patience"])
    rows, feats = [], {}
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.3, stratify=y, random_state=2026)
    for raw in (False, True):
        m = S1(b1, smote_k=t1["best_params"]["smote_k"], chi2_on_raw=raw, seed=0, **kw)
        m.fit(X.iloc[tr], y[tr], n_rounds=t1["n_rounds"])
        r = {"protocol": "random 70/30 (paper)", "model": "S1-raw" if raw else "S1", "seed": 0,
             **summary(y[te], m.predict_proba(X.iloc[te]).argmax(1))}
        feats[r["model"]] = m.selected_features()
        rows.append(r)
        log(f"{r['model']} random 70/30: acc {r['accuracy']:.4f} macro-F1 {r['macro_f1']:.4f}")
    dev = pd.read_pickle(ART / "dev_splits.pkl")["dev_idx"]
    test = load_test("s1_raw_diagnostic (post-hoc S1-raw)")
    for s in cfg["ablation_seeds"]:
        m = S1(b1, smote_k=t1["best_params"]["smote_k"], chi2_on_raw=True, seed=s, **kw)
        m.fit(X.iloc[dev], y[dev], n_rounds=t1["n_rounds"])
        P = m.predict_proba(X.iloc[test]).astype(np.float32)
        np.save(PRED / f"S1raw_seed{s}.npy", P)
        r = {"protocol": "grouped test set", "model": "S1-raw", "seed": s,
             **summary(y[test], P.argmax(1))}
        rows.append(r)
        log(f"S1-raw seed {s} test: macro-F1 {r['macro_f1']:.4f} acc {r['accuracy']:.4f}")
    pd.DataFrame(rows).to_csv(TAB / "T4_s1_raw_diagnostic.csv", index=False)
    save_json(feats, TAB / "T4_selected_features.json")


if __name__ == "__main__":
    main()
