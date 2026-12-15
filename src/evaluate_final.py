"""M6: the only module that reads the test indices.

Every configuration below is fixed before this script runs: tuned hyperparameters come
from artifacts/tune_*.json, ablation switches from the plan. Each model is refit on all
development rows with the mean early-stopping round count of its inner folds and predicts
the test rows once per seed. Every load of test_idx.npy is appended to
artifacts/test_access.log (check L2).

usage: python evaluate_final.py main|ablations|all
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from common import ART, CLASSES, environment, load_config, log, save_json
from metrics import summary
from models import S0, S1, S3, S1Plus

PRED = ART / "preds"
PRED.mkdir(exist_ok=True)


def load_test(purpose: str):
    with open(ART / "test_access.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{purpose}\n")
    return np.load(ART / "test_idx.npy")


def tuned(name):
    with open(ART / f"tune_{name}.json") as f:
        return json.load(f)


def xgb_params(best):
    return {k: v for k, v in best.items() if k not in ("alpha", "smote_k")}


def run(name, factory, X, y, ids, dev, test, seeds, fit_kw=None):
    rows = []
    for s in seeds:
        t = time.time()
        m = factory(s)
        m.fit(X.iloc[dev], y[dev], ids=ids.iloc[dev], **(fit_kw or {}))
        P = m.predict_proba(X.iloc[test], ids=ids.iloc[test]).astype(np.float32)
        np.save(PRED / f"{name}_seed{s}.npy", P)
        r = {"model": name, "seed": s, **summary(y[test], P.argmax(1)),
             "fit_seconds": round(time.time() - t, 1)}
        rows.append(r)
        log(f"{name} seed {s}: macro-F1 {r['macro_f1']:.4f} acc {r['accuracy']:.4f} "
            f"FAR {r['far']:.4f} ({r['fit_seconds']}s)")
    return rows


def main(what="all"):
    cfg = load_config()
    d = pd.read_pickle(ART / "clean.pkl")
    X, y, ids = d["X"], d["y"].to_numpy(), d["ids"]
    dev = pd.read_pickle(ART / "dev_splits.pkl")["dev_idx"]
    test = load_test(f"evaluate_final {what}")
    assert len(np.intersect1d(dev, test)) == 0
    np.save(PRED / "y_test.npy", y[test])
    # rows needed by the error analysis in report.py (so report.py never loads test_idx)
    g = np.asarray(d["g"])
    ct = pd.crosstab(pd.Series(g), pd.Series(y)).gt(0).sum(axis=1)
    mixed = set(ct[ct > 1].index)
    pd.to_pickle({"X": X.iloc[test].reset_index(drop=True),
                  "in_mixed_group": np.array([gg in mixed for gg in g[test]]),
                  "conn_state_dev_freq": X.conn_state.iloc[dev].value_counts(normalize=True)},
                 PRED / "test_rows.pkl")
    kw = dict(n_jobs=cfg["n_jobs"], max_rounds=cfg["max_rounds"], patience=cfg["patience"])
    seeds, abl_seeds = cfg["model_seeds"], cfg["ablation_seeds"]
    results = []

    t3, t1, tp = tuned("S3"), tuned("S1"), tuned("S1plus")
    b1, bp = t1["best_params"], tp["best_params"]
    r1, rp = t1["n_rounds"], tp["n_rounds"]

    if what in ("main", "all"):
        results += run("S0", lambda s: S0(seed=s), X, y, ids, dev, test, seeds[:1])
        results += run("S3", lambda s: S3(t3["best_params"], t3["features"], seed=s),
                       X, y, ids, dev, test, seeds)
        results += run("S1plus", lambda s: S1Plus(xgb_params(bp), alpha=bp["alpha"], seed=s, **kw),
                       X, y, ids, dev, test, seeds, {"n_rounds": rp})
        results += run("S1", lambda s: S1(xgb_params(b1), smote_k=b1["smote_k"], seed=s, **kw),
                       X, y, ids, dev, test, seeds, {"n_rounds": r1})

    if what in ("ablations", "all"):
        # C1: other class-weight exponents, everything else as tuned S1+
        for a in (0.0, 0.5, 1.0):
            if a == bp["alpha"]:
                continue
            results += run(f"C1_alpha{a}", lambda s, a=a: S1Plus(xgb_params(bp), alpha=a, seed=s, **kw),
                           X, y, ids, dev, test, abl_seeds, {"n_rounds": rp})
        # C3: binned dst_port added to S1+
        results += run("C3_dst_port", lambda s: S1Plus(xgb_params(bp), alpha=bp["alpha"],
                                                       add_dst_port=True, seed=s, **kw),
                       X, y, ids, dev, test, abl_seeds, {"n_rounds": rp})
        # C4: S1+ behind the Chi2-20 one-hot selection of S1
        results += run("C4_chi2", lambda s: S1Plus(xgb_params(bp), alpha=bp["alpha"],
                                                   use_chi2=True, seed=s, **kw),
                       X, y, ids, dev, test, abl_seeds, {"n_rounds": rp})
        # C2: S1 with encoder, Chi2 and SMOTE fitted on ALL rows before the split (leaky)
        rows = []
        for s in abl_seeds[:1]:
            t = time.time()
            m = S1(xgb_params(b1), smote_k=b1["smote_k"], seed=s, **kw)
            m.fit_transformers(X, y)                            # sees test rows
            Z_all = m.transform(X)
            Zr, yr = SMOTE(k_neighbors=m.smote_k, random_state=s).fit_resample(Z_all, y)
            n = len(y)                                          # originals come first
            keep = np.concatenate([dev, np.arange(n, len(yr))])  # dev originals + all synthetic
            m.fit(X.iloc[dev], y[dev], n_rounds=r1, prefitted=True, presampled=(Zr[keep], yr[keep]))
            P = m.predict_proba(X.iloc[test]).astype(np.float32)
            np.save(PRED / f"C2_leaky_S1_seed{s}.npy", P)
            r = {"model": "C2_leaky_S1", "seed": s, **summary(y[test], P.argmax(1)),
                 "fit_seconds": round(time.time() - t, 1)}
            rows.append(r)
            log(f"C2_leaky_S1 seed {s}: macro-F1 {r['macro_f1']:.4f}")
        results += rows

    out = ART / "final_results.csv"
    df = pd.DataFrame(results)
    if out.exists():
        old = pd.read_csv(out)
        old = old[~old.set_index(["model", "seed"]).index.isin(df.set_index(["model", "seed"]).index)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(out, index=False)
    save_json({"config": cfg, "env": environment(), "n_rounds": {"S1": r1, "S1plus": rp}},
              ART / f"final_run_{what}.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
