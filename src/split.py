"""M3: grouped, stratified development/test split and inner folds.

Plan change (documented in the report): the plan used
StratifiedGroupKFold(5, shuffle=True, random_state=2026), fold 0. With this file that fold
held only 2 of 20,000 scanning rows: 77% of scanning rows are ONE identical feature vector
(a single group of 15,344 rows) and the shuffled heuristic placed the remaining groups badly.
We use a deterministic greedy group assignment instead (largest groups first, each group
to the fold where it least increases the squared deviation of per-class shares from 1/K;
ties broken by seed 2026) and take as test the fold whose class shares are closest to
20%. Only labels and group ids are used, never model results.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from common import ART, CLASSES, load_config, log, save_json

K = len(CLASSES)


def greedy_group_folds(y, g, n_folds, seed=2026):
    """Return a fold number per row and the per-fold class shares (n_folds x classes)."""
    y = np.asarray(y)
    codes, uniq = pd.factorize(pd.Series(np.asarray(g)))
    G = np.zeros((len(uniq), K))
    np.add.at(G, (codes, y), 1)
    tot = G.sum(0)
    inv = 1 / np.maximum(tot, 1)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(uniq)), -G.sum(1)))   # big groups first
    F = np.zeros((n_folds, K))
    assign = np.empty(len(uniq), dtype=int)
    t = 1 / n_folds
    for i in order:
        r = G[i] * inv
        nz = r > 0
        cur = F[:, nz] * inv[nz]
        cost = ((cur + r[nz] - t) ** 2 - (cur - t) ** 2).sum(1)
        k = int(np.argmin(cost))
        assign[i] = k
        F[k] += G[i]
    return assign[codes], F * inv


def make_splits(y, g, cfg):
    y, g = np.asarray(y), np.asarray(g)
    seed = cfg["split_seed"]
    fold, share = greedy_group_folds(y, g, 5, seed)
    dev_ = np.abs(share - 0.2).max(1)
    k_test = int(np.argmin(dev_))
    test_idx = np.flatnonzero(fold == k_test)
    dev_idx = np.flatnonzero(fold != k_test)
    ifold, ishare = greedy_group_folds(y[dev_idx], g[dev_idx], 4, seed)
    inner = [(dev_idx[ifold != k], dev_idx[ifold == k]) for k in range(4)]
    # tuning subsample: a random share of the ROWS of every group (stratified by
    # construction). Folds are still assigned by group, so no group crosses train/val.
    frac = cfg["tune_subsample"]
    if frac < 1:
        rng = np.random.default_rng(seed)
        sub = dev_idx[rng.random(len(dev_idx)) < frac]
    else:
        sub = dev_idx
    inner_sub = [(tr[np.isin(tr, sub)], va[np.isin(va, sub)]) for tr, va in inner]
    outer = [{"fold": i, "max_dev": float(dev_[i]), "share": share[i].round(4).tolist()}
             for i in range(5)]
    return dev_idx, test_idx, inner, inner_sub, {"outer": outer, "test_fold": k_test,
                                                  "inner_share": ishare.round(4).tolist()}


def check_no_overlap(a_idx, b_idx, g):
    """L1: no group appears on both sides."""
    g = np.asarray(g)
    return set(g[a_idx]).isdisjoint(set(g[b_idx]))


def main():
    cfg = load_config()
    d = pd.read_pickle(ART / "clean.pkl")
    y, g = d["y"].to_numpy(), np.asarray(d["g"])
    dev_idx, test_idx, inner, inner_sub, info = make_splits(y, g, cfg)
    assert check_no_overlap(dev_idx, test_idx, g), "L1 failed: group in dev and test"
    assert set(np.unique(y[test_idx])) == set(range(K)), "class missing in test"
    for tr, va in inner:
        assert set(np.unique(y[va])) == set(range(K)), "class missing in an inner fold"
        assert check_no_overlap(tr, va, g)
    np.save(ART / "test_idx.npy", test_idx)          # read only by evaluate_final.py
    pd.to_pickle({"dev_idx": dev_idx, "inner": inner, "inner_sub": inner_sub},
                 ART / "dev_splits.pkl")
    h = hashlib.sha256(np.ascontiguousarray(test_idx).tobytes()).hexdigest()
    sub_rows = np.concatenate([va for _, va in inner_sub])
    counts = pd.DataFrame({"class": CLASSES,
                           "total": np.bincount(y, minlength=K),
                           "dev": np.bincount(y[dev_idx], minlength=K),
                           "test": np.bincount(y[test_idx], minlength=K),
                           "tune_subsample": np.bincount(y[sub_rows], minlength=K)})
    for k, (_, va) in enumerate(inner):
        counts[f"inner_val{k}"] = np.bincount(y[va], minlength=K)
    counts.to_csv(ART / "split_counts.csv", index=False)
    save_json({"test_idx_sha256": h, "n_dev": len(dev_idx), "n_test": len(test_idx),
               **info}, ART / "split_summary.json")
    log(f"dev {len(dev_idx)}, test {len(test_idx)} ({len(test_idx)/len(y):.3f}); hash {h[:12]}")
    log("\n" + counts.to_string(index=False))


if __name__ == "__main__":
    main()
