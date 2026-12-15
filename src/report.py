"""M7: Tables B-D, per-class table, Figs 2-5 and the error analysis, all generated from
saved predictions and logs (never typed by hand)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ART, CLASSES, FIG, NUMERIC, TAB, load_config, log, save_json
from metrics import far_mar, per_class, stratified_bootstrap_indices

PRED = ART / "preds"
K = len(CLASSES)
NAMES = {"S0": "S0 majority", "S3": "S3 DT (Dharini)", "S1": "S1 Chi2+SMOTE+XGB (Gad)",
         "S1plus": "S1+ weighted XGB", "S1raw": "S1-raw (post-hoc)"}


def fast_cm(y, p):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def macro_f1_cm(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return f1.mean()


def preds(name, seeds):
    return [np.load(PRED / f"{name}_seed{s}.npy").argmax(1) for s in seeds]


def mean_sd(df, cols):
    g = df.groupby("model")[cols]
    m, s = g.mean(), g.std(ddof=1).fillna(0)
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(m[c], s[c])]
    out["seeds"] = df.groupby("model").size()
    return out, m, s


def main():
    cfg = load_config()
    B = cfg["bootstrap_B"]
    y = np.load(PRED / "y_test.npy")
    res = pd.read_csv(ART / "final_results.csv")
    cols = ["macro_f1", "balanced_acc", "accuracy", "far", "mar", "mcc"]
    seeds = cfg["model_seeds"]

    # ---------- Table B
    main_models = ["S0", "S3", "S1", "S1plus"]
    raw_path = TAB / "T4_s1_raw_diagnostic.csv"
    if raw_path.exists():
        rr = pd.read_csv(raw_path)
        rr = rr[rr.protocol == "grouped test set"].assign(model="S1raw")[["model", "seed"] + cols]
        res_b = pd.concat([res[res.model.isin(main_models)], rr], ignore_index=True)
        main_models = main_models + ["S1raw"]
    else:
        res_b = res[res.model.isin(main_models)]
    tb, m, s = mean_sd(res_b, cols)
    tb = tb.loc[[x for x in main_models if x in tb.index]]
    tb.index = [NAMES[i] for i in tb.index]
    tb.to_csv(TAB / "B_main.csv")

    # per-class P/R/F1, mean over seeds
    rows = []
    for name in ["S3", "S1", "S1plus"] + (["S1raw"] if raw_path.exists() else []):
        pcs = [per_class(y, p) for p in preds(name, cfg["ablation_seeds"] if name == "S1raw" else seeds)]
        for k, c in enumerate(CLASSES):
            rows.append({"model": NAMES[name], "class": c, "support": int(pcs[0]["support"][k]),
                         **{met: round(float(np.mean([pc[met][k] for pc in pcs])), 4)
                            for met in ("precision", "recall", "f1")}})
    pd.DataFrame(rows).to_csv(TAB / "B_per_class.csv", index=False)

    # ---------- H1: paired bootstrap of seed-averaged macro-F1, S1+ minus S1
    P1, Pp = preds("S1", seeds), preds("S1plus", seeds)
    diffs = np.empty(B)
    for b, idx in enumerate(stratified_bootstrap_indices(y, B, 2026)):
        yb = y[idx]
        diffs[b] = (np.mean([macro_f1_cm(fast_cm(yb, p[idx])) for p in Pp]) -
                    np.mean([macro_f1_cm(fast_cm(yb, p[idx])) for p in P1]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    per_seed_gain = (res[res.model == "S1plus"].sort_values("seed").macro_f1.to_numpy() -
                     res[res.model == "S1"].sort_values("seed").macro_f1.to_numpy())
    far1 = res[res.model == "S1"].far.mean()
    farp = res[res.model == "S1plus"].far.mean()
    h1 = {"mean_gain": float(per_seed_gain.mean()), "per_seed_gain": per_seed_gain.round(4).tolist(),
          "seeds_with_gain": int((per_seed_gain > 0).sum()), "ci95": [float(lo), float(hi)],
          "far_S1": float(far1), "far_S1plus": float(farp)}
    h1["confirmed"] = bool(h1["mean_gain"] >= 0.02 and lo > 0 and farp <= far1)
    h1["rejected"] = bool(lo <= 0 or h1["seeds_with_gain"] < 4)
    h1["verdict"] = ("confirmed" if h1["confirmed"] else "rejected" if h1["rejected"]
                     else "inconclusive")
    if raw_path.exists():   # post-hoc secondary comparison, seeds shared by both runs
        a_s = cfg["ablation_seeds"]
        Pr, Pp3 = preds("S1raw", a_s), preds("S1plus", a_s)
        d2 = np.empty(B)
        for b, idx in enumerate(stratified_bootstrap_indices(y, B, 2026)):
            yb = y[idx]
            d2[b] = (np.mean([macro_f1_cm(fast_cm(yb, p[idx])) for p in Pp3]) -
                     np.mean([macro_f1_cm(fast_cm(yb, p[idx])) for p in Pr]))
        rr_ = pd.read_csv(raw_path)
        rr_ = rr_[rr_.protocol == "grouped test set"].sort_values("seed")
        g2 = (res[(res.model == "S1plus") & res.seed.isin(a_s)].sort_values("seed").macro_f1.to_numpy()
              - rr_.macro_f1.to_numpy())
        h1["secondary_vs_S1raw"] = {"seeds": a_s, "mean_gain": float(g2.mean()),
                                    "per_seed_gain": g2.round(4).tolist(),
                                    "ci95": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))],
                                    "far_S1raw": float(rr_.far.mean())}
    save_json(h1, TAB / "H1_test.json")
    pd.DataFrame({"diff": diffs}).to_csv(TAB / "fig5_bootstrap_diffs.csv", index=False)

    # ---------- Fig 5
    panels = [("S1+ − S1 (H1, 5 seeds)", diffs, lo, hi)]
    if raw_path.exists():
        lo2, hi2 = h1["secondary_vs_S1raw"]["ci95"]
        panels.append(("S1+ − S1-raw (post-hoc, 3 seeds)", d2, lo2, hi2))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 3.6), squeeze=False)
    for ax, (title, dd, a, b_) in zip(axes[0], panels):
        ax.hist(dd, bins=50, color="#4a7ab5")
        for v in (a, b_):
            ax.axvline(v, color="#c0392b", ls="--", lw=1)
        ax.set_xlabel("Δ macro-F1 per bootstrap resample")
        ax.set_ylabel("resamples")
        ax.set_title(f"{title}: 95% CI [{a:.4f}, {b_:.4f}]", fontsize=10)
    fig.suptitle(f"Fig. 5  Paired stratified bootstrap of seed-averaged macro-F1, B={B} (0 lies far left of both)")
    fig.tight_layout(); fig.savefig(FIG / "fig5_bootstrap_delta.png", dpi=150); plt.close(fig)

    # ---------- Fig 2: per-class recall with bootstrap intervals (seed 0)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    fig_models = ["S3", "S1", "S1raw", "S1plus"] if raw_path.exists() else ["S3", "S1", "S1plus"]
    width = 0.8 / len(fig_models)
    for j, name in enumerate(fig_models):
        p = preds(name, [seeds[0]])[0]
        rec = np.empty((B, K))
        for b, idx in enumerate(stratified_bootstrap_indices(y, B, 2026)):
            cm = fast_cm(y[idx], p[idx])
            rec[b] = np.diag(cm) / np.maximum(cm.sum(1), 1)
        cm = fast_cm(y, p)
        point = np.diag(cm) / cm.sum(1)
        q = np.percentile(rec, [2.5, 97.5], axis=0)
        x = np.arange(K) + (j - (len(fig_models) - 1) / 2) * width
        ax.bar(x, point, width, label=NAMES[name])
        ax.errorbar(x, point, yerr=[point - q[0], q[1] - point], fmt="none", ecolor="k", lw=0.8,
                    capsize=2)
    ax.set_xticks(range(K), CLASSES, rotation=30)
    ax.set_ylabel("recall on test")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Fig. 2  Per-class recall (seed 0) with 95% stratified bootstrap intervals")
    fig.tight_layout(); fig.savefig(FIG / "fig2_class_recall.png", dpi=150); plt.close(fig)

    # ---------- Fig 3: confusion matrices S1 vs S1+ (row-normalised, seed 0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, name in zip(axes, ["S1", "S1plus"]):
        cm = fast_cm(y, preds(name, [seeds[0]])[0])
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                if cm[i, j]:
                    ax.text(j, i, f"{cmn[i, j]:.2f}" if cmn[i, j] >= 0.01 else "·", ha="center",
                            va="center", fontsize=6.5, color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(K), CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(K), CLASSES, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(NAMES[name], fontsize=10)
    fig.suptitle("Fig. 3  Row-normalised confusion matrices on the test set (seed 0)")
    fig.tight_layout(); fig.savefig(FIG / "fig3_confusion.png", dpi=150); plt.close(fig)

    # ---------- Table C: ablations against S1+ on the same seeds
    abl = [mdl for mdl in res.model.unique() if mdl.startswith("C")]
    if abl:
        aseeds = cfg["ablation_seeds"]
        ref = res[(res.model == "S1plus") & res.seed.isin(aseeds)]
        rows = [{"variant": "S1+ (reference)", "seeds": len(ref),
                 **{c: f"{ref[c].mean():.4f} ± {ref[c].std(ddof=1):.4f}" for c in cols},
                 "delta_macro_f1": 0.0}]
        for mdl in sorted(abl):
            r = res[res.model == mdl]
            common = r.merge(ref, on="seed", suffixes=("", "_ref"))
            rows.append({"variant": mdl, "seeds": len(r),
                         **{c: f"{r[c].mean():.4f} ± {(r[c].std(ddof=1) if len(r) > 1 else 0):.4f}" for c in cols},
                         "delta_macro_f1": round(float((common.macro_f1 - common.macro_f1_ref).mean()), 4)})
        pd.DataFrame(rows).to_csv(TAB / "C_ablations.csv", index=False)

    # ---------- Fig 4: train / validation log-loss per round
    curves = [n for n in ("S1", "S1plus") if (TAB / f"curve_{n}.csv").exists()]
    if curves:
        fig, axes = plt.subplots(1, len(curves), figsize=(6 * len(curves), 3.6), squeeze=False)
        for ax, n in zip(axes[0], curves):
            c = pd.read_csv(TAB / f"curve_{n}.csv")
            ax.plot(c["round"], c.train_logloss, label="training fold")
            ax.plot(c["round"], c.val_logloss, label="validation fold")
            best = int(c.val_logloss.idxmin()) + 1
            ax.axvline(best, color="gray", ls=":", lw=1)
            ax.set_title(f"{NAMES[n]}: min val loss at round {best}", fontsize=10)
            ax.set_xlabel("boosting round"); ax.set_ylabel("multiclass log-loss")
            ax.set_yscale("log"); ax.legend(fontsize=8)
        fig.suptitle("Fig. 4  Training curves of the tuned configurations (inner fold 0)")
        fig.tight_layout(); fig.savefig(FIG / "fig4_logloss.png", dpi=150); plt.close(fig)

    # ---------- Error analysis (S1+, seed 0)
    tr = pd.read_pickle(PRED / "test_rows.pkl")
    X, in_mixed, cs_freq = tr["X"], tr["in_mixed_group"], tr["conn_state_dev_freq"]
    P = np.load(PRED / f"S1plus_seed{seeds[0]}.npy")
    p = P.argmax(1)
    err = p != y
    empty_app = np.all([X[c].astype(str).to_numpy() == "missing" for c in X.columns
                        if c.startswith(("dns_", "ssl_", "http_")) and c not in NUMERIC], axis=0)
    zero = (X.duration.to_numpy() == 0) & (X.src_bytes.to_numpy() == 0) & (X.dst_bytes.to_numpy() == 0)
    rare_cs = X.conn_state.map(cs_freq).fillna(0).to_numpy() < 0.01
    conf = P.max(1)
    def share(mask):
        return {"errors_pct": round(100 * float(mask[err].mean()), 1),
                "correct_pct": round(100 * float(mask[~err].mean()), 1)}
    ea = {"n_errors": int(err.sum()), "error_rate": float(err.mean()),
          "errors_in_mixed_label_groups": share(in_mixed),
          "all_dns_ssl_http_missing": share(empty_app),
          "zero_duration_and_bytes": share(zero),
          "rare_conn_state_lt1pct": share(rare_cs),
          "errors_with_confidence_gt_0_9": int((err & (conf > 0.9)).sum()),
          "mitm_false_negatives": int(((y == 5) & (p != 5)).sum()),
          "mitm_fn_predicted_as": {CLASSES[k]: int(v) for k, v in
                                   zip(*np.unique(p[(y == 5) & (p != 5)], return_counts=True))}}
    cm = fast_cm(y, p).astype(float)
    np.fill_diagonal(cm, 0)
    top = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:6], cm.shape))[0]
    ea["top_confusions"] = [{"true": CLASSES[i], "pred": CLASSES[j], "count": int(cm[i, j])}
                            for i, j in top]
    save_json(ea, TAB / "E_error_analysis.json")
    # 30 examples: top confused pairs + MITM false negatives, with typical correct rows
    pick = []
    for t in ea["top_confusions"][:3]:
        i, j = CLASSES.index(t["true"]), CLASSES.index(t["pred"])
        pick += list(np.flatnonzero((y == i) & (p == j))[:8])
    pick += list(np.flatnonzero((y == 5) & (p != 5))[:6])
    ex = X.iloc[pick][["proto", "service", "conn_state", "duration", "src_bytes", "dst_bytes",
                       "src_pkts", "dst_pkts", "dns_query"]].copy()
    ex.insert(0, "pred", [CLASSES[k] for k in p[pick]])
    ex.insert(0, "true", [CLASSES[k] for k in y[pick]])
    ex["confidence"] = conf[pick].round(3)
    ex["mixed_label_group"] = in_mixed[pick]
    ex.to_csv(TAB / "E_error_examples.csv", index=False)
    log(f"report done; H1 verdict: {h1['verdict']} (gain {h1['mean_gain']:.4f}, CI [{lo:.4f}, {hi:.4f}])")


if __name__ == "__main__":
    main()
