"""M1: dataset audit -> Table A (a1..a5) and Fig. 1.

Runs on the whole file before modelling. It uses labels for description only; nothing
it computes is used to choose a model or hyperparameter.
"""
from __future__ import annotations

import ipaddress

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from clean import clean
from common import (CLASSES, DATA_CSV, EXPECTED_ROWS, EXPECTED_SHA256, FIG, NUMERIC, TAB,
                    log, save_json, sha256)
from metrics import irreducible_accuracy


def single_field_predictability(values, y, tr, va):
    """SFP_j: predict the most common training class of each value; unseen -> overall
    majority. Returns accuracy (the plan's SFP) and macro-F1 of that rule."""
    v = pd.Series(np.asarray(values)).astype(str)
    t = pd.DataFrame({"v": v.iloc[tr].to_numpy(), "y": y[tr]})
    maj = t.groupby("v")["y"].agg(lambda s: s.value_counts().index[0])
    default = pd.Series(y[tr]).value_counts().index[0]
    pred = v.iloc[va].map(maj).fillna(default).astype(int).to_numpy()
    return float(np.mean(pred == y[va])), float(f1_score(y[va], pred, average="macro",
                                                          labels=list(range(10)),
                                                          zero_division=0))


def overlap(g, tr, te):
    """O = share of test rows whose exact feature vector also occurs in training."""
    return float(np.isin(np.asarray(g)[te], np.unique(np.asarray(g)[tr])).mean())


def main():
    out = {}
    h = sha256(DATA_CSV)
    raw = pd.read_csv(DATA_CSV, low_memory=False)
    out["sha256"], out["rows"], out["columns"] = h, len(raw), raw.shape[1]
    out["sha256_matches_expected"] = h == EXPECTED_SHA256
    assert len(raw) == EXPECTED_ROWS
    X, y, ids, g = clean(raw)
    y = y.to_numpy()

    # a1: class counts, share, imbalance ratio, duplicates per class
    n = len(y)
    a1 = pd.DataFrame({"class": CLASSES, "rows": np.bincount(y, minlength=10)})
    a1["share_pct"] = (100 * a1.rows / n).round(2)
    gs = pd.Series(g)
    a1["distinct_vectors"] = [gs[y == k].nunique() for k in range(10)]
    a1["dup_rate_pct"] = (100 * (1 - a1.distinct_vectors / a1.rows)).round(1)
    a1["largest_group_share_pct"] = [round(100 * gs[y == k].value_counts().iloc[0] / (y == k).sum(), 1)
                                     for k in range(10)]
    a1.to_csv(TAB / "A1_classes.csv", index=False)
    out["imbalance_ratio"] = float(a1.rows.max() / a1.rows.min())

    # duplicates, label conflicts, irreducible error
    U = gs.nunique()
    out["distinct_vectors"] = int(U)
    out["dup_rate"] = 1 - U / n
    multi = pd.crosstab(gs, y).gt(0).sum(axis=1)
    conflict_groups = multi[multi > 1].index
    out["conflict_groups"] = int(len(conflict_groups))
    out["rows_in_conflict_groups"] = int(gs.isin(conflict_groups).sum())
    out["irreducible_accuracy"] = irreducible_accuracy(g, y)
    big = gs.value_counts().head(8)
    rows = []
    for key, cnt in big.items():
        m = (gs == key).to_numpy()
        r = X.loc[m].iloc[0]
        rows.append({"rows": int(cnt), "classes": "; ".join(f"{c} {int(v)}" for c, v in pd.Series([CLASSES[k] for k in y[m]]).value_counts().items()),
                     "proto": r.proto, "service": r.service, "conn_state": r.conn_state,
                     "duration": r.duration, "src_bytes": r.src_bytes, "dst_bytes": r.dst_bytes,
                     "src_pkts": r.src_pkts, "dst_pkts": r.dst_pkts})
    pd.DataFrame(rows).to_csv(TAB / "A2_largest_groups.csv", index=False)

    # random 70/30 vs grouped split: overlap O and single-field predictability
    idx = np.arange(n)
    tr, va = train_test_split(idx, test_size=0.3, stratify=y, random_state=2026)
    out["overlap_random_70_30"] = overlap(g, tr, va)
    fields = {"src_ip": ids.src_ip, "dst_ip": ids.dst_ip, "src_port": ids.src_port,
              "dst_port": ids.dst_port,
              "ts_hour": (pd.to_numeric(ids.ts) // 3600).astype(int),
              "proto": X.proto, "service": X.service, "conn_state": X.conn_state,
              "dns_query": X.dns_query, "src_bytes": X.src_bytes, "dst_bytes": X.dst_bytes}
    a3 = []
    for name, vals in fields.items():
        acc, mf1 = single_field_predictability(vals, y, tr, va)
        a3.append({"field": name, "identifier": name in ("src_ip", "dst_ip", "src_port",
                                                          "dst_port", "ts_hour"),
                   "distinct_values": int(pd.Series(vals).nunique()),
                   "SFP_accuracy": round(acc, 4), "SFP_macro_f1": round(mf1, 4)})
    a3 = pd.DataFrame(a3)
    a3.loc[len(a3)] = {"field": "(majority baseline)", "identifier": False, "distinct_values": 1,
                       "SFP_accuracy": round(float(np.mean(y[va] == 0)), 4),
                       "SFP_macro_f1": round(float(f1_score(y[va], np.zeros_like(y[va]),
                                                            average="macro", labels=list(range(10)),
                                                            zero_division=0)), 4)}
    a3.to_csv(TAB / "A3_single_field.csv", index=False)

    # a4: attacker IPs (src_ip x type): top sources of each attack class
    rows = []
    src = ids.src_ip.astype(str)
    for k, c in enumerate(CLASSES):
        m = y == k
        vc = src[m].value_counts()
        top = vc.index[:3].tolist()
        rows.append({"class": c, "distinct_src_ip": int(vc.size),
                     "top3_src_ip": ", ".join(top),
                     "top3_share_pct": round(100 * vc.iloc[:3].sum() / m.sum(), 1),
                     "top3_also_in_normal_pct": round(100 * src[(y == 0)].isin(top).mean(), 2)
                     if k else np.nan})
    pd.DataFrame(rows).to_csv(TAB / "A4_src_ip.csv", index=False)

    # a5: share of "missing" per field group and class
    groups = {"dns": [c for c in X.columns if c.startswith("dns_") and c not in NUMERIC],
              "ssl": [c for c in X.columns if c.startswith("ssl_")],
              "http": [c for c in X.columns if c.startswith("http_") and c not in NUMERIC],
              "service": ["service"]}
    a5 = {"class": CLASSES}
    for gname, cols in groups.items():
        allmiss = np.all([X[c].astype(str).to_numpy() == "missing" for c in cols], axis=0)
        a5[f"{gname}_all_missing_pct"] = [round(100 * allmiss[y == k].mean(), 1) for k in range(10)]
    zero = (X.duration.to_numpy() == 0) & (X.src_bytes.to_numpy() == 0) & (X.dst_bytes.to_numpy() == 0)
    a5["zero_duration_and_bytes_pct"] = [round(100 * zero[y == k].mean(), 1) for k in range(10)]
    pd.DataFrame(a5).to_csv(TAB / "A5_missing.csv", index=False)

    # Fig. 1: flows per hour by class + time blocks per class
    ts = pd.to_datetime(pd.to_numeric(ids.ts), unit="s")
    hour = ts.dt.floor("h")
    tab = pd.crosstab(hour, pd.Series([CLASSES[k] for k in y], name="class")).reindex(columns=CLASSES)
    tab.to_csv(TAB / "fig1_hourly_counts.csv")
    day = ts.dt.date
    out["days_per_class"] = {c: int(pd.Series(day[y == k]).nunique()) for k, c in enumerate(CLASSES)}
    out["hours_per_class"] = {c: int((tab[c] > 0).sum()) for c in CLASSES}
    out["time_range"] = [str(ts.min()), str(ts.max())]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    first_attack = tab[[c for c in CLASSES if c != "normal"]].sum(axis=1).gt(0).idxmax()
    start = first_attack.normalize() - pd.Timedelta(days=1)
    full = pd.date_range(start, tab.index.max(), freq="h")
    t2 = tab.reindex(full, fill_value=0)
    attack = [c for c in CLASSES if c != "normal"]
    M = (t2[attack].T > 0).astype(float) * np.log10(t2[attack].T + 1)
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap="viridis", interpolation="none")
    ax.set_yticks(range(len(attack)), attack)
    step = 12
    ax.set_xticks(range(0, len(full), step), [d.strftime("%m-%d %H") for d in full[::step]],
                  rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("hour (UTC, from ts)")
    ax.set_title(f"Fig. 1  Attack flows per hour from {start:%Y-%m-%d} (no attack flows earlier); dark = none")
    fig.colorbar(im, ax=ax, label="log10(count+1)")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_attacks_per_hour.png", dpi=150)
    save_json(out, TAB / "A0_audit_summary.json")
    log(f"audit done: dup rate {out['dup_rate']:.3f}, conflict rows {out['rows_in_conflict_groups']}, "
        f"irreducible acc {out['irreducible_accuracy']:.4f}, O random {out['overlap_random_70_30']:.3f}")


if __name__ == "__main__":
    main()
