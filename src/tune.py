"""M5: hyperparameter search with the same budget for every method.

Score of a trial = macro-F1 of the pooled out-of-fold predictions over the 4 inner
validation folds (plan change: the plan averaged per-fold macro-F1; pooling is used because
the grouped folds have unequal class counts, e.g. one fold holds the 15,344-row scanning
group). The test indices are never loaded here.

usage: python tune.py S3|S1|S1plus
"""
from __future__ import annotations

import sys
import time

import numpy as np
import optuna
import pandas as pd

from common import ART, NUMERIC, TAB, environment, load_config, log, save_json
from metrics import macro_f1, multiclass_log_loss
from models import S1, S3, S1Plus

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_dev():
    d = pd.read_pickle(ART / "clean.pkl")
    s = pd.read_pickle(ART / "dev_splits.pkl")       # development rows only
    return d["X"], d["y"].to_numpy(), d["ids"], s


def oof_score(make_model, X, y, ids, folds):
    """Fit on each inner training fold, predict its validation fold, score pooled OOF."""
    preds, truth, iters = [], [], []
    for tr, va in folds:
        m = make_model()
        m.fit(X.iloc[tr], y[tr], ids=ids.iloc[tr], X_val=X.iloc[va], y_val=y[va],
              ids_val=ids.iloc[va])
        preds.append(m.predict_proba(X.iloc[va], ids=ids.iloc[va]).argmax(1))
        truth.append(y[va])
        iters.append(m.best_iteration_)
    return macro_f1(np.concatenate(truth), np.concatenate(preds)), iters


def forward_select(X, y, ids, folds, k=5):
    """Wrapper selection of S3: greedily add the flow-size feature that most raises
    pooled OOF macro-F1 of a decision tree (fixed max_depth=20)."""
    chosen, history = [], []
    cand = list(NUMERIC)
    for step in range(k):
        scores = {}
        for f in cand:
            feats = chosen + [f]
            s, _ = oof_score(lambda: S3({"max_depth": 20}, feats), X, y, ids, folds)
            scores[f] = s
        best = max(scores, key=scores.get)
        chosen.append(best)
        cand.remove(best)
        history.append({"step": step + 1, "added": best, "oof_macro_f1": scores[best]})
        log(f"S3 forward selection step {step+1}: +{best} -> {scores[best]:.4f}")
    return chosen, history


def main(which: str):
    cfg = load_config()
    X, y, ids, s = load_dev()
    folds = s["inner_sub"]
    common = dict(n_jobs=cfg["n_jobs"], max_rounds=cfg["max_rounds"], patience=cfg["patience"])
    extra = {}
    t0 = time.time()

    if which == "S3":
        feats, hist = forward_select(X, y, ids, folds)
        extra = {"features": feats, "selection_history": hist}

        def build(trial):
            p = {"max_depth": trial.suggest_int("max_depth", 4, 40),
                 "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 200),
                 "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
                 "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
            return lambda: S3(p, feats)
    else:
        def xgb_space(trial):
            return {"learning_rate": trial.suggest_float("learning_rate", cfg["lr_low"],
                                                         cfg["lr_high"], log=True),
                    "max_depth": trial.suggest_int("max_depth", 3, 12),
                    "min_child_weight": trial.suggest_float("min_child_weight", 1, 20),
                    "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0)}

        if which == "S1":
            def build(trial):
                p = xgb_space(trial)
                k = trial.suggest_categorical("smote_k", [3, 5, 7])
                return lambda: S1(p, smote_k=k, **common)
        elif which == "S1plus":
            def build(trial):
                p = xgb_space(trial)
                a = trial.suggest_categorical("alpha", [0.0, 0.5, 1.0])
                return lambda: S1Plus(p, alpha=a, **common)
        else:
            raise SystemExit(f"unknown model {which}")

    def objective(trial):
        t = time.time()
        score, iters = oof_score(build(trial), X, y, ids, folds)
        trial.set_user_attr("iters", iters)
        trial.set_user_attr("seconds", round(time.time() - t, 1))
        log(f"{which} trial {trial.number}: macro-F1 {score:.4f} iters {iters} "
            f"({time.time()-t:.0f}s) {trial.params}")
        return score

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg["optuna_seed"]))
    study.optimize(objective, n_trials=cfg["n_trials"], catch=(Exception,))
    trials = study.trials_dataframe()
    trials.to_csv(TAB / f"trials_{which}.csv", index=False)
    best = study.best_trial
    iters = [i for i in best.user_attrs.get("iters", []) if i]
    out = {"model": which, "best_params": best.params, "best_oof_macro_f1": best.value,
           "n_rounds": int(np.mean(iters)) if iters else None, "fold_iters": iters,
           "n_trials": len(study.trials),
           "n_failed": sum(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials),
           "seconds": round(time.time() - t0), "config": cfg, "env": environment(), **extra}

    # Fig. 4 data: training curve of the best XGBoost configuration on inner fold 0,
    # all max_rounds rounds without early stopping
    if which in ("S1", "S1plus"):
        p = {k: v for k, v in best.params.items() if k not in ("alpha", "smote_k")}
        m = (S1(p, smote_k=best.params["smote_k"], **common) if which == "S1"
             else S1Plus(p, alpha=best.params["alpha"], **common))
        tr, va = folds[0]
        m.fit(X.iloc[tr], y[tr], X_val=X.iloc[va], y_val=y[va], n_rounds=cfg["max_rounds"])
        ev = m.evals_result_
        pd.DataFrame({"round": np.arange(1, len(ev["validation_0"]["mlogloss"]) + 1),
                      "train_logloss": ev["validation_0"]["mlogloss"],
                      "val_logloss": ev["validation_1"]["mlogloss"]}).to_csv(
            TAB / f"curve_{which}.csv", index=False)
    save_json(out, ART / f"tune_{which}.json")
    log(f"{which}: best OOF macro-F1 {best.value:.4f}, rounds {out['n_rounds']}, "
        f"{out['seconds']}s")


if __name__ == "__main__":
    main(sys.argv[1])
