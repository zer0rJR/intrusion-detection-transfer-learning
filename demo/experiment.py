"""Experiment pipeline for Exp B (B_day): thesis baselines vs proposed hybrids vs class balancing.

Every arm is trained on the SAME labelled target subset for a given (frac, seed), thresholds are
chosen on the natural-ratio validation subset, and the locked test split is scored once, exactly
as in the thesis. Resampling (if any) touches the training subset only.

Arms ("BASE" or "BASE+BALANCE"):
  Thesis baselines
    Scratch   DNN, random init                         TL       saved source DNN fine-tuned
    XGB       target-only XGBoost                       XGB_TL   source XGBoost continued (needs --source-xgb)
  Proposed
    HYB_src   XGBoost on [48 features + source-DNN embedding]     (source knowledge -> best learner)
    HYB_tl    XGBoost on [48 features + fine-tuned TL embedding]
    EMB_src   XGBoost on the source embedding only                (ablation: embedding alone)
    AVG       mean of TL and XGB probabilities                    (simple ensemble, no extra fitting)
  Balancing (suffix, training subset only)
    ros | smote | smote_tomek | undersample   resample to attack:benign = --ratio, class weights OFF
    family_mean   oversample each attack family below the mean family count up to the mean,
                  class weights ON (binary imbalance remains)
    focal         DNN arms only: binary focal loss (gamma 2) + class weights

  python experiment.py --data-dir data/cicids2017 --source-model thesis/cmp_src_B_day.keras \
                       --source-xgb thesis/cmp_src_B_day_xgb.json --out results
  python analyze.py --runs results/runs.csv --thesis-csv thesis/all_runs_complete.csv
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from expb import (P1_S, THESIS_SEEDS_B, dnn, fit, label_subset, load_cache, metrics, predict, prepare,
                  save_cache, xgb_fit)

DEFAULT_ARMS = ("Scratch,TL,XGB,XGB_TL,HYB_src,HYB_tl,EMB_src,AVG,"
                "XGB+ros,XGB+smote,XGB+smote_tomek,XGB+undersample,XGB+family_mean,"
                "TL+smote,TL+family_mean,TL+focal,HYB_src+smote,HYB_src+family_mean")
BASES = {"Scratch", "TL", "XGB", "XGB_TL", "HYB_src", "HYB_tl", "EMB_src", "AVG"}
BALANCES = {"none", "ros", "smote", "smote_tomek", "undersample", "family_mean", "focal"}
DNN_BASES = {"Scratch", "TL"}


# ------------------------------------------------------------------------------ balancing
def resample(X, y, fam, method, seed, ratio):
    """Return (X, y, class_weighting) for the TRAINING subset only."""
    if method in ("none", "focal"):
        return X, y, "balanced"
    if method == "family_mean":
        att = np.flatnonzero(y == 1)
        fams, counts = np.unique(fam[att], return_counts=True)
        target = int(round(counts.mean()))
        rng = np.random.default_rng(seed); extra = []
        for f, c in zip(fams, counts):
            if c < target:
                extra.append(rng.choice(att[fam[att] == f], target - c, replace=True))
        if extra:
            e = np.concatenate(extra); X, y = np.vstack([X, X[e]]), np.concatenate([y, y[e]])
        return X, y, "balanced"

    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos / max(n_neg, 1) >= ratio:              # already at or above the requested ratio
        return X, y, None
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    if method in ("smote", "smote_tomek") and n_pos < 2:
        method = "ros"                                 # SMOTE needs at least 2 minority samples
    k = max(1, min(5, n_pos - 1))
    sampler = {
        "ros": lambda: RandomOverSampler(sampling_strategy=ratio, random_state=seed),
        "smote": lambda: SMOTE(sampling_strategy=ratio, k_neighbors=k, random_state=seed),
        "smote_tomek": lambda: SMOTETomek(smote=SMOTE(sampling_strategy=ratio, k_neighbors=k, random_state=seed),
                                          random_state=seed),
        "undersample": lambda: RandomUnderSampler(sampling_strategy=ratio, random_state=seed),
    }[method]()
    Xr, yr = sampler.fit_resample(X, y)
    return np.asarray(Xr, dtype=np.float32), np.asarray(yr), None


# ------------------------------------------------------------------------------ runner
class SeedRun:
    """All arms for one (frac, seed). Caches the plain TL / XGB models used by HYB_tl and AVG."""

    def __init__(self, P, frac, seed, args):
        self.P, self.frac, self.seed, self.a = P, frac, seed, args
        Xt, yt = P["Xt"], P["yt"]
        tr, va = label_subset(P, frac, seed); te = P["te_p"]
        self.Xtr, self.ytr, self.ftr = Xt[tr], yt[tr], P["ct"][tr]
        self.Xva, self.yva, self.Xte, self.yte = Xt[va], yt[va], Xt[te], yt[te]
        self.cache = {}

    # --- helpers
    def _D(self, Xtr, ytr, f=lambda X: X):
        return dict(Xtr=f(Xtr), ytr=ytr, Xva=f(self.Xva), yva=self.yva, Xte=f(self.Xte), yte=self.yte)

    def _embedder(self, model):
        from tensorflow import keras
        e = keras.Model(model.inputs, model.get_layer(self.a.emb_layer).output)
        return lambda X: e.predict(X, batch_size=4096, verbose=0).astype(np.float32)

    def _source(self):
        from tensorflow import keras
        if "src" not in self.cache:
            self.cache["src"] = keras.models.load_model(self.P["src_path"])
        return self.cache["src"]

    def _train_dnn(self, base, D, cw, focal):
        from tensorflow import keras
        keras.utils.set_random_seed(self.seed)
        if base == "Scratch":
            m, lr = dnn(D["Xtr"].shape[1], "Scratch"), 1e-3
        else:
            m, lr = keras.models.load_model(self.P["src_path"]), 3e-4
            for l in m.layers: l.trainable = l.name in P1_S
        loss = (keras.losses.BinaryFocalCrossentropy(gamma=2.0) if focal else "binary_crossentropy")
        ep = fit(m, D, lr, self.a.epochs, verbose=0, class_weight=cw, loss=loss)
        return m, predict(m, D["Xva"]), predict(m, D["Xte"]), ep

    def _xgb(self, D, cw, base=None, n=600, lr=0.1):
        clf = xgb_fit(D, self.seed, n=n, lr=lr, base=base, spw="auto" if cw == "balanced" else 1.0)
        return clf.predict_proba(D["Xva"])[:, 1], clf.predict_proba(D["Xte"])[:, 1]

    # --- one arm
    def run(self, arm):
        if arm in self.cache.get("done", {}):            # e.g. TL already trained for AVG / HYB_tl
            return self.cache["done"][arm]
        base, _, bal = arm.partition("+"); bal = bal or "none"
        if bal == "focal" and base not in DNN_BASES:
            raise SystemExit(f"{arm}: focal loss applies to DNN arms only")
        Xtr, ytr, cw = resample(self.Xtr, self.ytr, self.ftr, bal, self.seed, self.a.ratio)
        ep = 0
        if base in DNN_BASES:
            m, sv, st, ep = self._train_dnn(base, self._D(Xtr, ytr), cw, bal == "focal")
            if arm == "TL":
                self.cache["TL_model"], self.cache["TL"] = m, (sv, st)
        elif base == "XGB":
            sv, st = self._xgb(self._D(Xtr, ytr), cw)
            if arm == "XGB":
                self.cache["XGB"] = (sv, st)
        elif base == "XGB_TL":
            if not self.a.source_xgb:
                raise SystemExit("XGB_TL needs --source-xgb (thesis/cmp_src_B_day_xgb.json)")
            import xgboost as xgb
            b = xgb.Booster(); b.load_model(self.a.source_xgb)
            sv, st = self._xgb(self._D(Xtr, ytr), cw, base=b, n=300, lr=0.05)      # thesis settings
        elif base in ("HYB_src", "EMB_src", "HYB_tl"):
            if base == "HYB_tl":
                if "TL_model" not in self.cache:
                    self.run("TL")
                emb = self._embedder(self.cache["TL_model"])
            else:
                emb = self._embedder(self._source())
            f = (lambda X: np.hstack([X, emb(X)])) if base != "EMB_src" else emb
            sv, st = self._xgb(self._D(Xtr, ytr, f), cw)
        elif base == "AVG":
            for need in ("TL", "XGB"):
                if need not in self.cache:
                    self.run(need)
            (tv, tt), (xv, xt) = self.cache["TL"], self.cache["XGB"]
            sv, st = (tv + xv) / 2, (tt + xt) / 2
        else:
            raise SystemExit(f"unknown arm {arm}")
        res = metrics(self.yva, sv, self.yte, st)
        res.update(n_train=int(len(ytr)), n_train_att=int(ytr.sum()), epochs=ep)
        self.cache.setdefault("done", {})[arm] = (res, st >= res["thr"])
        return self.cache["done"][arm]


def parse_arms(s):
    arms = [a.strip() for a in s.split(",") if a.strip()]
    for a in arms:
        b, _, bal = a.partition("+")
        if b not in BASES or (bal and bal not in BALANCES):
            raise SystemExit(f"Bad arm '{a}'. Bases: {sorted(BASES)}; balancing: {sorted(BALANCES)}")
    return arms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", help="folder with the 8 dhoogla/cicids2017 parquet files")
    ap.add_argument("--source-model", default=None, help="thesis/cmp_src_B_day.keras")
    ap.add_argument("--source-xgb", default=None, help="thesis/cmp_src_B_day_xgb.json (for XGB_TL)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fracs", default="0.05,0.10")
    ap.add_argument("--seeds", default=",".join(map(str, THESIS_SEEDS_B)))
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--ratio", type=float, default=0.2, help="attack:benign after resampling (0.2 = 1:5)")
    ap.add_argument("--emb-layer", default="mlp_dense_3", help="layer used as embedding (mlp_dense_3=32, mlp_dense_2=64)")
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    arms = parse_arms(args.arms)
    if not args.source_xgb:
        arms = [a for a in arms if not a.startswith("XGB_TL")]
    fracs = [float(x) for x in args.fracs.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "expb_cache.npz")
    runs_csv, fam_csv = os.path.join(args.out, "runs.csv"), os.path.join(args.out, "per_family.csv")

    if os.path.exists(cache):
        print(f"Loading prepared target data from {cache}")
        P = load_cache(cache)
    else:
        if not args.data_dir:
            raise SystemExit("--data-dir is required on the first run")
        P = prepare(args.data_dir, args.source_model, args.out)
        save_cache(P, cache)

    done = set()
    if os.path.exists(runs_csv):
        R = pd.read_csv(runs_csv); done = set(zip(R.frac.round(6), R.seed, R.cfg))
    te_y, te_c = P["yt"][P["te_p"]], P["ct"][P["te_p"]]
    fams = sorted(set(te_c[te_y == 1]))
    total = len(fracs) * len(seeds) * len(arms); k = 0

    for frac in fracs:
        for seed in seeds:
            todo = [a for a in arms if (round(frac, 6), seed, a) not in done]
            k += len(arms) - len(todo)
            if not todo:
                continue
            run = SeedRun(P, frac, seed, args)
            print(f"\n== frac={frac} seed={seed}: {len(run.ytr):,} labels ({int(run.ytr.sum())} attacks)")
            for arm in todo:
                t = time.time(); res, pred = run.run(arm); k += 1
                row = dict(exp="B_day", frac=frac, seed=seed, cfg=arm, **res, sec=round(time.time() - t, 1))
                pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not os.path.exists(runs_csv), index=False)
                fam_rows = [dict(frac=frac, seed=seed, cfg=arm, family=f, n=int((te_c == f).sum()),
                                 recall=float(pred[te_c == f].mean())) for f in fams]
                pd.DataFrame(fam_rows).to_csv(fam_csv, mode="a", header=not os.path.exists(fam_csv), index=False)
                print(f"  [{k:>4}/{total}] {arm:22s} F1 {res['f1']:.3f}  PR-AUC {res['pr_auc']:.3f}  "
                      f"FPR {res['fpr']:.4f}  train {res['n_train']:,}/{res['n_train_att']:,} att  {row['sec']}s")
    print(f"\nDone. Results: {runs_csv}, {fam_csv}\nNext: python analyze.py --runs {runs_csv}")


if __name__ == "__main__":
    main()
