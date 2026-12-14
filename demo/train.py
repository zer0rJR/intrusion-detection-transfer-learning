"""Rebuild the three deployable models for the thesis' best finding: Exp B (B_day), CIC-IDS2017.

Mirrors notebook 1_MAIN_Thesis_COMPLETE (cells 7 and 13; shared code in expb.py). By default the
SAVED thesis source network (cmp_src_B_day.keras) is reused, so source pretraining is skipped.

  python train.py --data-dir data/cicids2017 --source-model thesis/cmp_src_B_day.keras \
                  --runs-csv thesis/all_runs_complete.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from expb import P1_S, dnn, fit, label_subset, metrics, predict, prepare, xgb_fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder with the 8 dhoogla/cicids2017 parquet files")
    ap.add_argument("--source-model", default=None,
                    help="thesis source network cmp_src_B_day.keras (omit to retrain it: slow)")
    ap.add_argument("--runs-csv", default=None, help="thesis all_runs_complete.csv, to compare with the logged run")
    ap.add_argument("--frac", type=float, default=0.10, help="labelled share of the target training split (thesis: 0.05, 0.10)")
    ap.add_argument("--seed", type=int, default=42, help="run seed (thesis Exp B: 42, 101, ..., 909)")
    ap.add_argument("--out", default="models")
    ap.add_argument("--sample-rows", type=int, default=3000)
    args = ap.parse_args()

    from tensorflow import keras
    os.makedirs(args.out, exist_ok=True); t0 = time.time()
    P = prepare(args.data_dir, args.source_model, args.out, keep_raw=True)
    Xt, yt, ct, te_p, pp, src_path = P["Xt"], P["yt"], P["ct"], P["te_p"], P["pp"], P["src_path"]
    tr, va = label_subset(P, args.frac, args.seed)
    D = dict(Xtr=Xt[tr], ytr=yt[tr], Xva=Xt[va], yva=yt[va], Xte=Xt[te_p], yte=yt[te_p])
    print(f"Target labels: train {len(tr):,} ({int(D['ytr'].sum())} attacks) | val {len(va):,} "
          f"({int(D['yva'].sum())} attacks) | test {len(te_p):,} ({int(D['yte'].sum())} attacks)")

    res, models = {}, {}
    print("\n[1/3] Scratch DNN ...")
    keras.utils.set_random_seed(args.seed); m = dnn(Xt.shape[1], "Scratch")
    ep = fit(m, D, 1e-3, 100, verbose=0)
    res["scratch"] = metrics(D["yva"], predict(m, D["Xva"]), D["yte"], predict(m, D["Xte"])) | {"epochs": ep}
    models["scratch"] = m

    print("[2/3] Transfer learning (fine-tune source network) ...")
    keras.utils.set_random_seed(args.seed); m = keras.models.load_model(src_path)
    for l in m.layers: l.trainable = l.name in P1_S
    ep = fit(m, D, 3e-4, 100, verbose=0)
    res["tl"] = metrics(D["yva"], predict(m, D["Xva"]), D["yte"], predict(m, D["Xte"])) | {"epochs": ep}
    models["tl"] = m

    print("[3/3] XGBoost (target-only) ...")
    clf = xgb_fit(D, args.seed)
    res["xgboost"] = metrics(D["yva"], clf.predict_proba(D["Xva"])[:, 1], D["yte"], clf.predict_proba(D["Xte"])[:, 1])
    models["xgboost"] = clf

    logged = {}
    if args.runs_csv and os.path.exists(args.runs_csv):
        R = pd.read_csv(args.runs_csv)
        R = R[(R.exp == "B_day") & np.isclose(R.frac, args.frac) & (R.seed == args.seed)]
        logged = {k: float(R[R.cfg == c].f1.iloc[0]) for k, c in [("scratch", "Scratch"), ("tl", "TL"), ("xgboost", "XGB")]
                  if (R.cfg == c).any()}
    print(f"\nTest set (target), frac={args.frac}, seed={args.seed}")
    print(f"{'model':9s} {'F1':>6s} {'logged':>7s} {'MCC':>6s} {'AP':>6s} {'AUC':>6s} {'FPR':>8s}  TP/FP/FN")
    for k in ("xgboost", "tl", "scratch"):
        r = res[k]; lg = f"{logged[k]:.3f}" if k in logged else "   -"
        print(f"{k:9s} {r['f1']:6.3f} {lg:>7s} {r['mcc']:6.3f} {r['pr_auc']:6.3f} {r['auc']:6.3f} {r['fpr']:8.4f}  "
              f"{r['tp']}/{r['fp']}/{r['fn']}")

    models["xgboost"].save_model(os.path.join(args.out, "xgboost.json"))
    models["tl"].save(os.path.join(args.out, "tl.keras"))
    models["scratch"].save(os.path.join(args.out, "scratch.keras"))
    joblib.dump(pp, os.path.join(args.out, "preproc.joblib"))

    rng = np.random.default_rng(args.seed)
    yte = D["yte"]; att_i, ben_i = te_p[yte == 1], te_p[yte == 0]
    n_att = min(len(att_i), args.sample_rows // 2)
    pick = np.concatenate([rng.choice(att_i, n_att, replace=False),
                           rng.choice(ben_i, min(len(ben_i), args.sample_rows - n_att), replace=False)])
    rng.shuffle(pick)
    P["raw_t"].iloc[pick].assign(Label=ct[pick]).to_csv(os.path.join(args.out, "sample_flows.csv"), index=False)

    meta = dict(scenario="Exp B (B_day): CIC-IDS2017 without web-attack/infiltration day-files -> those day-files",
                frac=args.frac, seed=args.seed, source_model=os.path.basename(src_path),
                n_features=len(pp.cols), features=pp.cols, required_raw=pp.required_raw(),
                counts=dict(train_labels=int(len(tr)), train_attacks=int(D["ytr"].sum()), val_labels=int(len(va)),
                            val_attacks=int(D["yva"].sum()), test=int(len(te_p)), test_attacks=int(yte.sum())),
                thresholds={k: res[k]["thr"] for k in res}, test_metrics=res, logged_f1=logged,
                train_seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    print(f"\nSaved to {args.out}/ in {meta['train_seconds']} s")


if __name__ == "__main__":
    main()
