"""Shared Exp B (B_day) code, copied from notebook 1_MAIN_Thesis_COMPLETE.

  prepare()      cells 7 + 13: load CIC-IDS2017, de-duplicate, fe_cic, build source/target,
                 fit Preproc on source training rows, transform the target, 70/15/15 split
  label_subset() make_builder(...)(frac, seed): labelled training and validation subsets
  dnn / fit / predict / xgb_fit / metrics   cells 3 + 4, unchanged except for optional
                 class-weight and loss arguments used by the balancing experiments
"""
from __future__ import annotations

import gc
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split as tts
from sklearn.utils.class_weight import compute_class_weight

from detector import SEED, Preproc, fe_cic

P1_S = ["mlp_dense_2", "mlp_dense_3", "mlp_output", "mlp_bn_1", "mlp_bn_2"]   # same-schema TL: trainable layers
THESIS_SEEDS_B = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]


# --------------------------------------------------------------------------- notebook helpers
def split_idx(y, te=.15, va=.15, seed=SEED):
    i = np.arange(len(y)); tr, tmp = tts(i, test_size=te + va, stratify=y, random_state=seed)
    v, t = tts(tmp, test_size=te / (te + va), stratify=y[tmp], random_state=seed); return tr, v, t


def dnn(dim, name="DNN"):
    from tensorflow import keras
    L = keras.layers
    i = L.Input((dim,), name="mlp_input")
    x = L.Dense(128, "relu", name="mlp_dense_1")(i); x = L.BatchNormalization(name="mlp_bn_1")(x); x = L.Dropout(.3)(x)
    x = L.Dense(64, "relu", name="mlp_dense_2")(x); x = L.BatchNormalization(name="mlp_bn_2")(x); x = L.Dropout(.3)(x)
    x = L.Dense(32, "relu", name="mlp_dense_3")(x); x = L.Dropout(.2)(x)
    return keras.Model(i, L.Dense(1, "sigmoid", name="mlp_output")(x), name=name)


def fit(m, D, lr, ep, bs=256, pat=10, verbose=2, class_weight="balanced", loss="binary_crossentropy"):
    """class_weight='balanced' (thesis default) or None; loss may be a Keras loss object."""
    from tensorflow import keras
    cw = (dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=D["ytr"])))
          if class_weight == "balanced" else None)
    m.compile(keras.optimizers.Adam(lr), loss, metrics=["accuracy", keras.metrics.AUC(name="auc")], jit_compile=False)
    h = m.fit(D["Xtr"], D["ytr"], validation_data=(D["Xva"], D["yva"]), epochs=ep, batch_size=bs,
              class_weight=cw, verbose=verbose,
              callbacks=[keras.callbacks.EarlyStopping("val_auc", mode="max", patience=pat, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau("val_auc", mode="max", factor=.5, patience=5, min_lr=1e-6)])
    return len(h.history["loss"])


def predict(m, X):
    return np.nan_to_num(m.predict(X, batch_size=4096, verbose=0).ravel(), nan=0.5, posinf=1.0, neginf=0.0)


def xgb_fit(D, s, n=600, lr=0.1, base=None, spw="auto"):
    """spw='auto' = neg/pos as in the thesis; pass 1.0 after resampling to avoid double correction."""
    import xgboost as xgb
    pos = max(1, int(D["ytr"].sum())); neg = len(D["ytr"]) - pos
    clf = xgb.XGBClassifier(n_estimators=n, learning_rate=lr, max_depth=8, subsample=.8, colsample_bytree=.8,
                            tree_method="hist", eval_metric="aucpr", early_stopping_rounds=30,
                            scale_pos_weight=neg / pos if spw == "auto" else spw,
                            random_state=s, n_jobs=-1, verbosity=0)
    return clf.fit(D["Xtr"], D["ytr"], eval_set=[(D["Xva"], D["yva"])], verbose=False, xgb_model=base)


def metrics(yv, sv, yt, st):
    p, r, t = precision_recall_curve(yv, sv)
    thr = t[np.argmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-9))]
    pr = (st >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(yt, pr), prec=precision_score(yt, pr, zero_division=0),
                rec=recall_score(yt, pr), f1=f1_score(yt, pr), mcc=matthews_corrcoef(yt, pr),
                auc=roc_auc_score(yt, st), pr_auc=average_precision_score(yt, st), fpr=fp / max(fp + tn, 1),
                thr=float(thr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# ------------------------------------------------------------------------------ data
def prepare(data_dir, source_model=None, out_dir="models", keep_raw=False, log=print):
    """Notebook cells 7 + 13 for condition B_day. Returns a dict P used by train.py and experiment.py."""
    from tensorflow import keras
    files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if len(files) != 8:
        raise SystemExit(f"Expected the 8 dhoogla/cicids2017 parquet files in {data_dir}, found {len(files)}.")
    parts = []
    for f in files:
        d = pd.read_parquet(f); d.columns = d.columns.str.strip()
        d = d.astype({c: "float32" for c in d.select_dtypes("float64").columns})
        d["__file"] = os.path.basename(f); parts.append(d)
    cic = pd.concat(parts, ignore_index=True); del parts
    log(f"raw: {cic.shape}")
    cic = cic.loc[~cic.drop(columns="__file").duplicated()].reset_index(drop=True)
    log(f"after de-duplication: {cic.shape} (thesis: 2,199,213)")
    atype = np.asarray(cic["Label"].astype(str).str.strip(), dtype=str)
    ftag = cic["__file"].str.lower().values
    yC = (pd.Series(atype).str.lower() != "benign").astype(int).values
    raw_cols = list(cic.drop(columns=["Label", "__file"]).select_dtypes("number").columns)
    XC = fe_cic(cic[raw_cols]); del cic; gc.collect()
    log(f"features after engineering: {XC.shape[1]} (thesis: 82)")

    tgt_file = np.array([("webattacks" in f) or ("infiltration" in f) for f in ftag]); att = yC == 1
    ta, sa = np.where(att & tgt_file)[0], np.where(att & ~tgt_file)[0]
    bt_day, bs_day = np.where(~att & tgt_file)[0], np.where(~att & ~tgt_file)[0]
    log(f"unseen attacks {len(ta):,} | source attacks {len(sa):,} | benign in target files {len(bt_day):,} "
        f"| other benign {len(bs_day):,}   (thesis: 2,179 | 334,313 | 321,619 | 1,541,102)")
    si, ti = np.concatenate([sa, bs_day]), np.concatenate([ta, bt_day])
    s_tr, s_va, _ = [si[i] for i in split_idx(yC[si])]

    log("Fitting Preproc on source training rows ...")
    pp = Preproc().fit(XC.iloc[s_tr], yC[s_tr])
    log(f"  features kept: {len(pp.cols)}")

    if source_model:
        src = keras.models.load_model(source_model)
        if src.input_shape[1] != len(pp.cols):
            raise SystemExit(f"Source model expects {src.input_shape[1]} features, Preproc gives {len(pp.cols)}: "
                             "data or code differs from the thesis run.")
        log(f"Using saved source network {source_model} ({src.input_shape[1]} inputs)")
        src_path = source_model; del src
    else:
        log("Training source network (slow: ~1.9 M flows) ...")
        DS = dict(Xtr=pp.transform(XC.iloc[s_tr]), ytr=yC[s_tr], Xva=pp.transform(XC.iloc[s_va]), yva=yC[s_va])
        keras.utils.set_random_seed(SEED); src = dnn(DS["Xtr"].shape[1], "src_B_day")
        fit(src, DS, 1e-3, 100, bs=512)
        os.makedirs(out_dir, exist_ok=True)
        src_path = os.path.join(out_dir, "source.keras"); src.save(src_path); del DS, src

    P = dict(Xt=pp.transform(XC.iloc[ti]), yt=yC[ti], ct=atype[ti], pp=pp, src_path=src_path, raw_cols=raw_cols)
    if keep_raw:
        P["raw_t"] = XC.iloc[ti][raw_cols].reset_index(drop=True)
    del XC; gc.collect()
    P["tr_p"], P["va_p"], P["te_p"] = split_idx(P["yt"])
    return P


def label_subset(P, frac, seed):
    """make_builder(...)(frac, seed) for Exp B."""
    yt, tr_p, va_p = P["yt"], P["tr_p"], P["va_p"]
    tr = tr_p if frac >= 1 else tts(tr_p, train_size=frac, stratify=yt[tr_p], random_state=seed)[0]
    nv = max(50, int(len(tr) * 15 / 70))
    va = va_p if nv >= len(va_p) - 5 else tts(va_p, train_size=nv, stratify=yt[va_p], random_state=seed)[0]
    return tr, va


def save_cache(P, path):
    np.savez_compressed(path, Xt=P["Xt"], yt=P["yt"], ct=np.asarray(P["ct"], dtype=str), tr_p=P["tr_p"], va_p=P["va_p"],
                        te_p=P["te_p"], src_path=np.array(P["src_path"]))
    joblib.dump(P["pp"], path + ".preproc.joblib")


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    P = {k: z[k] for k in ("Xt", "yt", "ct", "tr_p", "va_p", "te_p")}
    P["src_path"] = str(z["src_path"]); P["pp"] = joblib.load(path + ".preproc.joblib")
    return P
