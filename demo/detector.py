"""Shared code, copied from the thesis notebook 1_MAIN_Thesis_COMPLETE (cells 2 and 3) so the
deployed models see exactly the same features as in the experiments.

  fe_cic    : row-wise CIC feature engineering (clip artefacts, 5 extra ratio features)
  Preproc   : zero-variance drop -> |r| > 0.95 drop -> QuantileTransformer(normal), fitted on
              SOURCE training rows only (PIPE default: scaler='quantile', select='corr')
  Detector  : loads the bundle written by train.py and scores raw CICFlowMeter flows
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer

SEED = 42
MODEL_NAMES = ("xgboost", "tl", "scratch")
MODEL_TITLES = {
    "xgboost": "XGBoost (target-only)",
    "tl": "Transfer learning (fine-tuned DNN)",
    "scratch": "Scratch DNN (target-only)",
}
LABEL_CANDIDATES = ("Label", "label", "ClassLabel")

# Original MachineLearningCVE CSV names -> dhoogla parquet names used in training
ALIASES = {
    "Total Length of Fwd Packets": "Fwd Packets Length Total",
    "Total Length of Bwd Packets": "Bwd Packets Length Total",
    "Min Packet Length": "Packet Length Min",
    "Max Packet Length": "Packet Length Max",
    "Average Packet Size": "Avg Packet Size",
    "Init_Win_bytes_forward": "Init Fwd Win Bytes",
    "Init_Win_bytes_backward": "Init Bwd Win Bytes",
    "act_data_pkt_fwd": "Fwd Act Data Packets",
    "min_seg_size_forward": "Fwd Seg Size Min",
}

# ---------------------------------------------------------------- notebook cell 2: fe_cic
CIC_ART = ["Fwd Header Length", "Bwd Header Length", "Fwd Seg Size Min", "Flow Duration"]
FE_DEPS = {
    "Fwd_Bwd_Pkt_Ratio": ["Total Fwd Packets", "Total Backward Packets"],
    "Fwd_Bwd_Byte_Ratio": ["Fwd Packets Length Total", "Bwd Packets Length Total"],
    "Pkt_Size_CoV": ["Packet Length Std", "Packet Length Mean"],
    "Flow_Activity_Ratio": ["Active Mean", "Idle Mean"],
    "Bytes_Per_Sec_Total": ["Flow Bytes/s"],
}


def fe_cic(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy(); eps = 1e-6
    for cols in FE_DEPS.values():                      # (deployment only) tolerate missing inputs
        for c in cols:
            if c not in d:
                d[c] = 0.0
    for c in CIC_ART:
        if c in d: d[c] = d[c].clip(lower=0)
    d["Fwd_Bwd_Pkt_Ratio"] = d["Total Fwd Packets"] / (d["Total Backward Packets"] + eps)
    d["Fwd_Bwd_Byte_Ratio"] = d["Fwd Packets Length Total"] / (d["Bwd Packets Length Total"] + eps)
    d["Pkt_Size_CoV"] = d["Packet Length Std"] / (d["Packet Length Mean"] + eps)
    d["Flow_Activity_Ratio"] = d["Active Mean"] / (d["Idle Mean"] + eps)
    d["Bytes_Per_Sec_Total"] = d["Flow Bytes/s"].clip(lower=0)
    new = ["Fwd_Bwd_Pkt_Ratio", "Fwd_Bwd_Byte_Ratio", "Pkt_Size_CoV", "Flow_Activity_Ratio"]
    d[new] = d[new].replace([np.inf, -np.inf], np.nan).fillna(0)
    return d


def clean(X: pd.DataFrame) -> pd.DataFrame:
    return X.replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")


# ---------------------------------------------------------------- notebook cell 3: Preproc
class Preproc:
    """scaler='quantile', select='corr' (the PIPE default used for every reported model)."""

    def __init__(self, corr=0.95, seed=SEED, corr_n=300000, verbose=False):
        self.corr, self.seed, self.corr_n, self.verbose = corr, seed, corr_n, verbose

    def fit(self, X, y=None):
        X = clean(X); rng = np.random.RandomState(self.seed)
        keep = [c for c in X.columns if X[c].nunique() > 1]                        # 1. zero-variance
        idx = rng.choice(len(X), min(self.corr_n, len(X)), replace=False)
        cm = X.iloc[idx][keep].corr().abs()                                        # 2. |r| > 0.95
        up = cm.where(np.triu(np.ones(cm.shape), 1).astype(bool))
        drop = [c for c in up.columns if (up[c] > self.corr).any()]
        keep = [c for c in keep if c not in drop]
        self.cols = keep
        self.sc = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(X)),
                                      subsample=200000, random_state=self.seed).fit(X[keep])  # 3. scaling
        if self.verbose:
            print(f"  zero-variance/correlated dropped -> {len(keep)} features")
        return self

    def transform(self, X):
        Z = self.sc.transform(clean(X.reindex(columns=self.cols)))
        return np.nan_to_num(np.asarray(Z, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)

    # deployment helpers
    def required_raw(self) -> list[str]:
        req = set()
        for c in self.cols:
            req.update(FE_DEPS.get(c, [c]))
        return sorted(req)

    def missing_columns(self, df: pd.DataFrame) -> list[str]:
        return [c for c in self.required_raw() if c not in df.columns]


def save_preproc(pp: Preproc, path: str):
    """Saved as plain data (column list + fitted sklearn scaler) so it loads anywhere."""
    joblib.dump({"cols": list(pp.cols), "sc": pp.sc}, path)


def load_preproc(path: str) -> Preproc:
    obj = joblib.load(path)
    if isinstance(obj, dict):
        pp = Preproc(); pp.cols, pp.sc = obj["cols"], obj["sc"]; return pp
    return obj


# ---------------------------------------------------------------- input handling
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    return df.rename(columns={k: v for k, v in ALIASES.items() if k in df.columns and v not in df.columns})


def find_label_col(df: pd.DataFrame) -> str | None:
    return next((c for c in LABEL_CANDIDATES if c in df.columns), None)


def to_binary(labels: pd.Series) -> np.ndarray:
    return (labels.astype(str).str.strip().str.lower() != "benign").to_numpy(dtype=np.int8)


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    num = df.drop(columns=[c for c in LABEL_CANDIDATES if c in df.columns])
    num = num.apply(pd.to_numeric, errors="coerce")
    return fe_cic(num)


# ---------------------------------------------------------------- deployed bundle
class Detector:
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.pre = load_preproc(os.path.join(model_dir, "preproc.joblib"))
        self.thresholds = {k: float(v) for k, v in self.meta["thresholds"].items()}

        import xgboost as xgb
        clf = xgb.XGBClassifier()
        clf.load_model(os.path.join(model_dir, "xgboost.json"))
        self.models = {"xgboost": clf}
        import tensorflow as tf                      # slow import, so done lazily
        for name in ("tl", "scratch"):
            self.models[name] = tf.keras.models.load_model(os.path.join(model_dir, f"{name}.keras"))

    def scores(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self.pre.transform(featurize(clean_columns(df.copy())))
        out = {"xgboost": self.models["xgboost"].predict_proba(X)[:, 1]}
        for name in ("tl", "scratch"):
            p = self.models[name].predict(X, batch_size=4096, verbose=0).ravel()
            out[name] = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
        return out

    def predict(self, df: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
        thr = {**self.thresholds, **(thresholds or {})}
        s = self.scores(df)
        res = pd.DataFrame(index=df.index)
        for name in MODEL_NAMES:
            res[f"{name}_score"] = s[name]
            res[f"{name}_alert"] = (s[name] >= thr[name]).astype(int)
        return res
