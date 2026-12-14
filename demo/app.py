"""Localhost dashboard: run `streamlit run app.py` and open http://localhost:8501"""
import io
import os

import numpy as np
import pandas as pd
import streamlit as st

from detector import MODEL_NAMES, MODEL_TITLES, Detector, clean_columns, find_label_col, to_binary

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
# Mean of 10 seeds, Exp B, 10 % budget (Table 4.2 of the report)
REPORT_F1 = {"xgboost": 0.956, "tl": 0.904, "scratch": 0.760}

st.set_page_config(page_title="Intrusion Detection with Transfer Learning", layout="wide")


@st.cache_resource(show_spinner="Loading models ...")
def load_detector():
    return Detector(MODEL_DIR)


def metric_row(y, alert, score):
    from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
    tn = int(((alert == 0) & (y == 0)).sum()); fp = int(((alert == 1) & (y == 0)).sum())
    fn = int(((alert == 0) & (y == 1)).sum()); tp = int(((alert == 1) & (y == 1)).sum())
    both = len(np.unique(y)) == 2
    return {
        "F1": f1_score(y, alert, zero_division=0),
        "Precision": precision_score(y, alert, zero_division=0),
        "Recall": recall_score(y, alert, zero_division=0),
        "MCC": matthews_corrcoef(y, alert) if both else np.nan,
        "ROC-AUC": roc_auc_score(y, score) if both else np.nan,
        "FPR": fp / max(fp + tn, 1),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


st.title("Potential Intrusion and Anomaly Detection Using Transfer Learning")
st.caption("FYDP demo, Daffodil International University. Scenario: Exp B, CIC-IDS2017, "
           "attack families unseen during source pretraining (web attacks and infiltration).")

if not os.path.exists(os.path.join(MODEL_DIR, "meta.json")):
    st.error(f"No trained models found in `{MODEL_DIR}/`. Run `python train.py --data-dir <CIC-IDS2017 folder> "
             "--source-model thesis/cmp_src_B_day.keras` first.")
    st.stop()

det = load_detector()
meta = det.meta

# ------------------------------------------------------------------ the finding
st.subheader("Finding being demonstrated")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        "- **Transfer helps inside one network.** Fine-tuning a model pretrained on other "
        "CIC-IDS2017 traffic beat training from scratch on the same few target labels.\n"
        "- **But a target-only XGBoost was still the best detector.** Claims of transfer gain "
        "must name the baseline.")
    cnt = meta["counts"]
    st.markdown(f"Labelled target flows used: **{cnt['train_labels']:,}** for training "
                f"(**{cnt['train_attacks']}** attacks) and **{cnt['val_labels']:,}** for validation. "
                f"Label budget: {meta['frac']:.0%} of the target training split, seed {meta['seed']}. "
                f"TL starts from the saved thesis source network `{meta['source_model']}`.")
with c2:
    rows = []
    for k in MODEL_NAMES:
        m = meta["test_metrics"][k]
        rows.append({"Model": MODEL_TITLES[k], "F1 (deployed)": m["f1"], "FPR (deployed)": m["fpr"],
                     "F1 (thesis log, same seed)": meta.get("logged_f1", {}).get(k, np.nan),
                     "F1 (report, 10-seed mean)": REPORT_F1[k]})
    st.dataframe(pd.DataFrame(rows).style.format({"F1 (deployed)": "{:.3f}", "FPR (deployed)": "{:.4f}",
                                                  "F1 (thesis log, same seed)": "{:.3f}",
                                                  "F1 (report, 10-seed mean)": "{:.3f}"}, na_rep="-"),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ input
st.subheader("Score network flows")
src = st.radio("Input", ["Bundled sample (held-out target test flows)", "Upload CSV / Parquet"],
               horizontal=True)
df = None
if src.startswith("Bundled"):
    path = os.path.join(MODEL_DIR, "sample_flows.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        st.warning("sample_flows.csv not found in the model folder.")
else:
    up = st.file_uploader("CICFlowMeter flow file (same columns as CIC-IDS2017). "
                          "A 'Label' column is optional; if present, metrics are shown.",
                          type=["csv", "parquet"])
    if up is not None:
        df = pd.read_parquet(io.BytesIO(up.read())) if up.name.endswith(".parquet") else pd.read_csv(up, low_memory=False)

if df is None:
    st.stop()
df = clean_columns(df)

missing = det.pre.missing_columns(df)
if missing:
    st.warning(f"{len(missing)} feature column(s) missing; they will be filled with 0 and results "
               f"may be unreliable: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")

with st.expander("Decision thresholds (default = chosen on validation data, as in the report)"):
    thr = {}
    cols = st.columns(3)
    for col, k in zip(cols, MODEL_NAMES):
        thr[k] = col.slider(MODEL_TITLES[k], 0.0, 1.0, float(det.thresholds[k]), 0.001, format="%.3f")

with st.spinner(f"Scoring {len(df):,} flows with 3 models ..."):
    res = det.predict(df, thr)

label_col = find_label_col(df)
y = to_binary(df[label_col]) if label_col else None

# ------------------------------------------------------------------ results
k1, k2, k3, k4 = st.columns(4)
k1.metric("Flows scored", f"{len(df):,}")
for col, k in zip((k2, k3, k4), MODEL_NAMES):
    col.metric(f"Alerts: {MODEL_TITLES[k].split(' (')[0]}", f"{int(res[f'{k}_alert'].sum()):,}")

if y is not None:
    st.markdown(f"**Performance on this file** (ground truth from `{label_col}`; attack = positive class)")
    perf = pd.DataFrame({MODEL_TITLES[k]: metric_row(y, res[f"{k}_alert"].to_numpy(), res[f"{k}_score"].to_numpy())
                         for k in MODEL_NAMES}).T
    st.dataframe(perf.style.format({c: "{:.3f}" for c in ["F1", "Precision", "Recall", "MCC", "ROC-AUC"]}
                                   | {"FPR": "{:.4f}"}), width="stretch")
    st.bar_chart(perf[["F1"]], horizontal=True)

st.markdown("**Flow-level predictions**")
show = pd.concat([df[[label_col]] if label_col else pd.DataFrame(index=df.index), res], axis=1)
only_alerts = st.checkbox("Show only flows flagged by at least one model")
if only_alerts:
    show = show[res[[f"{k}_alert" for k in MODEL_NAMES]].sum(axis=1) > 0]
st.dataframe(show.head(5000), width="stretch")
st.download_button("Download predictions (CSV)", pd.concat([df, res], axis=1).to_csv(index=False),
                   "predictions.csv", "text/csv")
