"""REST API: run `uvicorn api:app --port 8000` and open http://localhost:8000/docs"""
import io
import os

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from detector import MODEL_NAMES, Detector

app = FastAPI(title="Intrusion detection with transfer learning (FYDP demo)")
det = Detector(os.environ.get("MODEL_DIR", "models"))


class Flows(BaseModel):
    flows: list[dict]          # each item: {"Flow Duration": 123, "Total Fwd Packets": 4, ...}
    model: str = "xgboost"     # xgboost | tl | scratch | all


def _run(df: pd.DataFrame, model: str):
    if model not in (*MODEL_NAMES, "all"):
        raise HTTPException(400, f"model must be one of {MODEL_NAMES + ('all',)}")
    res = det.predict(df)
    names = MODEL_NAMES if model == "all" else (model,)
    out = [{n: {"score": float(r[f"{n}_score"]), "attack": bool(r[f"{n}_alert"])} for n in names}
           for _, r in res.iterrows()]
    return {"n_flows": len(df), "missing_columns": det.pre.missing_columns(df),
            "thresholds": {n: det.thresholds[n] for n in names}, "predictions": out}


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODEL_NAMES)}


@app.get("/info")
def info():
    m = det.meta
    return {k: m[k] for k in ("scenario", "frac", "seed", "source_model", "counts", "thresholds", "test_metrics")} | \
           {"features": det.pre.cols, "required_columns": det.pre.required_raw()}


@app.post("/predict")
def predict(body: Flows):
    if not body.flows:
        raise HTTPException(400, "flows is empty")
    return _run(pd.DataFrame(body.flows), body.model)


@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...), model: str = "all"):
    raw = await file.read()
    df = pd.read_parquet(io.BytesIO(raw)) if file.filename.endswith(".parquet") else pd.read_csv(io.BytesIO(raw))
    df.columns = [str(c).strip() for c in df.columns]
    return _run(df, model)
