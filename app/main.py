from fastapi import FastAPI
from pydantic import BaseModel
import json, os
from .core import FEATS, MODEL, predict_one, train

app = FastAPI(title="Power Load Forecast & Anomaly Detection")


class PredictIn(BaseModel):
    hour_sin: float; hour_cos: float; dow_sin: float; dow_cos: float
    month_sin: float; month_cos: float; is_weekend: int; is_holiday: int
    temp_c: float; temp_hot: float; temp_cold: float
    lag_1: float; lag_24: float; lag_168: float
    roll24_mean: float; roll168_mean: float
    actual_mw: float | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if not os.path.exists(MODEL):
        return train()
    return json.load(open(MODEL))


@app.post("/predict")
def predict(inp: PredictIn):
    pred = predict_one(inp.model_dump())
    out = {"predicted_mw": round(pred, 1)}
    if inp.actual_mw is not None:
        m = json.load(open(MODEL)) if os.path.exists(MODEL) else train()
        resid = inp.actual_mw - pred
        out.update({"residual_mw": round(resid, 1),
                    "is_anomaly": bool(abs(resid) > m["anomaly"]["threshold_mw"])})
    return out
