"""电力负荷预测与异常检测的 FastAPI 接口层。

接口：
    GET  /health   健康检查，返回 {"status": "ok"}。
    GET  /metrics  返回训练指标（artifacts/model.json）；文件不存在时
                   先触发一次训练再返回。指标基于合成数据，见 README。
    POST /predict  传单行特征返回预测负荷（MW）；附带 actual_mw 时
                   同时返回残差与异常判定（|残差| > 训练期 MAD 阈值）。

启动：uvicorn app.main:app --port 8000（在项目根目录下运行）。
核心逻辑（数据生成、特征、训练、预测）在 app/core.py，本文件只做
请求校验与响应组装。
"""

import json
import os

from fastapi import FastAPI
from pydantic import BaseModel

from .core import MODEL, MODEL_PKL, predict_one, train

app = FastAPI(title="Power Load Forecast & Anomaly Detection")


class PredictIn(BaseModel):
    """POST /predict 入参：与 app.core.FEATS 一一对应的单行特征。

    hour/dow/month 为 sin-cos 周期编码；temp_hot/temp_cold 为温度冷热
    阈值项；lag_*/roll*_mean 为历史负荷滞后与滚动均值（构造方式见
    core.features，调用方须保证只用预测时刻之前的数据，避免泄漏）。
    actual_mw 可选：提供实际负荷时接口额外返回残差与异常判定。
    """

    hour_sin: float; hour_cos: float; dow_sin: float; dow_cos: float
    month_sin: float; month_cos: float; is_weekend: int; is_holiday: int
    temp_c: float; temp_hot: float; temp_cold: float
    lag_1: float; lag_24: float; lag_168: float
    roll24_mean: float; roll168_mean: float
    actual_mw: float | None = None


def _ensure_trained():
    """确保模型与指标文件存在；缺任一时先训练（首次调用会稍慢）。"""
    if not (os.path.exists(MODEL) and os.path.exists(MODEL_PKL)):
        return train()
    return None


@app.get("/health")
def health():
    """健康检查：服务进程存活即返回 ok，不检查模型文件。"""
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    """返回最近一次训练的指标（基线/Ridge/HGB 的 MAPE、RMSE 与异常检测
    召回率/精确率等）；尚未训练时先训练再返回。数据为合成数据，指标
    仅验证管线正确性，不代表真实电网精度。"""
    trained = _ensure_trained()
    if trained is not None:
        return trained
    with open(MODEL) as f:
        return json.load(f)


@app.post("/predict")
def predict(inp: PredictIn):
    """单步负荷预测。返回 predicted_mw；带 actual_mw 时另返回
    residual_mw（实际 - 预测）与 is_anomaly（|残差| 超过训练期
    4σ MAD 阈值时为 true）。"""
    trained = _ensure_trained()
    pred = predict_one(inp.model_dump())
    out = {"predicted_mw": round(pred, 1)}
    if inp.actual_mw is not None:
        if trained is not None:
            m = trained
        else:
            with open(MODEL) as f:
                m = json.load(f)
        resid = inp.actual_mw - pred
        out.update({"residual_mw": round(resid, 1),
                    "is_anomaly": bool(abs(resid) > m["anomaly"]["threshold_mw"])})
    return out
