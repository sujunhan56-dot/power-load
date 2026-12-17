"""API 接口测试：/health、/metrics、/predict（含异常判定）。

用 FastAPI TestClient 在进程内调用，不起真实端口。模型文件缺失时
接口会自动训练（见 app.main._ensure_trained），因此全新检出也能跑。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# 一行量级合理的示例特征（工作日上午、温度适中、历史负荷约 8000 MW）
PAYLOAD = {
    "hour_sin": 0.259, "hour_cos": -0.966,   # 约 11 点
    "dow_sin": 0.782, "dow_cos": 0.623,      # 工作日
    "month_sin": 0.5, "month_cos": 0.866,
    "is_weekend": 0, "is_holiday": 0,
    "temp_c": 22.0, "temp_hot": 0.0, "temp_cold": 0.0,
    "lag_1": 8100.0, "lag_24": 8000.0, "lag_168": 7900.0,
    "roll24_mean": 7600.0, "roll168_mean": 7500.0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_metrics_structure_and_synthetic_label():
    r = client.get("/metrics")
    assert r.status_code == 200
    m = r.json()
    # 合成数据必须明确标注，不能冒充真实电网数据
    assert "synthetic" in m["data"]
    assert m["models"]["hgb"]["mape_pct"] < m["baseline_lag24_mape_pct"]
    assert 0 <= m["anomaly"]["recall"] <= 1
    assert 0 <= m["anomaly"]["precision"] <= 1
    assert m["train_rows"] > m["test_rows"] > 0


def test_predict_without_actual():
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_mw"] > 0
    # 未传 actual_mw 时不返回残差/异常判定
    assert "is_anomaly" not in body and "residual_mw" not in body


def test_predict_anomaly_judgement():
    pred = client.post("/predict", json=PAYLOAD).json()["predicted_mw"]
    # 实际值与预测一致 -> 残差约 0，不判异常
    ok = client.post("/predict", json={**PAYLOAD, "actual_mw": pred}).json()
    assert ok["is_anomaly"] is False
    assert abs(ok["residual_mw"]) < 1.0
    # 实际值高出预测 5000 MW（远超约 690 MW 阈值）-> 判异常
    bad = client.post(
        "/predict", json={**PAYLOAD, "actual_mw": pred + 5000}
    ).json()
    assert bad["is_anomaly"] is True
    assert abs(bad["residual_mw"] - 5000) < 1.0
