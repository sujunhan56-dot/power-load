"""递归多步预测与模型缓存测试。

重点验证：递归第一步与 features()+predict_one() 的单步口径完全一致
（特征对齐没错位）、后续步确实回填预测值、入参校验，以及模型缓存
在 pickle 文件变化后自动失效。
"""
import os
import shutil
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app.core as core
from app.core import features, forecast_recursive, load_data, predict_one, train


def _ensure_model():
    # 全新检出时 artifacts/hgb.pkl 不存在（被 .gitignore 排除），先训练
    if not os.path.exists(core.MODEL_PKL):
        train()


def test_first_step_matches_single_step_pipeline():
    _ensure_model()
    df = load_data()
    history, nxt = df.iloc[:-1], df.iloc[-1]
    out = forecast_recursive(history, horizon=1,
                             future_temps=[float(nxt["temp_c"])],
                             future_holidays=[int(nxt["is_holiday"])])
    # 独立口径：全量 features() 最后一行喂 predict_one()
    row = features(df).iloc[-1]
    assert out[0]["timestamp"] == nxt["timestamp"]
    assert abs(out[0]["predicted_mw"] - predict_one(row.to_dict())) < 1e-6


def test_recursive_horizon_timestamps_and_backfill():
    _ensure_model()
    df = load_data()
    out = forecast_recursive(df, horizon=48)
    assert len(out) == 48
    expected = pd.date_range(df["timestamp"].iloc[-1] + pd.Timedelta(hours=1),
                             periods=48, freq="h")
    assert [r["timestamp"] for r in out] == list(expected)
    assert all(r["predicted_mw"] > 0 for r in out)
    # 回填验证：手动用第一步预测值作 lag_1 构造第二步特征，
    # 结果应与递归第二步一致（温度缺省为昨日同时刻）
    loads = [float(v) for v in df["load_mw"]] + [out[0]["predicted_mw"]]
    row = core._feature_row(out[1]["timestamp"],
                            float(df["temp_c"].iloc[-23]), 0, loads)
    assert abs(predict_one(row) - out[1]["predicted_mw"]) < 1e-6


def test_forecast_input_validation():
    _ensure_model()
    df = load_data()
    with pytest.raises(ValueError):
        forecast_recursive(df, horizon=0)
    with pytest.raises(ValueError):
        forecast_recursive(df, horizon=73)
    with pytest.raises(ValueError):  # 温度长度与 horizon 不一致
        forecast_recursive(df, horizon=24, future_temps=[20.0] * 23)
    with pytest.raises(ValueError):  # 节假日标记只能 0/1
        forecast_recursive(df, horizon=2, future_holidays=[0, 2])
    with pytest.raises(ValueError):  # 历史不足 168 小时
        forecast_recursive(df.iloc[-100:], horizon=1)
    gapped = df.iloc[-200:].drop(df.index[-50])  # 末尾序列有缺口
    with pytest.raises(ValueError):
        forecast_recursive(gapped, horizon=1)


def test_forecast_api():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    r = client.post("/forecast", json={"horizon": 24})
    assert r.status_code == 200
    body = r.json()
    assert body["horizon"] == 24 and len(body["forecast"]) == 24
    assert body["temp_assumption"] == "same hour previous day"
    assert all(p["predicted_mw"] > 0 for p in body["forecast"])
    # horizon 越界与外生变量长度不一致都应 422，而不是 500
    assert client.post("/forecast", json={"horizon": 100}).status_code == 422
    bad = client.post("/forecast",
                      json={"horizon": 24, "future_temps": [20.0]})
    assert bad.status_code == 422


def test_model_cache_reloads_after_file_change(tmp_path, monkeypatch):
    _ensure_model()
    copy = tmp_path / "hgb.pkl"
    shutil.copy(core.MODEL_PKL, copy)
    monkeypatch.setattr(core, "MODEL_PKL", str(copy))
    core._model_cache.clear()
    first = core._load_model()
    assert core._load_model() is first  # 未变化时命中缓存
    st = os.stat(copy)
    os.utime(copy, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert core._load_model() is not first  # mtime 变化后重新加载
    core._model_cache.clear()
