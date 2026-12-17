"""电力负荷预测 + 异常检测核心逻辑。

数据说明：公开负荷数据下载失败，本项目使用合成数据（见 data/README 注记），
生成过程包含日/周/年季节性、温度效应、节假日效应与注入异常，异常有真值标签。
"""
import json, math, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "load_hourly.csv")
MODEL = os.path.join(BASE, "artifacts", "model.json")


def generate(seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=24 * 730, freq="h")
    t = np.arange(len(idx))
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values
    temp = 18 + 10 * np.sin(2 * np.pi * (doy - 100) / 365) + 4 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 2, len(idx))
    daily = 1800 * np.exp(-((hour - 11) ** 2) / 18) + 2200 * np.exp(-((hour - 20) ** 2) / 12)
    weekly = np.where(dow >= 5, -900, 0)
    annual = 1200 * np.sin(2 * np.pi * (doy - 30) / 365)
    temp_eff = 90 * np.maximum(temp - 26, 0) ** 1.3 + 70 * np.maximum(8 - temp, 0) ** 1.2
    trend = 0.35 * t / 24
    holiday = np.isin(idx.strftime("%m-%d"), ["01-01", "05-01", "10-01", "10-02", "10-03"])
    load = 6500 + daily + weekly + annual + temp_eff + trend - 1100 * holiday + rng.normal(0, 180, len(idx))
    # 注入异常：尖峰/骤降/持续偏移，保留真值
    anomaly = np.zeros(len(idx), dtype=int)
    starts = rng.choice(np.arange(24 * 400, len(idx) - 30), size=60, replace=False)
    for s in starts:
        kind = rng.integers(0, 3); dur = int(rng.integers(1, 7))
        if kind == 0: load[s:s+dur] *= rng.uniform(1.08, 1.35)
        elif kind == 1: load[s:s+dur] *= rng.uniform(0.7, 0.9)
        else: load[s:s+dur] += rng.uniform(500, 1600)
        anomaly[s:s+dur] = 1
    df = pd.DataFrame({"timestamp": idx, "load_mw": load.round(1),
                       "temp_c": temp.round(1), "is_holiday": holiday.astype(int),
                       "anomaly": anomaly})
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    df.to_csv(DATA, index=False)
    return df


def load_data():
    return pd.read_csv(DATA, parse_dates=["timestamp"]) if os.path.exists(DATA) else generate()


def features(df):
    df = df.copy()
    ts = df["timestamp"]
    df["hour"], df["dow"], df["month"] = ts.dt.hour, ts.dt.dayofweek, ts.dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    for col, period in [("hour", 24), ("dow", 7), ("month", 12)]:
        df[col + "_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[col + "_cos"] = np.cos(2 * np.pi * df[col] / period)
    df["temp_hot"] = np.maximum(df["temp_c"] - 26, 0)
    df["temp_cold"] = np.maximum(8 - df["temp_c"], 0)
    for lag in (1, 24, 168):
        df[f"lag_{lag}"] = df["load_mw"].shift(lag)
    df["roll24_mean"] = df["load_mw"].shift(1).rolling(24).mean()
    df["roll168_mean"] = df["load_mw"].shift(1).rolling(168).mean()
    return df.dropna().reset_index(drop=True)


FEATS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
         "is_weekend", "is_holiday", "temp_c", "temp_hot", "temp_cold",
         "lag_1", "lag_24", "lag_168", "roll24_mean", "roll168_mean"]


def train():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    df = features(load_data())
    split = int(len(df) * 0.8)
    tr, te = df.iloc[:split], df.iloc[split:]
    # 训练集剔除异常点，避免污染
    tr_clean = tr[tr["anomaly"] == 0]
    models = {}
    for name, m in [("ridge", Ridge(alpha=10.0)),
                    ("hgb", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42))]:
        m.fit(tr_clean[FEATS], tr_clean["load_mw"])
        pred = m.predict(te[FEATS])
        mask = te["anomaly"].values == 0
        mape = float(np.mean(np.abs(te["load_mw"].values[mask] - pred[mask]) / te["load_mw"].values[mask]) * 100)
        rmse = float(np.sqrt(np.mean((te["load_mw"].values[mask] - pred[mask]) ** 2)))
        models[name] = {"mape_pct": round(mape, 3), "rmse_mw": round(rmse, 1)}
    # 基线：昨日同时刻
    base_pred = te["lag_24"].values; mask = te["anomaly"].values == 0
    base_mape = float(np.mean(np.abs(te["load_mw"].values[mask] - base_pred[mask]) / te["load_mw"].values[mask]) * 100)
    # 异常检测：HGB 残差 + 稳健 z 分数，阈值由训练残差分位数定
    hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42)
    hgb.fit(tr_clean[FEATS], tr_clean["load_mw"])
    tr_resid = tr_clean["load_mw"].values - hgb.predict(tr_clean[FEATS])
    sigma = 1.4826 * np.median(np.abs(tr_resid - np.median(tr_resid)))
    threshold = float(4 * sigma)
    te_resid = te["load_mw"].values - hgb.predict(te[FEATS])
    flagged = np.abs(te_resid) > threshold
    truth = te["anomaly"].values.astype(bool)
    tp = int((flagged & truth).sum()); fp = int((flagged & ~truth).sum()); fn = int((~flagged & truth).sum())
    metrics = {"data": "synthetic (public download failed), hourly 2024-2025, anomalies injected with labels",
               "train_rows": int(len(tr)), "test_rows": int(len(te)),
               "baseline_lag24_mape_pct": round(base_mape, 3), "models": models,
               "anomaly": {"threshold_mw": round(threshold, 1), "sigma_mw": round(float(sigma), 1),
                           "tp": tp, "fp": fp, "fn": fn,
                           "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                           "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                           "test_anomaly_points": int(truth.sum())}}
    import pickle
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    with open(os.path.join(BASE, "artifacts", "hgb.pkl"), "wb") as f:
        pickle.dump(hgb, f)
    with open(MODEL, "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def predict_one(row: dict):
    import pickle
    with open(os.path.join(BASE, "artifacts", "hgb.pkl"), "rb") as f:
        m = pickle.load(f)
    x = pd.DataFrame([{k: row[k] for k in FEATS}])
    return float(m.predict(x)[0])
