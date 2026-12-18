"""电力负荷预测 + 残差异常检测核心逻辑。

数据说明：公开负荷数据（UCI ElectricityLoadDiagrams、PJM hourly）下载失败，
本项目使用**合成数据**并明确标注。生成过程包含日/周/年季节性、温度非线性
效应、节假日效应与长期趋势，测试段注入尖峰、骤降、持续偏移三类异常并
保留真值标签。合成数据的季节性比真实电网数据更规整，指标只用于验证管线
正确性，不代表真实电网精度（局限见 README）。

管线概览：generate/load_data -> features（无泄漏的滞后/滚动特征）
-> time_split（按时间顺序 80/20）-> train（Ridge 与 HGB 对比 + MAD 阈值
异常检测）-> predict_one（单步预测）/ forecast_recursive（递归多步预测）。
"""

import json
import math
import os
import pickle
import threading

import numpy as np
import pandas as pd

# 项目根目录与关键文件路径（与运行时的当前工作目录无关）
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "load_hourly.csv")
MODEL = os.path.join(BASE, "artifacts", "model.json")
MODEL_PKL = os.path.join(BASE, "artifacts", "hgb.pkl")


def generate(seed=42, path=DATA):
    """生成合成小时级负荷数据（2024-2025 两年，共 17,520 点）。

    负荷由基荷 + 日内双峰 + 周末效应 + 年季节性 + 温度非线性效应
    （高温制冷 / 低温取暖）+ 长期趋势 - 节假日效应 + 噪声叠加而成。
    异常只注入在第 400 天之后（即测试段附近），共 60 段、每段 1-6 小时，
    分为尖峰（乘 1.08-1.35）、骤降（乘 0.7-0.9）、持续偏移（加 500-1600 MW）
    三类，``anomaly`` 列保留真值标签供异常检测评估。

    参数：
        seed: 随机种子，固定后数据与指标可复现（默认 42）。
        path: CSV 落盘路径；传 ``None`` 时只返回 DataFrame、不写文件
            （测试中用此避免覆盖项目数据文件、污染已报告的指标）。

    返回：列为 timestamp / load_mw / temp_c / is_holiday / anomaly 的 DataFrame。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=24 * 730, freq="h")
    t = np.arange(len(idx))
    hour, dow, doy = idx.hour.values, idx.day_of_week.values, idx.day_of_year.values
    # 温度：年周期 + 日周期 + 噪声
    temp = 18 + 10 * np.sin(2 * np.pi * (doy - 100) / 365) + 4 * np.sin(2 * np.pi * (hour - 14) / 24) + rng.normal(0, 2, len(idx))
    # 日内双峰（上午 11 点、晚间 20 点）与周末/年季节性
    daily = 1800 * np.exp(-((hour - 11) ** 2) / 18) + 2200 * np.exp(-((hour - 20) ** 2) / 12)
    weekly = np.where(dow >= 5, -900, 0)
    annual = 1200 * np.sin(2 * np.pi * (doy - 30) / 365)
    # 温度非线性效应：超过 26°C 制冷、低于 8°C 取暖，均为超线性增长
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
    if path is not None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
    return df


def load_data():
    """读取 ``data/load_hourly.csv``；文件不存在时用默认种子重新生成合成数据。

    换真实数据时只需替换该 CSV（列：timestamp, load_mw, temp_c, is_holiday,
    anomaly），其余管线不变，但指标需重新评估。
    """
    return pd.read_csv(DATA, parse_dates=["timestamp"]) if os.path.exists(DATA) else generate()


def features(df):
    """由原始序列构造模型特征，返回去掉首部不完整窗口后的 DataFrame。

    特征包括：小时/星期/月份的 sin-cos 周期编码、周末与节假日标记、
    温度及冷热阈值项（temp_hot / temp_cold）、lag 1/24/168、
    24h 与 168h 滚动均值。

    无泄漏约定：所有滞后/滚动特征都只用当前时刻**之前**的负荷
    （lag 用 shift，滚动均值先 shift(1) 再 rolling），当前及未来的
    load_mw 不进入特征。首部 168 小时因窗口不完整被 dropna 丢弃。
    """
    df = df.copy()
    ts = df["timestamp"]
    df["hour"], df["dow"], df["month"] = ts.dt.hour, ts.dt.day_of_week, ts.dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    # 周期变量用 sin-cos 编码，避免 23 点与 0 点在数值上相距最远的问题
    for col, period in [("hour", 24), ("dow", 7), ("month", 12)]:
        df[col + "_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[col + "_cos"] = np.cos(2 * np.pi * df[col] / period)
    df["temp_hot"] = np.maximum(df["temp_c"] - 26, 0)
    df["temp_cold"] = np.maximum(8 - df["temp_c"], 0)
    # 滞后特征：昨日/上周同时刻是负荷预测最强的先验
    for lag in (1, 24, 168):
        df[f"lag_{lag}"] = df["load_mw"].shift(lag)
    # 滚动均值先 shift(1)，确保不包含当前时刻负荷（防泄漏）
    df["roll24_mean"] = df["load_mw"].shift(1).rolling(24).mean()
    df["roll168_mean"] = df["load_mw"].shift(1).rolling(168).mean()
    return df.dropna().reset_index(drop=True)


# 模型输入特征列（顺序即训练/预测时的列顺序，API 入参须与之对应）
FEATS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
         "is_weekend", "is_holiday", "temp_c", "temp_hot", "temp_cold",
         "lag_1", "lag_24", "lag_168", "roll24_mean", "roll168_mean"]


def time_split(df, train_frac=0.8):
    """按时间顺序划分训练/测试集（不打乱，避免未来信息泄漏到训练集）。

    返回 (train_df, test_df)，且保证训练集最大时间戳 < 测试集最小时间戳。
    """
    split = int(len(df) * train_frac)
    return df.iloc[:split], df.iloc[split:]


def train():
    """训练预测模型与异常检测阈值，落盘 artifacts 并返回指标 dict。

    - 预测：Ridge 线性模型与 HistGradientBoosting 对比，基线为昨日同时刻
      （lag_24）。按时间顺序 80/20 划分；训练集剔除异常点，避免污染；
      MAPE/RMSE 只在测试段非异常点上统计。
    - 异常检测：HGB 预测残差 + 稳健尺度估计（MAD 换算的 sigma），
      阈值 = 4σ，σ 仅由训练残差估计；在带标签测试段上统计 TP/FP/FN
      与召回率/精确率。

    副作用：写入 ``artifacts/hgb.pkl``（HGB 模型）与 ``artifacts/model.json``
    （指标），供 API 的 /metrics 与 /predict 使用。
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    df = features(load_data())
    tr, te = time_split(df)
    # 训练集剔除异常点，避免污染
    tr_clean = tr[tr["anomaly"] == 0]
    models = {}
    for name, m in [("ridge", Ridge(alpha=10.0)),
                    ("hgb", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42))]:
        m.fit(tr_clean[FEATS], tr_clean["load_mw"])
        pred = m.predict(te[FEATS])
        # 预测精度只在非异常点上评估，异常点由异常检测指标单独衡量
        mask = te["anomaly"].values == 0
        mape = float(np.mean(np.abs(te["load_mw"].values[mask] - pred[mask]) / te["load_mw"].values[mask]) * 100)
        rmse = float(np.sqrt(np.mean((te["load_mw"].values[mask] - pred[mask]) ** 2)))
        models[name] = {"mape_pct": round(mape, 3), "rmse_mw": round(rmse, 1)}
    # 基线：昨日同时刻
    base_pred = te["lag_24"].values; mask = te["anomaly"].values == 0
    base_mape = float(np.mean(np.abs(te["load_mw"].values[mask] - base_pred[mask]) / te["load_mw"].values[mask]) * 100)
    # 异常检测：HGB 残差 + 稳健 z 分数，阈值由训练残差定（不看测试标签）
    hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_depth=6, random_state=42)
    hgb.fit(tr_clean[FEATS], tr_clean["load_mw"])
    tr_resid = tr_clean["load_mw"].values - hgb.predict(tr_clean[FEATS])
    # MAD 换算为近似标准差（1.4826 为正态一致性系数），对残差中的离群点稳健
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
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    with open(MODEL_PKL, "wb") as f:
        pickle.dump(hgb, f)
    with open(MODEL, "w") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


# 已加载模型的进程内缓存：键为 (路径, mtime_ns, 大小)，train() 重写
# pickle 后 mtime/大小变化会自动失效，无需重启进程。FastAPI 同步端点
# 在线程池中运行，故加载时加锁避免并发重复加载。
_model_cache = {}
_model_lock = threading.Lock()


def _load_model():
    """加载已训练的 HGB 模型（带 mtime 失效的缓存）。

    注意 pickle 只应加载本项目自己生成的可信文件（train() 的产物）。
    """
    st = os.stat(MODEL_PKL)
    key = (MODEL_PKL, st.st_mtime_ns, st.st_size)
    with _model_lock:
        if key not in _model_cache:
            with open(MODEL_PKL, "rb") as f:
                model = pickle.load(f)
            _model_cache.clear()
            _model_cache[key] = model
        return _model_cache[key]


def predict_one(row: dict):
    """用已训练的 HGB 模型对单行特征做单步预测，返回预测负荷（MW）。

    ``row`` 须包含 FEATS 中的全部特征（多余键忽略，缺键抛 KeyError）。
    模型文件由 train() 生成，经 _load_model() 缓存加载。
    """
    m = _load_model()
    x = pd.DataFrame([{k: row[k] for k in FEATS}])
    return float(m.predict(x)[0])


def _feature_row(ts, temp_c, is_holiday, loads):
    """为时刻 ``ts`` 构造一行与 features() 完全同口径的特征。

    ``loads`` 是 ``ts`` 之前按时间顺序的负荷序列（实际值与已预测值
    混合），至少 168 个：lag_1/24/168 分别取倒数第 1/24/168 个，
    roll24/roll168_mean 为最近 24/168 小时（不含当前时刻）均值，
    与 features() 中 shift 后 rolling 的定义一致。
    """
    row = {}
    for col, value, period in (("hour", ts.hour, 24),
                               ("dow", ts.day_of_week, 7),
                               ("month", ts.month, 12)):
        row[col + "_sin"] = math.sin(2 * math.pi * value / period)
        row[col + "_cos"] = math.cos(2 * math.pi * value / period)
    row["is_weekend"] = int(ts.day_of_week >= 5)
    row["is_holiday"] = int(is_holiday)
    row["temp_c"] = float(temp_c)
    row["temp_hot"] = max(float(temp_c) - 26, 0.0)
    row["temp_cold"] = max(8 - float(temp_c), 0.0)
    row["lag_1"] = loads[-1]
    row["lag_24"] = loads[-24]
    row["lag_168"] = loads[-168]
    row["roll24_mean"] = float(np.mean(loads[-24:]))
    row["roll168_mean"] = float(np.mean(loads[-168:]))
    return row


def forecast_recursive(history, horizon=24, future_temps=None,
                       future_holidays=None):
    """从 ``history`` 末尾起递归多步预测未来 ``horizon`` 小时负荷。

    每一步的预测值会回填进负荷序列，作为后续步的 lag/滚动特征
    （递归策略），因此误差会随步数累积，horizon 限定在 1~72。

    参数：
        history: 含 timestamp / load_mw / temp_c 列的 DataFrame，
            至少 168 行且末尾 168 小时须为连续小时序列（否则
            lag_168 等特征错位），load_mw 须为有限数值。
        horizon: 预测步数（小时），1~72。
        future_temps: 未来各步温度预报（长度须等于 horizon）；
            缺省时用昨日同时刻温度（超过 24 步后滚动复用）。
        future_holidays: 未来各步节假日标记 0/1（长度须等于
            horizon）；缺省为全 0。

    返回：[{"timestamp": Timestamp, "predicted_mw": float}, ...]，
    时间戳为 history 末尾之后连续的整点。预测值下限截断为 0
    （负荷物理上非负，截断值同时用于回填）。入参不合法抛 ValueError。
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) \
            or not 1 <= horizon <= 72:
        raise ValueError("horizon must be an int in 1..72")
    for name, seq in (("future_temps", future_temps),
                      ("future_holidays", future_holidays)):
        if seq is not None and len(seq) != horizon:
            raise ValueError(f"{name} length must equal horizon")
    if future_temps is not None and not all(
            math.isfinite(float(t)) for t in future_temps):
        raise ValueError("future_temps must be finite")
    if future_holidays is not None and not all(
            h in (0, 1) for h in future_holidays):
        raise ValueError("future_holidays must be 0/1")
    missing = {"timestamp", "load_mw", "temp_c"} - set(history.columns)
    if missing:
        raise ValueError(f"history missing columns: {sorted(missing)}")
    if len(history) < 168:
        raise ValueError("history needs at least 168 hourly rows")
    ts = pd.to_datetime(history["timestamp"])
    tail_ts = ts.iloc[-168:]
    if not (tail_ts.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("last 168 history timestamps must be consecutive hours")
    loads = [float(v) for v in history["load_mw"]]
    if not all(math.isfinite(v) for v in loads[-168:]):
        raise ValueError("history load_mw must be finite")
    hist_temps = [float(v) for v in history["temp_c"].iloc[-24:]]

    model = _load_model()
    out, temps_used = [], []
    start = ts.iloc[-1] + pd.Timedelta(hours=1)
    for i in range(horizon):
        step_ts = start + pd.Timedelta(hours=i)
        if future_temps is not None:
            temp = float(future_temps[i])
        elif i < 24:
            temp = hist_temps[i]  # 昨日同时刻温度
        else:
            temp = temps_used[i - 24]
        temps_used.append(temp)
        holiday = future_holidays[i] if future_holidays is not None else 0
        row = _feature_row(step_ts, temp, holiday, loads)
        pred = max(0.0, float(model.predict(
            pd.DataFrame([{k: row[k] for k in FEATS}]))[0]))
        loads.append(pred)  # 回填：后续步的 lag/滚动特征用预测值
        out.append({"timestamp": step_ts, "predicted_mw": pred})
    return out
