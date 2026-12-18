# 电力负荷预测与异常检测

小时级负荷预测 + 残差异常检测，FastAPI 接口化。

> ⚠️ **数据为合成数据**：公开负荷数据（UCI ElectricityLoadDiagrams、PJM hourly）下载失败，本项目使用合成数据并明确标注。下文所有指标基于合成数据，只用于验证管线正确性，**不代表真实电网精度**（合成数据的季节性比真实电网更规整，MAPE 会优于真实场景）。

## 架构

```mermaid
flowchart LR
    subgraph data["数据层"]
        GEN["core.generate()<br/>合成数据生成 seed=42<br/>注入异常 + 真值标签"]
        CSV[("data/load_hourly.csv<br/>17,520 点小时级序列")]
        GEN --> CSV
    end
    subgraph core["核心层 app/core.py"]
        FEAT["features()<br/>sin-cos 周期编码 / 温度阈值项<br/>lag 1·24·168 / 滚动均值（无泄漏）"]
        SPLIT["time_split()<br/>按时间顺序 80/20 划分"]
        TRAIN["train()<br/>Ridge vs HistGradientBoosting<br/>基线 lag_24 对比"]
        ANOM["异常检测<br/>HGB 残差 + MAD 稳健尺度<br/>阈值 4σ（仅由训练残差定）"]
        FEAT --> SPLIT --> TRAIN --> ANOM
    end
    subgraph art["产物 artifacts/"]
        PKL[("hgb.pkl<br/>HGB 模型")]
        JSON[("model.json<br/>指标")]
    end
    subgraph api["接口层 app/main.py (FastAPI)"]
        HEALTH["GET /health"]
        METRICS["GET /metrics"]
        PREDICT["POST /predict<br/>预测 + 可选残差/异常判定"]
        FORECAST["POST /forecast<br/>递归多步预测 1~72h"]
    end
    CSV --> FEAT
    TRAIN --> PKL
    ANOM --> JSON
    PKL --> PREDICT
    PKL --> FORECAST
    JSON --> METRICS
    JSON --> PREDICT
```

## 数据

合成数据：2024–2025 两年小时级序列（17,520 点），生成过程包含日/周/年季节性、温度非线性效应（高温制冷/低温取暖）、节假日效应与长期趋势；测试段注入尖峰、骤降、持续偏移三类异常并保留真值标签。换真实数据时只需替换 `data/load_hourly.csv`（列：timestamp, load_mw, temp_c, is_holiday, anomaly），但指标需重新评估。

## 方法

- 特征：小时/星期/月份的 sin-cos 编码、周末与节假日标记、温度及冷热阈值项、lag 1/24/168、24h 与 168h 滚动均值。滞后/滚动特征只用当前时刻之前的数据（滚动均值先 `shift(1)`），避免泄漏。
- 预测：Ridge 线性模型与 HistGradientBoosting 对比，基线为昨日同时刻（lag_24）。按时间顺序 80/20 划分（不打乱），训练集剔除异常点；MAPE/RMSE 只在测试段非异常点上统计。
- 异常检测：预测残差 + 稳健尺度估计（MAD）定阈值（4σ，σ 仅由训练残差估计），在带标签测试段上统计召回率与精确率。
- 多步预测：`forecast_recursive()` 递归策略——每步预测值回填进负荷序列作后续步的 lag/滚动特征，特征构造与 `features()` 同口径（有测试验证第一步与单步管线逐值一致）；未来温度可传入预报，缺省用昨日同时刻温度。模型 pickle 经带 mtime 失效的缓存加载，重新训练后无需重启进程。

## 结果（seed=42 实测）

训练集 13,881 行 / 测试集 3,471 行（特征构造丢弃首部 168 小时后划分）。

| 模型 | MAPE | RMSE |
|---|---|---|
| 基线 lag_24（昨日同时刻） | 6.87% | — |
| Ridge | 3.30% | 278 MW |
| HistGradientBoosting | **2.69%** | 224 MW |

| 异常检测（残差 + MAD，阈值 691 MW） | 数值 |
|---|---|
| 测试段异常点 | 89 |
| TP / FP / FN | 65 / 11 / 24 |
| 召回率 | **73.0%** |
| 精确率 | **85.5%** |

漏检主要来自幅度较小的注入异常，阈值降低可提高召回但误报上升。

注：合成数据的季节性比真实电网数据更规整，MAPE 会优于真实场景；指标用于验证管线正确性，不代表真实电网精度。

## 快速开始

```bash
# 1) 建虚拟环境并安装依赖（含 pytest / httpx 测试依赖）
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) 训练（生成 artifacts/hgb.pkl 与 artifacts/model.json，并打印指标）
python -c "from app.core import train; print(train())"

# 3) 跑测试（14 个：核心管线 / 特征无泄漏与时间划分 / API 接口 / 递归多步预测与模型缓存）
pytest tests -q

# 4) 启动 API
uvicorn app.main:app --port 8000
```

接口：`GET /health`、`GET /metrics`、`POST /predict`（传特征，附 actual_mw 时同时返回残差与异常判定）、`POST /forecast`（以数据文件末尾为历史递归预测未来 1~72 小时，可传 `future_temps`/`future_holidays`，缺省温度用昨日同时刻）。模型文件缺失时 `/metrics`、`/predict`、`/forecast` 会先自动训练一次。

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"hour_sin":0.259,"hour_cos":-0.966,"dow_sin":0.782,"dow_cos":0.623,"month_sin":0.5,"month_cos":0.866,"is_weekend":0,"is_holiday":0,"temp_c":22.0,"temp_hot":0.0,"temp_cold":0.0,"lag_1":8100.0,"lag_24":8000.0,"lag_168":7900.0,"roll24_mean":7600.0,"roll168_mean":7500.0}'

# 递归预测未来 24 小时（温度缺省用昨日同时刻）
curl -s -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" -d '{"horizon":24}'
```

## 运行示例

以下为 2026-12-17 在本地实际运行的**示例输出摘录**（命令与输出均来自真实运行，非截图；不同机器/依赖版本下数值可能有微小差异）。

训练：

```console
$ python -c "from app.core import train; print(train())"
{'data': 'synthetic (public download failed), hourly 2024-2025, anomalies injected with labels', 'train_rows': 13881, 'test_rows': 3471, 'baseline_lag24_mape_pct': 6.873, 'models': {'ridge': {'mape_pct': 3.304, 'rmse_mw': 278.3}, 'hgb': {'mape_pct': 2.688, 'rmse_mw': 223.5}}, 'anomaly': {'threshold_mw': 691.0, 'sigma_mw': 172.8, 'tp': 65, 'fp': 11, 'fn': 24, 'recall': 0.7303, 'precision': 0.8553, 'test_anomaly_points': 89}}
```

测试：

```console
$ pytest tests -q
..............                                                           [100%]
14 passed
```

API（`uvicorn app.main:app --port 8000` 启动后，用上文「快速开始」中的 curl 示例请求；第二条在同一特征上额外传 `"actual_mw":13000.0` 演示异常判定）：

```console
$ curl -s http://127.0.0.1:8000/health
{"status":"ok"}
$ curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{...上文示例特征...}'
{"predicted_mw":8081.5}
$ curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{...上文示例特征..., "actual_mw":13000.0}'
{"predicted_mw":8081.5,"residual_mw":4918.5,"is_anomaly":true}
```

## 项目结构

```
power-load/
├── app/
│   ├── core.py        # 数据生成、特征、训练、异常检测、单步/递归多步预测
│   └── main.py        # FastAPI 接口层（/health /metrics /predict /forecast）
├── data/
│   └── load_hourly.csv  # 合成数据（seed=42）
├── artifacts/
│   ├── hgb.pkl        # 训练产物：HGB 模型
│   └── model.json     # 训练产物：指标
├── tests/
│   ├── test_core.py       # 生成/特征/训练指标
│   ├── test_features.py   # 特征无泄漏、时间划分
│   ├── test_api.py        # /health /metrics /predict 异常判定
│   └── test_forecast.py   # 递归多步预测口径/回填/校验、模型缓存失效
├── requirements.txt
└── README.md
```

## 局限与下一步

- **合成数据**：季节性过于规整，指标优于真实场景；替换为真实公开数据（如 PJM/GEFCom）后需重估指标，异常标签在真实数据中通常也不可得，评估方式需改为人工标注或注入评估。
- 多步预测为递归策略，误差随步数累积（horizon 上限 72h）；直接多输出策略可作对比。未来温度缺省用昨日同时刻，真实场景应接天气预报。
- 异常检测为单点残差法，可扩展为时序上下文模型（如 Isolation Forest / 自编码器）对比。
- 模型经进程内缓存常驻内存（pickle 文件变化自动失效）；多进程部署时各进程各缓存一份，属预期行为。
