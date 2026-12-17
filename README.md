# 电力负荷预测与异常检测

小时级负荷预测 + 残差异常检测，FastAPI 接口化。

## 数据

公开负荷数据（UCI ElectricityLoadDiagrams、PJM hourly）下载失败，本项目使用**合成数据**并明确标注：2024–2025 两年小时级序列（17,520 点），生成过程包含日/周/年季节性、温度非线性效应（高温制冷/低温取暖）、节假日效应与长期趋势；测试段注入尖峰、骤降、持续偏移三类异常并保留真值标签。换真实数据时只需替换 `data/load_hourly.csv`（列：timestamp, load_mw, temp_c, is_holiday, anomaly）。

## 方法

- 特征：小时/星期/月份的 sin-cos 编码、周末与节假日标记、温度及冷热阈值项、lag 1/24/168、24h 与 168h 滚动均值。
- 预测：Ridge 线性模型与 HistGradientBoosting 对比，基线为昨日同时刻（lag_24）。按时间顺序 80/20 划分，训练集剔除异常点。
- 异常检测：预测残差 + 稳健尺度估计（MAD）定阈值（4σ），在带标签测试段上统计召回率与精确率。

## 结果（seed=42 实测）

| 模型 | MAPE | RMSE |
|---|---|---|
| 基线 lag_24 | 6.87% | — |
| Ridge | 3.30% | 278 MW |
| HistGradientBoosting | **2.69%** | 224 MW |

异常检测：阈值 691 MW，测试段异常点 89 个，TP 65 / FP 11 / FN 24，**召回率 73.0%，精确率 85.5%**。漏检主要来自幅度较小的注入异常，阈值降低可提高召回但误报上升。

注：合成数据的季节性比真实电网数据更规整，MAPE 会优于真实场景；指标用于验证管线正确性，不代表真实电网精度。

## 运行

```bash
pip install -r requirements.txt
python -c "from app.core import train; print(train())"
uvicorn app.main:app --port 8000
pytest tests -q
```

接口：`GET /health`、`GET /metrics`、`POST /predict`（传特征，附 actual_mw 时同时返回残差与异常判定）。

## 局限与下一步

- 合成数据替换为真实公开数据（如 PJM/GEFCom）后需重估指标。
- 当前为单步预测；多步（未来 24h）需递归或直接多输出策略。
- 异常检测为单点残差法，可扩展为时序上下文模型（如 Isolation Forest / 自编码器）对比。
