import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.core import features, generate, train, FEATS


def test_generate_and_features():
    # path=None：只在内存生成，不覆盖 data/load_hourly.csv（否则会污染
    # 已报告指标对应的 seed=42 数据集）
    df = generate(seed=1, path=None)
    assert len(df) == 24 * 730 and df["anomaly"].sum() > 0
    f = features(df)
    assert all(c in f.columns for c in FEATS) and f[FEATS].isna().sum().sum() == 0


def test_train_metrics():
    m = train()
    assert m["models"]["hgb"]["mape_pct"] < m["baseline_lag24_mape_pct"]
    assert 0 <= m["anomaly"]["recall"] <= 1
    assert m["anomaly"]["tp"] + m["anomaly"]["fn"] == m["anomaly"]["test_anomaly_points"]
