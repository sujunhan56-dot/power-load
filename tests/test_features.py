"""特征无泄漏与时间划分测试。

时序预测最常见的错误是特征里混入当前/未来信息（泄漏），会让离线指标
虚高。这里用两种方式验证：滞后/滚动特征的数值只来自过去；以及篡改
未来负荷后，过去时刻的特征行不变。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.core import features, generate, time_split


def test_lag_and_rolling_use_only_past():
    df = generate(seed=3, path=None)
    f = features(df)
    # features 丢弃首部 168 行，取一行与原始序列按时间戳对齐核对
    row = f.iloc[100]
    pos = df.index[df["timestamp"] == row["timestamp"]][0]
    assert row["lag_1"] == df.loc[pos - 1, "load_mw"]
    assert row["lag_24"] == df.loc[pos - 24, "load_mw"]
    assert row["lag_168"] == df.loc[pos - 168, "load_mw"]
    # 滚动均值是过去 24 小时（不含当前时刻）的均值
    expected = df.loc[pos - 24:pos - 1, "load_mw"].mean()
    assert abs(row["roll24_mean"] - expected) < 1e-6


def test_future_mutation_does_not_change_past_features():
    df = generate(seed=3, path=None)
    base = features(df)
    mutated = df.copy()
    cutoff = 5000
    mutated.loc[cutoff:, "load_mw"] *= 3  # 篡改未来负荷
    after = features(mutated)
    cols = ["lag_1", "lag_24", "lag_168", "roll24_mean", "roll168_mean"]
    # cutoff 之前的特征行不应受未来篡改影响
    n = cutoff - 168  # features 已丢弃首部 168 行
    assert (base.iloc[:n][cols].values == after.iloc[:n][cols].values).all()


def test_time_split_is_chronological():
    f = features(generate(seed=3, path=None))
    tr, te = time_split(f)
    assert len(tr) == int(len(f) * 0.8)
    assert len(tr) + len(te) == len(f)
    # 训练集全部时间戳早于测试集，且各自保持时间顺序（未打乱）
    assert tr["timestamp"].max() < te["timestamp"].min()
    assert tr["timestamp"].is_monotonic_increasing
    assert te["timestamp"].is_monotonic_increasing
