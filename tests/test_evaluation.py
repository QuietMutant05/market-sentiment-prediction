import numpy as np
import pandas as pd

from msp.evaluation import classification_report, long_short_backtest


def test_perfect_classifier_metrics():
    y = np.array([0, 1, 0, 1, 1, 0] * 10)
    rep = classification_report(y, y.astype(float), np.repeat(np.arange(10), 6), n_boot=50)
    assert rep["accuracy"] == 1.0 and rep["mcc"] == 1.0 and rep["p_value_vs_coinflip"] < 1e-6


def test_backtest_with_oracle_is_profitable_and_costs_reduce_returns():
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.bdate_range("2015-10-01", periods=20):
        for t in range(10):
            rows.append((d, f"T{t}", rng.normal(0, 0.01)))
    df = pd.DataFrame(rows, columns=["next_date", "ticker", "next_ret"])
    oracle = df["next_ret"].to_numpy()
    res = long_short_backtest(df, oracle, cost_bps=10)
    assert res["net_total_return"] > 0
    assert res["gross_total_return"] > res["net_total_return"]
