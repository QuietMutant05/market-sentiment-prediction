import numpy as np
import pandas as pd

from msp.features import DOWN, UP, assign_info_day, price_features


def test_target_is_next_day_return_and_features_are_past(prices):
    f = price_features(prices)
    g = f[f["ticker"] == "AAA"].reset_index(drop=True)
    a = prices[prices["ticker"] == "AAA"]["adj_close"].to_numpy()
    r = a[1:] / a[:-1] - 1
    # row t: ret_1 is today's return (known at close), next_ret is tomorrow's
    assert np.isclose(g.loc[5, "ret_1"], r[4])
    assert np.isclose(g.loc[5, "next_ret"], r[5])
    assert np.isclose(g.loc[5, "ret_2"], r[3])
    lab = g.loc[g["next_ret"].notna(), ["next_ret", "label"]]
    assert ((lab["label"] == 1) == (lab["next_ret"] >= UP)).all()
    assert ((lab["label"] == 0) == (lab["next_ret"] <= DOWN)).all()


def test_tweet_after_close_goes_to_next_trading_day(prices):
    day = pd.Timestamp("2015-01-05")  # a Monday
    tw = pd.DataFrame({
        "ticker": ["AAA", "AAA", "AAA"],
        "created_at": pd.to_datetime(["2015-01-05 15:00", "2015-01-05 20:30", "2015-01-03 12:00"], utc=True),
    })
    out = assign_info_day(tw, prices).sort_values("created_at")
    # Saturday tweet -> Monday; Monday 15:00 UTC (before close) -> Monday; 20:30 UTC (after close) -> Tuesday
    assert list(out["date"]) == [day, day, pd.Timestamp("2015-01-06")]
