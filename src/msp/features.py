"""Leakage-safe feature construction.

Row = (ticker, info day p). Everything in a row is observable at the US market close of
trading day p; the target is the close-to-close move of the *next* trading day d.
Tweets are assigned to the first trading day whose close comes after the tweet, using a
conservative 20:00 UTC close (16:00 EDT; one hour early in winter), so no tweet posted
after the decision time can leak into a prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLOSE_UTC_HOUR = 20
UP, DOWN = 0.0055, -0.005  # StockNet thresholds; moves in between are dropped for classification


def _rsi(r: pd.Series, n: int = 14) -> pd.Series:
    gain = r.clip(lower=0).rolling(n).mean()
    loss = (-r.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-12))


def price_features(px: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, g in px.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        a = g["adj_close"]
        r = a.pct_change()
        f = pd.DataFrame({"ticker": g["ticker"], "date": g["date"]})
        for k in range(1, 6):
            f[f"ret_{k}"] = r.shift(k - 1)
        f["mom_10"] = a / a.shift(10) - 1
        f["mom_20"] = a / a.shift(20) - 1
        f["vol_10"] = r.rolling(10).std()
        f["vol_20"] = r.rolling(20).std()
        lv = np.log1p(g["volume"].astype(float))
        f["volume_z"] = (lv - lv.rolling(20).mean()) / (lv.rolling(20).std() + 1e-9)
        f["rsi_14"] = _rsi(r)
        f["ma20_gap"] = a / a.rolling(20).mean() - 1
        f["range"] = (g["high"] - g["low"]) / g["close"]
        f["next_ret"] = r.shift(-1)  # target: move of the next trading day
        f["next_date"] = g["date"].shift(-1)
        out.append(f)
    feats = pd.concat(out, ignore_index=True)
    mkt = feats.groupby("date")[["ret_1", "mom_10"]].mean().add_prefix("mkt_")
    feats = feats.join(mkt, on="date")
    feats["rel_ret_1"] = feats["ret_1"] - feats["mkt_ret_1"]
    feats["dow_next"] = feats["next_date"].dt.dayofweek
    feats["label"] = np.where(feats["next_ret"] >= UP, 1, np.where(feats["next_ret"] <= DOWN, 0, -1))
    feats.loc[feats["next_ret"].isna(), "label"] = -1
    return feats


def assign_info_day(tweets: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Attach to each tweet the trading day p (per ticker) at whose close it is first known."""
    parts = []
    for t, g in tweets.groupby("ticker", sort=False):
        days = px.loc[px["ticker"] == t, "date"].sort_values().to_numpy()
        if len(days) == 0:
            continue
        # Compare as int64 nanoseconds (pandas may store datetimes at us resolution).
        closes = (pd.DatetimeIndex(days) + pd.Timedelta(hours=CLOSE_UTC_HOUR)).to_numpy().astype("datetime64[ns]").astype(np.int64)
        when = g["created_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64)
        idx = np.searchsorted(closes, when, side="right")
        ok = idx < len(days)
        g = g[ok].assign(date=days[idx[ok]])
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def tweet_features(tw: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Daily tweet aggregates per (ticker, info day) plus trailing-window versions."""
    tw = tw.assign(w=np.log1p(tw["followers"].fillna(0).astype(float)) + 1.0,
                   pos=(tw["compound"] > 0.05).astype(float), neg=(tw["compound"] < -0.05).astype(float))
    tw["wcomp"] = tw["w"] * tw["compound"]
    daily = tw.groupby(["ticker", "date"]).agg(
        n_tweets=("compound", "size"), n_users=("user", "nunique"), sent_mean=("compound", "mean"),
        pos_share=("pos", "mean"), neg_share=("neg", "mean"), bull=("bull", "mean"), bear=("bear", "mean"),
        rt_share=("is_retweet", "mean"), wcomp=("wcomp", "sum"), w=("w", "sum"),
    ).reset_index()
    daily["sent_wmean"] = daily["wcomp"] / daily["w"]
    daily["bull_bear"] = (daily["bull"] - daily["bear"])
    return daily.drop(columns=["wcomp", "w"])


def join_tweets(feats: pd.DataFrame, daily: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Left-join daily tweet aggregates onto trading days and add trailing-window features."""
    df = feats.merge(daily, on=["ticker", "date"], how="left")
    df["n_tweets"] = df["n_tweets"].fillna(0)
    df["has_tweets"] = (df["n_tweets"] > 0).astype(int)
    g = df.groupby("ticker", sort=False)
    df["log_tweets"] = np.log1p(df["n_tweets"])
    roll_n = g["n_tweets"].transform(lambda s: s.rolling(window, min_periods=1).sum())
    df[f"log_tweets_{window}d"] = np.log1p(roll_n)
    mu = g["log_tweets"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    sd = g["log_tweets"].transform(lambda s: s.rolling(20, min_periods=5).std())
    df["attention_z"] = (df["log_tweets"] - mu) / (sd + 1e-6)
    # tweet-weighted trailing sentiment
    s = df["sent_mean"].fillna(0) * df["n_tweets"]
    df[f"sent_{window}d"] = s.groupby(df["ticker"]).transform(
        lambda x: x.rolling(window, min_periods=1).sum()) / roll_n.replace(0, np.nan)
    bb = df["bull_bear"].fillna(0) * df["n_tweets"]
    df[f"bull_bear_{window}d"] = bb.groupby(df["ticker"]).transform(lambda x: x.rolling(window, min_periods=1).sum()) / roll_n.replace(0, np.nan)
    df["sent_change"] = df["sent_mean"] - df[f"sent_{window}d"]
    return df


PRICE_COLS = ["ret_1", "ret_2", "ret_3", "ret_4", "ret_5", "mom_10", "mom_20", "vol_10", "vol_20", "volume_z",
              "rsi_14", "ma20_gap", "range", "mkt_ret_1", "mkt_mom_10", "rel_ret_1", "dow_next"]
MARKET_COLS = ["mkt_ret_1", "mkt_mom_10", "dow_next"]
TWEET_COLS = ["log_tweets", "log_tweets_5d", "attention_z", "has_tweets", "n_users", "sent_mean", "sent_wmean",
              "pos_share", "neg_share", "bull", "bear", "bull_bear", "rt_share", "sent_5d", "bull_bear_5d", "sent_change"]
