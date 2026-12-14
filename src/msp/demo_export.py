"""Write the small files the web demo reads: test-quarter predictions, a few tweets per
stock-day, and daily backtest returns. Everything comes from the same run as metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import long_short_backtest
from .sentiment import MENTION, URL


def export(df: pd.DataFrame, tw: pd.DataFrame, preds: dict[str, np.ndarray], test_mask: pd.Series,
           selected: str, out_dir: str | Path, tweets_per_day: int = 4) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    te = test_mask.to_numpy()
    cols = ["ticker", "date", "next_date", "next_ret", "label", "n_tweets", "sent_mean", "bull_bear_5d",
            "attention_z", "ret_1", "ret_5"]
    p = df.loc[te, cols].copy()
    p["p_selected"] = preds[selected][te]
    p["p_price_only"] = preds["lgbm_price_only"][te]
    p["p_tweets_only"] = preds["lgbm_tweets_only"][te]
    for c in ("date", "next_date"):
        p[c] = pd.to_datetime(p[c]).dt.strftime("%Y-%m-%d")
    p.round(5).to_csv(out / "test_predictions.csv", index=False)

    days = set(zip(p["ticker"], p["date"]))
    t = tw.assign(day=pd.to_datetime(tw["date"]).dt.strftime("%Y-%m-%d"))
    t = t[[k in days for k in zip(t["ticker"], t["day"])]].copy()
    # shown to people, so keep cashtags but drop links, @handles and the retweet prefix
    shown = t["text"].str.replace(URL, " ", regex=True).str.replace(MENTION, " ", regex=True)
    t["clean"] = shown.str.replace(r"^RT\s*:?", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    t = t[t["clean"].str.len() >= 15]
    t = t.sort_values("followers", ascending=False).groupby(["ticker", "day"]).head(tweets_per_day)
    rows = {}
    for (tk, d), g in t.groupby(["ticker", "day"]):
        rows[f"{tk}|{d}"] = [[s[:280], round(float(c), 3)] for s, c in zip(g["clean"], g["compound"])]
    (out / "tweets_sample.json").write_text(json.dumps(rows, separators=(",", ":")))

    frames = []
    for name in ("lgbm_price_plus_tweets", "lgbm_tweets_only", "lgbm_price_only"):
        r = long_short_backtest(df[test_mask], preds[name][te], return_daily=True)["daily"]
        frames.append(r.rename(columns={"net": f"{name}_net", "gross": f"{name}_gross"}))
    bt = pd.concat(frames, axis=1)
    bench = df[test_mask].groupby("next_date")["next_ret"].mean()
    bt["equal_weight_hold"] = bench.reindex(bt.index).to_numpy()
    bt.index = pd.to_datetime(bt.index).strftime("%Y-%m-%d")
    bt.round(6).to_csv(out / "backtest_daily.csv", index_label="date")
