"""StockNet data (Xu & Cohen, ACL 2018): 88 US stocks, tweets and Yahoo Finance prices,
2014-01-01 to 2016-01-01. https://github.com/yumoxu/stocknet-dataset"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
REPO = "https://github.com/yumoxu/stocknet-dataset.git"


def ensure_dataset(data_dir: str | Path) -> Path:
    root = Path(data_dir) / "stocknet-dataset"
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        log.info("Cloning StockNet dataset (~650 MB)...")
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(root)], check=True)
    return root


def load_prices(root: Path) -> pd.DataFrame:
    frames = []
    for f in sorted((root / "price" / "raw").glob("*.csv")):
        df = pd.read_csv(f, parse_dates=["Date"])
        df["ticker"] = f.stem
        frames.append(df)
    px = pd.concat(frames, ignore_index=True).rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close",
                 "Adj Close": "adj_close", "Volume": "volume"})
    px = px.dropna(subset=["adj_close"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    return px


def load_tweets(root: Path, cache: Path | None = None) -> pd.DataFrame:
    """One row per raw tweet: ticker, created_at (UTC), text, user, followers, retweet flag."""
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for tdir in sorted((root / "tweet" / "raw").iterdir()):
        for day_file in tdir.iterdir():
            with open(day_file, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    t = json.loads(line)
                    user = t.get("user") or {}
                    rows.append((tdir.name, t["created_at"], t.get("text", ""), user.get("id_str"),
                                 user.get("followers_count", 0), "retweeted_status" in t or t.get("text", "").startswith("RT ")))
    tw = pd.DataFrame(rows, columns=["ticker", "created_at", "text", "user", "followers", "is_retweet"])
    tw["created_at"] = pd.to_datetime(tw["created_at"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    tw = tw.sort_values(["ticker", "created_at"]).reset_index(drop=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tw.to_parquet(cache)
    return tw
