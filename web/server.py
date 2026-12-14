"""Web demo: a macOS-style dashboard for the market sentiment project.

Run locally:   uvicorn web.server:app --port 7860      (from the repo root)
Hugging Face:  the Dockerfile in the repo root starts this on port 7860.

Everything shown comes from results/metrics.json and results/demo/, written by
`make train`. The only live model is the finance-aware sentiment scorer.
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from msp.sentiment import FinVader, clean_text  # noqa: E402

RESULTS = ROOT / "results"
DEMO = RESULTS / "demo"
STATIC = Path(__file__).resolve().parent / "static"

MODEL_NAMES = {
    "majority_class": "Always predict “up”",
    "previous_day_direction": "Repeat yesterday",
    "logreg_price": "Logistic regression, price",
    "text_tfidf_logreg": "Tweet text model alone",
    "lgbm_price_only": "LightGBM, price only",
    "lgbm_tweets_only": "LightGBM, tweets only",
    "lgbm_price_plus_tweets": "LightGBM, price + tweets",
    "gru_price_plus_tweets": "GRU, price + tweets",
}
FEATURE_NAMES = {
    "ret_1": "Yesterday's return", "ret_2": "2-day return", "ret_3": "3-day return", "ret_4": "4-day return",
    "ret_5": "5-day return", "mom_10": "10-day momentum", "mom_20": "20-day momentum", "vol_10": "10-day volatility",
    "vol_20": "20-day volatility", "volume_z": "Unusual trading volume", "rsi_14": "RSI (14 days)",
    "ma20_gap": "Distance from 20-day average", "range": "Day's high-low range", "rel_ret_1": "Return vs market",
    "log_tweets": "Tweets today", "log_tweets_5d": "Tweets over 5 days", "attention_z": "Attention spike",
    "n_users": "Distinct tweeters", "sent_mean": "Average tweet mood", "sent_wmean": "Follower-weighted mood",
    "pos_share": "Share of positive tweets", "neg_share": "Share of negative tweets", "bull": "Bullish words",
    "bear": "Bearish words", "bull_bear": "Bullish minus bearish", "rt_share": "Retweet share",
    "sent_5d": "5-day tweet mood", "bull_bear_5d": "5-day bullish minus bearish", "sent_change": "Mood change vs 5 days",
    "text_prob": "Tweet text model score", "has_tweets": "Any tweets today",
}
TWEET_FEATURES = {"log_tweets", "log_tweets_5d", "attention_z", "n_users", "sent_mean", "sent_wmean", "pos_share",
                  "neg_share", "bull", "bear", "bull_bear", "rt_share", "sent_5d", "bull_bear_5d", "sent_change",
                  "text_prob", "has_tweets"}

app = FastAPI(title="Market sentiment predictor", docs_url="/api/docs", redoc_url=None)
_fv = FinVader()
_WORD = re.compile(r"[A-Za-z']+|[^A-Za-z']+")


@lru_cache(maxsize=1)
def metrics() -> dict:
    return json.loads((RESULTS / "metrics.json").read_text())


@lru_cache(maxsize=1)
def predictions() -> pd.DataFrame:
    return pd.read_csv(DEMO / "test_predictions.csv")


@lru_cache(maxsize=1)
def tweets() -> dict:
    return json.loads((DEMO / "tweets_sample.json").read_text())


@lru_cache(maxsize=1)
def summary() -> dict:
    m = metrics()
    res = m["results"]
    models = []
    for key, name in MODEL_NAMES.items():
        t = res[key]["test"]
        models.append({"key": key, "name": name, "accuracy": t["accuracy"], "ci": t["accuracy_95ci"],
                       "mcc": t["mcc"], "auc": t["auc"], "selected": key == m["selected_on_validation_auc"]})
    p = predictions()
    lab = p[p["label"] >= 0].copy()
    lab["conf"] = (lab["p_selected"] - 0.5).abs()
    lab["hit"] = ((lab["p_selected"] >= 0.5).astype(int) == lab["label"]).astype(int)
    top = lab.nlargest(max(1, len(lab) // 10), "conf")
    imp = pd.read_csv(RESULTS / "feature_importance.csv", index_col=0)["price_plus_tweets"].dropna()
    imp = (imp / imp.sum()).sort_values(ascending=False)
    feats = [{"key": k, "name": FEATURE_NAMES.get(k, k), "share": float(v), "tweet": k in TWEET_FEATURES}
             for k, v in imp.head(10).items()]
    tweet_share = float(imp[[k for k in imp.index if k in TWEET_FEATURES]].sum())
    bt = m["backtest_test_period"]
    return {
        "data": m["data"],
        "selected": m["selected_on_validation_auc"],
        "models": models,
        "published": {"name": "StockNet paper (Xu & Cohen, 2018)", "accuracy": 0.582, "mcc": 0.081},
        "confident": {"top_share": 0.1, "n": int(len(top)), "accuracy": float(top["hit"].mean()),
                      "all_accuracy": float(lab["hit"].mean()), "n_all": int(len(lab))},
        "features": feats,
        "tweet_feature_share": tweet_share,
        "backtest": {k: {kk: bt[k][kk] for kk in ("days", "net_total_return", "gross_total_return", "gross_sharpe",
                                                    "net_sharpe", "benchmark_equal_weight_total_return")} for k in bt},
        "stocks": sorted(p["ticker"].unique().tolist()),
    }


@app.get("/api/summary")
def get_summary() -> dict:
    return summary()


@app.get("/api/backtest")
def get_backtest() -> dict:
    bt = pd.read_csv(DEMO / "backtest_daily.csv")
    out = {"dates": bt["date"].tolist()}
    for c in bt.columns[1:]:
        out[c] = ((1 + bt[c].fillna(0)).cumprod() - 1).round(5).tolist()
    return out


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


def _label(c: float) -> str:
    return "Bullish" if c >= 0.05 else "Bearish" if c <= -0.05 else "Neutral"


@app.post("/api/score")
def score(req: TextIn) -> dict:
    lines = [ln.strip() for ln in req.text.splitlines() if ln.strip()][:25]
    if not lines:
        raise HTTPException(400, "Type or paste some text first.")
    s = _fv.score(pd.Series(lines))
    items = []
    lex = _fv.sia.lexicon
    for line, c, b, r in zip(lines, s["compound"], s["bull"], s["bear"]):
        cleaned = clean_text(line)
        tokens = []
        for tok in _WORD.findall(cleaned):
            v = lex.get(tok.lower()) if tok[:1].isalpha() else None
            tokens.append([tok, None if v is None else round(float(v), 2)])
        items.append({"text": line, "compound": round(float(c), 3), "label": _label(float(c)),
                      "bullish_words": bool(b), "bearish_words": bool(r), "tokens": tokens})
    mean = float(np.mean([i["compound"] for i in items]))
    return {"items": items, "mean": round(mean, 3), "label": _label(mean)}


@app.get("/api/days")
def days(ticker: str = Query(..., max_length=8)) -> dict:
    p = predictions()
    g = p[p["ticker"] == ticker]
    if g.empty:
        raise HTTPException(404, "Unknown stock")
    rows = []
    for r in g.itertuples():
        rows.append({"date": r.date, "next_date": r.next_date, "p": round(r.p_selected, 4), "n_tweets": int(r.n_tweets),
                     "next_ret": None if pd.isna(r.next_ret) else round(r.next_ret, 5), "label": int(r.label)})
    return {"ticker": ticker, "days": rows}


@app.get("/api/day")
def day(ticker: str = Query(..., max_length=8), date: str = Query(..., max_length=10)) -> dict:
    p = predictions()
    g = p[(p["ticker"] == ticker) & (p["date"] == date)]
    if g.empty:
        raise HTTPException(404, "No prediction for that stock and day")
    r = g.iloc[0]
    def num(x, d=4):
        return None if pd.isna(x) else round(float(x), d)
    call = "up" if r["p_selected"] >= 0.5 else "down"
    actual = None if pd.isna(r["next_ret"]) else ("up" if r["next_ret"] > 0 else "down")
    return {
        "ticker": ticker, "date": date, "next_date": r["next_date"],
        "p_up": num(r["p_selected"]), "p_price_only": num(r["p_price_only"]), "p_tweets_only": num(r["p_tweets_only"]),
        "call": call, "next_ret": num(r["next_ret"], 5), "actual": actual,
        "counted_in_accuracy": bool(r["label"] >= 0), "correct": None if actual is None else call == actual,
        "features": {"n_tweets": int(r["n_tweets"]), "sent_mean": num(r["sent_mean"], 3),
                     "bull_bear_5d": num(r["bull_bear_5d"], 3), "attention_z": num(r["attention_z"], 2),
                     "ret_1": num(r["ret_1"], 4), "ret_5": num(r["ret_5"], 4)},
        "tweets": [{"text": t, "compound": c} for t, c in tweets().get(f"{ticker}|{date}", [])],
    }


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")
