"""The web demo serves real results and scores text live."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.server import app  # noqa: E402

c = TestClient(app)


def test_page_and_summary():
    assert "Can tweets predict" in c.get("/").text
    s = c.get("/api/summary").json()
    sel = next(m for m in s["models"] if m["selected"])
    assert sel["key"] == "lgbm_price_plus_tweets" and abs(sel["accuracy"] - 0.528) < 0.001
    assert s["data"]["split_sizes_labeled"]["test"] == 3720 and len(s["stocks"]) == 87


def test_live_scoring_and_word_highlights():
    r = c.post("/api/score", json={"text": "$AAPL breakout, buying calls\nanalyst downgraded it, buying puts"}).json()
    bull, bear = r["items"]
    assert bull["label"] == "Bullish" and bear["label"] == "Bearish"
    assert any(v and v > 0 for _, v in bull["tokens"]) and any(v and v < 0 for _, v in bear["tokens"])
    assert c.post("/api/score", json={"text": ""}).status_code == 422


def test_replay_a_day_matches_backtest_period():
    days = c.get("/api/days", params={"ticker": "AAPL"}).json()["days"]
    assert days and all("2015-10-01" <= d["next_date"] < "2016-01-01" for d in days)
    d = c.get("/api/day", params={"ticker": "AAPL", "date": days[0]["date"]}).json()
    assert d["call"] in ("up", "down") and 0 <= d["p_up"] <= 1
    assert c.get("/api/day", params={"ticker": "NOPE", "date": "2015-10-01"}).status_code == 404
    bt = c.get("/api/backtest").json()
    assert len(bt["dates"]) == 64 and abs(bt["lgbm_tweets_only_gross"][-1] - 0.0277) < 0.001
