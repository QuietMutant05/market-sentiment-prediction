from fastapi.testclient import TestClient

from msp.api import app


def test_sentiment_endpoint_orders_bull_above_bear():
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/sentiment", json={"texts": ["$AAPL breakout, buying calls, very bullish", "downgraded, sell, plunge"]})
    a, b = r.json()["items"]
    assert a["compound"] > 0 > b["compound"] and a["bullish_words"] and b["bearish_words"]
