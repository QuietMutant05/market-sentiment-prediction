"""Small API that scores finance text with the same sentiment model the pipeline uses.

Run:  uvicorn msp.api:app --app-dir src --port 8002
Try:  curl -X POST localhost:8002/sentiment -H 'content-type: application/json' \
           -d '{"texts": ["$AAPL breakout, buying calls", "downgraded to sell, ugly quarter"]}'
"""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .sentiment import FinVader

app = FastAPI(title="Market sentiment scorer")
_model = FinVader()


class Texts(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/sentiment")
def sentiment(req: Texts) -> dict:
    s = _model.score(pd.Series(req.texts))
    items = [{"text": t, "compound": round(float(c), 4), "bullish_words": bool(b), "bearish_words": bool(r)}
             for t, c, b, r in zip(req.texts, s["compound"], s["bull"], s["bear"])]
    return {"items": items, "mean_compound": round(float(s["compound"].mean()), 4)}
