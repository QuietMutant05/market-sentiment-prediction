"""Tweet cleaning, spam filtering and finance-aware lexicon sentiment.

Generic VADER scores 'buying calls, very bullish' as neutral, so we extend its lexicon
with trader vocabulary (bullish/bearish, calls/puts, long/short, upgrade/downgrade...).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"@\w+")
CASHTAG = re.compile(r"\$[A-Za-z][A-Za-z.\-]{0,5}")

# Valence on VADER's -4..+4 scale.
FINANCE_LEXICON = {
    "bullish": 2.5, "bull": 1.5, "long": 1.0, "calls": 1.2, "call": 0.6, "buy": 1.5, "buying": 1.5, "bought": 1.0,
    "upgrade": 2.0, "upgraded": 2.0, "outperform": 2.0, "beat": 1.5, "beats": 1.5, "breakout": 2.0, "rally": 2.0,
    "rallies": 2.0, "surge": 2.0, "soar": 2.5, "soars": 2.5, "moon": 2.0, "uptrend": 1.5, "higher": 1.0, "gains": 1.5,
    "bearish": -2.5, "bear": -1.5, "short": -1.0, "shorting": -1.5, "puts": -1.2, "put": -0.6, "sell": -1.5,
    "selling": -1.5, "sold": -1.0, "downgrade": -2.0, "downgraded": -2.0, "underperform": -2.0, "miss": -1.5,
    "misses": -1.5, "breakdown": -2.0, "plunge": -2.5, "plunges": -2.5, "crash": -3.0, "dump": -2.0, "dumping": -2.0,
    "downtrend": -1.5, "lower": -1.0, "losses": -1.5, "lawsuit": -1.5, "recall": -1.5, "overvalued": -1.5,
}
BULL = {k for k, v in FINANCE_LEXICON.items() if v > 0}
BEAR = {k for k, v in FINANCE_LEXICON.items() if v < 0}
_WORD = re.compile(r"[a-z]+")


class FinVader:
    def __init__(self) -> None:
        self.sia = SentimentIntensityAnalyzer()
        self.sia.lexicon.update(FINANCE_LEXICON)

    def score(self, texts: pd.Series) -> pd.DataFrame:
        clean = texts.map(clean_text)
        comp = np.array([self.sia.polarity_scores(t)["compound"] for t in clean], dtype=np.float32)
        words = clean.str.lower().map(lambda s: set(_WORD.findall(s)))
        bull = words.map(lambda w: len(w & BULL) > 0).to_numpy()
        bear = words.map(lambda w: len(w & BEAR) > 0).to_numpy()
        return pd.DataFrame({"compound": comp, "bull": bull, "bear": bear}, index=texts.index)


def clean_text(text: str) -> str:
    text = URL.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = re.sub(r"^RT\s+:?", " ", text)
    return CASHTAG.sub(" ", text).strip()


def filter_spam(tw: pd.DataFrame, max_cashtags: int = 4) -> pd.DataFrame:
    """Drop cashtag-stuffed promo tweets and exact duplicates of the same text per ticker/day."""
    n_tags = tw["text"].str.count(CASHTAG.pattern)
    tw = tw[n_tags <= max_cashtags]
    key = tw["text"].map(clean_text).str.lower()
    day = tw["created_at"].dt.floor("D")
    return tw[~pd.DataFrame({"t": tw["ticker"], "d": day, "k": key}).duplicated()]
