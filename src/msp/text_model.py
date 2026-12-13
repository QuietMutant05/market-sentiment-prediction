"""Supervised text signal: TF-IDF over a window of a stock's tweets -> logistic regression.

Train-period predictions are produced with *forward-chaining* folds (each block is scored
by a model fit only on earlier blocks), so the downstream model never sees a text score
that was fit on its own future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .sentiment import clean_text


def daily_docs(tw: pd.DataFrame, window: int = 2) -> pd.DataFrame:
    """Concatenated tweet text per (ticker, info day), plus the previous window-1 days."""
    tw = tw.assign(clean=tw["text"].map(clean_text).str.lower())
    docs = tw.groupby(["ticker", "date"])["clean"].apply(" ".join).reset_index(name="doc")
    docs = docs.sort_values(["ticker", "date"])
    joined = docs["doc"].copy()
    for k in range(1, window):
        joined = joined + " " + docs.groupby("ticker")["doc"].shift(k).fillna("")
    docs["doc"] = joined.str.strip()
    return docs


def _model(seed: int):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True),
        LogisticRegression(C=0.5, max_iter=2000, random_state=seed),
    )


def text_scores(df: pd.DataFrame, train_mask: np.ndarray, n_blocks: int = 5, seed: int = 42) -> np.ndarray:
    """df needs columns doc, label (0/1, -1 = unlabeled), next_date. Returns P(up) per row."""
    out = np.full(len(df), np.nan)
    has_doc = df["doc"].fillna("").str.len().to_numpy() > 0
    labeled = (df["label"] >= 0).to_numpy()
    tr_idx = np.flatnonzero(train_mask & has_doc)
    order = tr_idx[np.argsort(df["next_date"].to_numpy()[tr_idx], kind="stable")]
    blocks = np.array_split(order, n_blocks)
    for k in range(1, n_blocks):
        fit = np.concatenate(blocks[:k])
        fit = fit[labeled[fit]]
        m = _model(seed).fit(df["doc"].to_numpy()[fit], df["label"].to_numpy()[fit])
        out[blocks[k]] = m.predict_proba(df["doc"].to_numpy()[blocks[k]])[:, 1]
    fit = tr_idx[labeled[tr_idx]]
    m = _model(seed).fit(df["doc"].to_numpy()[fit], df["label"].to_numpy()[fit])
    rest = np.flatnonzero(~train_mask & has_doc)
    out[rest] = m.predict_proba(df["doc"].to_numpy()[rest])[:, 1]
    return out
