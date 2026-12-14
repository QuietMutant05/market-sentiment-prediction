"""Train and evaluate all models on the StockNet chronological split.

train: 2014-01-01 .. 2015-08-01 | validation: 2015-08-01 .. 2015-10-01 | test: 2015-10-01 .. 2016-01-01
(the split used in the StockNet paper, so numbers are comparable to published results).
Model choices are made on validation; test is scored once at the end.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ensure_dataset, load_prices, load_tweets
from .evaluation import classification_report, long_short_backtest
from .features import MARKET_COLS, PRICE_COLS, TWEET_COLS, assign_info_day, join_tweets, price_features, tweet_features
from .sentiment import FinVader, filter_spam
from .seq_model import make_sequences, predict_gru, train_gru
from .text_model import daily_docs, text_scores

log = logging.getLogger(__name__)
SPLITS = {"train": ("2014-01-01", "2015-08-01"), "val": ("2015-08-01", "2015-10-01"), "test": ("2015-10-01", "2016-01-01")}


def build_dataset(cfg: dict, return_tweets: bool = False):
    root = ensure_dataset(cfg["data_dir"])
    px = load_prices(root)
    tw = load_tweets(root, Path(cfg["data_dir"]) / "tweets.parquet")
    n_raw = len(tw)
    tw = filter_spam(tw, cfg.get("max_cashtags", 4))
    log.info("tweets: %d raw, %d after spam/duplicate filtering", n_raw, len(tw))
    tw = pd.concat([tw.reset_index(drop=True), FinVader().score(tw["text"]).reset_index(drop=True)], axis=1)
    tw = assign_info_day(tw, px)
    feats = price_features(px)
    df = join_tweets(feats, tweet_features(tw))
    docs = daily_docs(tw, cfg.get("text_window", 2))
    df = df.merge(docs, on=["ticker", "date"], how="left")
    df = df[(df["next_date"] >= SPLITS["train"][0]) & (df["next_date"] < SPLITS["test"][1])].reset_index(drop=True)
    for name, (a, b) in SPLITS.items():
        df.loc[(df["next_date"] >= a) & (df["next_date"] < b), "split"] = name
    df.attrs["n_tweets_raw"], df.attrs["n_tweets_clean"] = n_raw, len(tw)
    return (df, tw) if return_tweets else df


def _lgbm(cfg, seed):
    p = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=200, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=4)
    p.update(cfg.get("lgbm", {}))
    return lgb.LGBMClassifier(**p)


def run(cfg: dict, out_dir: str | Path) -> dict:
    t0 = time.time()
    seed = cfg["seed"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, tw = build_dataset(cfg, return_tweets=True)
    df["text_prob"] = text_scores(df, (df["split"] == "train").to_numpy(), seed=seed)
    lab = df["label"] >= 0
    tr, va, te = (lab & (df["split"] == s) for s in ("train", "val", "test"))
    y = df["label"].to_numpy()
    # Market-wide columns take the same value for every stock on a day, so the model can only use them to time
    # the whole market. With ~40 validation days that is a few dozen effective samples: an easy way to overfit.
    # They are off by default and can be switched on to reproduce the first run (results/with_market_features).
    price_cols = PRICE_COLS if cfg.get("market_level_features", False) else [c for c in PRICE_COLS if c not in MARKET_COLS]
    feature_sets = {
        "price_only": price_cols,
        "tweets_only": TWEET_COLS + ["text_prob"],
        "price_plus_tweets": price_cols + TWEET_COLS + ["text_prob"],
    }

    preds: dict[str, np.ndarray] = {}
    base_rate = y[tr].mean()
    preds["majority_class"] = np.full(len(df), float(base_rate >= 0.5))
    preds["previous_day_direction"] = (df["ret_1"].to_numpy() > 0).astype(float)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    xp = df[price_cols].fillna(0).to_numpy()
    lr.fit(xp[tr], y[tr])
    preds["logreg_price"] = lr.predict_proba(xp)[:, 1]
    preds["text_tfidf_logreg"] = df["text_prob"].fillna(0.5).to_numpy()
    importances = {}
    for name, cols in feature_sets.items():
        m = _lgbm(cfg, seed)
        m.fit(df.loc[tr, cols], y[tr], eval_set=[(df.loc[va, cols], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        preds[f"lgbm_{name}"] = m.predict_proba(df[cols])[:, 1]
        importances[name] = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)

    cols = price_cols + TWEET_COLS + ["text_prob"]
    mu = df.loc[tr, cols].mean().to_numpy(np.float32)
    sd = df.loc[tr, cols].std().to_numpy(np.float32) + 1e-6
    seq = make_sequences(df.sort_values(["ticker", "date"]), cols, cfg.get("lookback", 5), mu, sd)
    order = df.sort_values(["ticker", "date"]).index.to_numpy()
    x = np.empty_like(seq)
    x[order] = seq
    gru = train_gru(x[tr.to_numpy()], y[tr], x[va.to_numpy()], y[va], seed=seed)
    preds["gru_price_plus_tweets"] = predict_gru(gru, x)

    dates = df["next_date"].to_numpy()
    results = {}
    for name, p in preds.items():
        results[name] = {s: classification_report(y[m], p[m], dates[m]) for s, m in (("val", va), ("test", te))}
    # Directional accuracy on *all* test days (no dropping of small moves) - what a trader actually faces.
    all_te = (df["split"] == "test") & df["next_ret"].notna()
    y_all = (df.loc[all_te, "next_ret"] > 0).astype(int).to_numpy()
    for name, p in preds.items():
        results[name]["test_all_days_accuracy"] = float(((p[all_te] >= 0.5).astype(int) == y_all).mean())

    best = max((k for k in preds if k.startswith(("lgbm", "gru", "logreg", "text"))), key=lambda k: results[k]["val"]["auc"])
    test_df = df[all_te]
    backtests = {k: long_short_backtest(test_df, preds[k][all_te.to_numpy()]) for k in
                 ["lgbm_price_only", "lgbm_tweets_only", "lgbm_price_plus_tweets", best]}

    summary = {
        "data": {"stocks": int(df["ticker"].nunique()), "rows": int(len(df)), "labeled_rows": int(lab.sum()),
                 "tweets_raw": int(df.attrs["n_tweets_raw"]), "tweets_after_filtering": int(df.attrs["n_tweets_clean"]),
                 "split_sizes_labeled": {s: int((lab & (df["split"] == s)).sum()) for s in SPLITS},
                 "share_of_rows_with_tweets": float(df["has_tweets"].mean())},
        "label_definition": "up if next-day return >= +0.55%, down if <= -0.5%, otherwise excluded (StockNet protocol)",
        "market_level_features": bool(cfg.get("market_level_features", False)),
        "selected_on_validation_auc": best,
        "results": results,
        "backtest_test_period": backtests,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    if cfg.get("export_demo", True):
        from .demo_export import export
        export(df, tw, preds, all_te, "lgbm_price_plus_tweets", out / "demo")
    pd.DataFrame(importances).to_csv(out / "feature_importance.csv")
    return summary
