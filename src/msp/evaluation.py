"""Classification metrics with uncertainty, and a cost-aware long/short backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score


def classification_report(y: np.ndarray, p: np.ndarray, dates: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    pred = (p >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    out = {
        "n": int(len(y)), "accuracy": float(acc), "mcc": float(matthews_corrcoef(y, pred)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "p_value_vs_coinflip": float(binomtest(int((pred == y).sum()), len(y), 0.5, alternative="greater").pvalue),
    }
    # Day-block bootstrap: resample whole dates, because same-day moves are correlated across stocks.
    rng = np.random.default_rng(seed)
    uniq = np.unique(dates)
    by_day = {d: np.flatnonzero(dates == d) for d in uniq}
    accs = []
    for _ in range(n_boot):
        idx = np.concatenate([by_day[d] for d in rng.choice(uniq, len(uniq), replace=True)])
        accs.append((pred[idx] == y[idx]).mean())
    out["accuracy_95ci"] = [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]
    return out


def long_short_backtest(df: pd.DataFrame, prob: np.ndarray, quantile: float = 0.2, cost_bps: float = 10.0,
                        return_daily: bool = False) -> dict:
    """Each day: long the top `quantile` of stocks by P(up), short the bottom `quantile`,
    equal weight, held for one day. Costs are charged on actual turnover."""
    d = pd.DataFrame({"date": df["next_date"].to_numpy(), "ticker": df["ticker"].to_numpy(),
                      "ret": df["next_ret"].to_numpy(), "p": prob}).dropna()
    daily, prev_w = [], pd.Series(dtype=float)
    for date, g in d.groupby("date"):
        n = max(int(len(g) * quantile), 1)
        g = g.sort_values("p")
        w = pd.Series(0.0, index=g["ticker"])
        w[g["ticker"].iloc[-n:]] = 0.5 / n
        w[g["ticker"].iloc[:n]] = -0.5 / n
        gross = float((w.to_numpy() * g.set_index("ticker").loc[w.index, "ret"].to_numpy()).sum())
        turnover = float(w.subtract(prev_w, fill_value=0).abs().sum())
        daily.append((date, gross - turnover * cost_bps / 1e4, gross))
        prev_w = w
    r = pd.DataFrame(daily, columns=["date", "net", "gross"]).set_index("date")
    ann = np.sqrt(252)
    bench = d.groupby("date")["ret"].mean()
    out = {
        "days": int(len(r)),
        "net_total_return": float((1 + r["net"]).prod() - 1),
        "gross_total_return": float((1 + r["gross"]).prod() - 1),
        "net_sharpe": float(r["net"].mean() / (r["net"].std() + 1e-12) * ann),
        "gross_sharpe": float(r["gross"].mean() / (r["gross"].std() + 1e-12) * ann),
        "hit_rate_days": float((r["net"] > 0).mean()),
        "benchmark_equal_weight_total_return": float((1 + bench).prod() - 1),
    }
    if return_daily:
        out["daily"] = r
    return out
