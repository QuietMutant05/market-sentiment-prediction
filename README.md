# Stock Movement Prediction from Twitter Sentiment

Predict whether a stock will go **up or down tomorrow** from what people tweeted about it today, combined with its recent price history. Built on 120k real tweets about 88 US stocks, evaluated without look-ahead, with uncertainty estimates and a backtest that charges trading costs.

**Headline result (honest):** the best models reach **52.8% to 54.3% accuracy** on the held-out last quarter of 2015 (MCC up to 0.084). Published deep models on the same dataset and split report 58.2% accuracy and MCC 0.081 ([StockNet, Xu & Cohen, ACL 2018](https://aclanthology.org/P18-1183/)). The signal is real but small, and it does **not** survive trading costs, which is the normal finding for daily sentiment signals.

## Why this project

Sentiment-driven prediction is a classic quant/NLP interview topic, and it is full of traps: look-ahead bias, overlapping samples, cherry-picked periods, accuracy numbers without confidence intervals, and backtests without costs. This repo is built to show those traps handled correctly, not to claim an unrealistic accuracy.

## Data

[StockNet dataset](https://github.com/yumoxu/stocknet-dataset) (public): daily prices and **real tweets** for 88 large US stocks from 2014-01-01 to 2016-01-01.

| | |
|---|---|
| Stocks | 88 (87 with usable data) |
| Raw tweets | 119,844 |
| After spam and duplicate filtering | 84,848 |
| Labelled stock-days (train / val / test) | 20,346 / 2,555 / 3,720 |

The split matches the StockNet paper exactly (train before 2015-08-01, validation to 2015-10-01, test to 2016-01-01), and the test set has the same 3,720 samples, so results are directly comparable to the literature.

**Why not live Twitter/X?** The X API's search endpoints are paid. This repo uses real historical tweets instead, and the data loader is the only piece you would swap to plug in a live feed (X API, StockTwits, Reddit, or news headlines).

## Pipeline

```
tweets ──► clean (URLs, @mentions, cashtags) ──► drop spam (> 4 cashtags) and same-day duplicates
       ──► finance-aware VADER sentiment (lexicon extended with "bullish", "puts", "downgrade" ...)
       ──► assign each tweet to the first trading day whose close (20:00 UTC) comes after it (no look-ahead)
       ──► daily features per stock: tweet volume, attention spike (z-score vs 20 days), mean and
           follower-weighted sentiment, bullish-minus-bearish share, 5-day trailing versions
       ──► text model: TF-IDF + logistic regression on each stock's last 2 days of tweets,
           trained with forward-chaining folds so every score is out-of-sample

prices ──► returns over 1-5 days, momentum, volatility, volume z-score, RSI, distance from 20-day average

label  ──► next-day return ≥ +0.55% = up, ≤ −0.5% = down, small moves excluded (StockNet protocol)

models ──► baselines | LightGBM on price / tweets / both | GRU over the last 5 days of all features
```

Model selection uses **validation AUC only**. The test quarter is touched once, at the end.

## Results (test: Oct to Dec 2015, 3,720 stock-days)

| Model | Accuracy | 95% CI (day-block bootstrap) | MCC | AUC |
|---|---|---|---|---|
| Always predict "up" | 51.3% | 42.7 to 60.7% | 0.000 | 0.500 |
| Repeat yesterday's direction | 50.9% | 45.5 to 56.8% | 0.018 | 0.509 |
| Logistic regression, price features | 49.4% | 42.5 to 56.3% | −0.018 | 0.496 |
| TF-IDF text model alone | 49.9% | 43.2 to 56.8% | −0.033 | 0.516 |
| LightGBM, price only | 52.0% | 46.0 to 58.3% | 0.033 | 0.526 |
| LightGBM, tweets only | 52.7% | 48.6 to 57.0% | 0.047 | 0.537 |
| **LightGBM, price + tweets** (chosen on validation) | **52.8%** | 47.8 to 57.8% | 0.052 | 0.538 |
| GRU, price + tweets (5-day sequences) | 54.3% | 49.9 to 59.2% | 0.084 | 0.552 |
| *StockNet paper (reference)* | *58.2%* | | *0.081* | |

How to read this:

- **Tweets add signal.** Tweets-only beats price-only, and adding tweets to price improves every metric. The most useful tweet features are the 5-day bullish-minus-bearish share, 5-day tweet volume and attention spikes.
- **The GRU scores best on test but was not the validation pick.** Reporting it as the headline would be choosing the model on the test set, so it is listed, not claimed.
- **The confidence intervals mostly include 50%.** Same-day moves of different stocks are correlated, so the intervals resample whole days. A naive binomial test treats 3,720 rows as independent and gives p < 0.001, which overstates certainty. This repo reports both and trusts the bootstrap.
- **An honest mistake, kept on record.** The first run also used market-wide features (the average return of all stocks, the weekday). They are the same for every stock on a day, so the model learned to time the whole market from about 40 validation days, looked good on validation (AUC 0.599) and fell to 47.2% on test. Removing them fixed the overfit. The first run is saved in `results/with_market_features/`.

### Backtest (does it make money?)

Each day: buy the top 20% of stocks by predicted probability, short the bottom 20%, hold one day, pay 10 basis points per unit traded.

| Strategy (Oct to Dec 2015, 64 days) | Before costs | After costs |
|---|---|---|
| Tweets-only model | +2.8% (Sharpe 2.3) | −3.9% |
| Price + tweets model | +1.0% | −7.4% |
| Price-only model | +0.8% | −7.6% |
| Just holding all stocks equally | +5.6% | |

The tweet signal earns money before costs, but rebalancing every day costs more than it makes. This is the expected result for a daily sentiment signal on large, liquid stocks, and the reason real funds trade such signals slowly or combine many of them.

## Try it in the browser

A macOS-style dashboard (`web/`) lets anyone explore the project with no setup:

- **Live tweet mood:** paste any tweet or headline and see its finance-aware sentiment, with the words that moved the score highlighted.
- **Replay a real trading day:** pick a stock and a day from the test quarter to see that day's tweets, the model's call and what actually happened next.
- **Test accuracy, backtest and top signals:** the numbers in this README, drawn as interactive widgets.

```bash
make web       # http://localhost:7860
```

The same app runs as a free Hugging Face Docker Space: the `Dockerfile` installs only `requirements-web.txt` and serves on port 7860. Everything it shows comes from `results/`, written by `make train`.

## How to run

```bash
make install   # Python 3.10+, CPU is enough
make test      # 11 tests: no look-ahead in tweet timing, labels, sentiment, metrics, API, web demo
make train     # clones the StockNet dataset (~650 MB) into data/, runs everything (~3 min)
make serve     # sentiment API on http://localhost:8002
curl -X POST localhost:8002/sentiment -H 'content-type: application/json' \
     -d '{"texts": ["$AAPL breakout, buying calls", "downgraded to sell, ugly quarter"]}'
```

Set `market_level_features: true` in `configs/default.yaml` to reproduce the overfit first run.

## Repository map

| Path | What it gives you |
|---|---|
| `src/msp/data.py` | Downloads StockNet, loads prices and tweets |
| `src/msp/sentiment.py` | Tweet cleaning, spam filter, finance-aware VADER sentiment |
| `src/msp/features.py` | Price features, look-ahead-safe tweet timing, daily tweet features, labels |
| `src/msp/text_model.py` | TF-IDF text model with forward-chaining (out-of-sample) scores |
| `src/msp/seq_model.py` | GRU sequence model in PyTorch |
| `src/msp/evaluation.py` | Accuracy, MCC, AUC, day-block bootstrap intervals, long/short backtest with costs |
| `src/msp/experiment.py` | The full experiment end to end |
| `src/msp/api.py` | FastAPI sentiment scoring service |
| `src/msp/demo_export.py` | Writes the test-quarter predictions, sample tweets and daily backtest the web demo reads |
| `web/` | The web demo: FastAPI backend and a macOS-style widget dashboard |
| `results/demo/` | Data files for the web demo |
| `Dockerfile` | Runs the web demo on port 7860 (Hugging Face Spaces ready) |
| `configs/default.yaml` | All settings |
| `results/metrics.json` | Every number in this README |
| `results/feature_importance.csv` | Which features each LightGBM model used |
| `results/with_market_features/` | The first, overfit run, kept for comparison |
| `tests/` | Unit tests, run by GitHub Actions on every push |

## Next steps

- Replace VADER with a finance-tuned transformer (FinBERT) and compare on the same split.
- Add news headlines (for example GDELT) and Reddit as extra sources; test whether they add signal beyond tweets.
- Weekly instead of daily rebalancing, to see whether the edge survives lower trading costs.
- Rolling (walk-forward) retraining over 2014 to 2015 instead of one split, for a more stable estimate.

## License

MIT
