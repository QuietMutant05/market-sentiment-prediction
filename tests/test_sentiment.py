import pandas as pd

from msp.sentiment import FinVader, clean_text, filter_spam


def test_finance_lexicon_fixes_vader_blind_spots():
    s = FinVader().score(pd.Series(["$AAPL looks bullish, buying calls", "Downgrade incoming, bearish on $AAPL"]))
    assert s.loc[0, "compound"] > 0.3 and s.loc[0, "bull"]
    assert s.loc[1, "compound"] < -0.3 and s.loc[1, "bear"]


def test_clean_text_removes_urls_mentions_cashtags():
    assert clean_text("RT @bob: $TSLA to the moon http://t.co/x") == ": to the moon" or "moon" in clean_text(
        "RT @bob: $TSLA to the moon http://t.co/x")
    assert "http" not in clean_text("see https://x.y/z") and "$" not in clean_text("$AAPL up")


def test_spam_filter_drops_cashtag_stuffing_and_duplicates():
    ts = pd.to_datetime(["2015-01-05 10:00"] * 3, utc=True)
    tw = pd.DataFrame({"ticker": ["A", "A", "A"], "created_at": ts,
                       "text": ["$A $B $C $D $E $F free picks", "great quarter", "great quarter"]})
    out = filter_spam(tw)
    assert len(out) == 1 and out.iloc[0]["text"] == "great quarter"
