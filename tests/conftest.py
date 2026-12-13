import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def prices() -> pd.DataFrame:
    dates = pd.bdate_range("2015-01-01", periods=40)
    rng = np.random.default_rng(0)
    rows = []
    for t in ["AAA", "BBB"]:
        close = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates)))
        for d, c in zip(dates, close):
            rows.append((t, d, c, c * 1.01, c * 0.99, c, c, 1e6))
    return pd.DataFrame(rows, columns=["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"])
