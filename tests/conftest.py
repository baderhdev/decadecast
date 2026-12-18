from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """Thirty years of smooth, fully known monthly data in the parsed schema."""
    months = pd.period_range("1900-01", periods=360, freq="M", name="month")
    t = np.arange(len(months))
    return pd.DataFrame(
        {
            "price": 100 * 1.005**t,
            "dividend": 4 * 1.003**t,
            "earnings": 6 * 1.003**t,
            "cpi": 10 * 1.002**t,
            "long_yield": 0.04 + 0.01 * np.sin(t / 24),
        },
        index=months,
    )


@pytest.fixture
def csv_text() -> str:
    header = (
        "Date,SP500,Dividend,Earnings,Consumer Price Index,Long Interest Rate,"
        "Real Price,Real Dividend,Real Earnings,PE10\n"
    )
    rows = [
        "1871-01-01,4.44,0.26,0.4,12.46,5.32,1,1,1,\n",
        "1871-02-01,4.50,0.26,0.4,12.84,5.32,1,1,1,\n",
        "1871-03-01,4.61,,,13.03,5.33,1,,,\n",
    ]
    return header + "".join(rows)
