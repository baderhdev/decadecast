"""Valuation and macro features, each known at the month it is dated.

Shiller fills in a month's earnings and dividends from quarterly reports that
come out after the month ends, and the CPI for a month is published the month
after. To avoid using a number before it was public, earnings and dividends are
lagged by `FUNDAMENTAL_LAG` months and inflation by `CPI_LAG` months. Prices
and yields are market data, known on the day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FUNDAMENTAL_LAG = 6
CPI_LAG = 1
CAPE_YEARS = 10

EQUITY_FEATURES = [
    "log_cape",
    "dividend_yield",
    "real_yield",
    "inflation_12m",
    "momentum_12m",
]


def _annualized_inflation(cpi: pd.Series, months: int) -> pd.Series:
    return (cpi / cpi.shift(months)) ** (12.0 / months) - 1.0


def build(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one row of features per month; early months are NaN until history exists."""
    price, cpi = frame["price"], frame["cpi"]
    real_price = price / cpi
    real_earnings = (frame["earnings"] / cpi).shift(FUNDAMENTAL_LAG)
    cape = real_price / real_earnings.rolling(12 * CAPE_YEARS).mean()
    dividend = frame["dividend"].shift(FUNDAMENTAL_LAG)

    known_cpi = cpi.shift(CPI_LAG)
    inflation_10y = _annualized_inflation(known_cpi, 120)
    long_yield = frame["long_yield"]

    return pd.DataFrame(
        {
            "cape": cape,
            "log_cape": np.log(cape),
            "cape_yield": 1.0 / cape,
            "dividend_yield": dividend / price,
            "long_yield": long_yield,
            "inflation_10y": inflation_10y,
            "real_yield": long_yield - inflation_10y,
            "inflation_12m": _annualized_inflation(known_cpi, 12),
            "momentum_12m": np.log(real_price / real_price.shift(12)),
        }
    )
