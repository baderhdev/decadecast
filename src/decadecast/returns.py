"""Monthly real total returns and ten-year forward targets.

Equities: S&P Composite price change plus one twelfth of the annual dividend,
Shiller's own convention. Bonds: a ten-year bond bought at par at last month's
yield and sold a month later at this month's yield (Swinkels, 2019, "Treasury
bond return data starting in 1962", Data 4(3)). Both are deflated by CPI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 120  # months in the forecast horizon
BOND_MATURITY = 10.0  # years


def equity_total_return(price: pd.Series, dividend: pd.Series) -> pd.Series:
    """Monthly nominal total return. Missing trailing dividends carry the last value forward."""
    dividend = dividend.ffill()
    return (price + dividend / 12.0) / price.shift(1) - 1.0


def bond_total_return(yield_: pd.Series, maturity: float = BOND_MATURITY) -> pd.Series:
    """Monthly nominal return of a constant-maturity par bond rebought every month.

    The bond pays last month's yield as an annual coupon in semiannual parts.
    Its price this month is the annuity formula at this month's yield with one
    month less to run; the coupon accrues for one month.
    """
    previous = yield_.shift(1)
    discount = (1.0 + yield_ / 2.0) ** (-2.0 * (maturity - 1.0 / 12.0))
    price = (previous / yield_) * (1.0 - discount) + discount
    return previous / 12.0 + price - 1.0


def deflate(nominal: pd.Series, cpi: pd.Series) -> pd.Series:
    """Convert a monthly nominal return into a real return."""
    inflation = cpi / cpi.shift(1) - 1.0
    return (1.0 + nominal) / (1.0 + inflation) - 1.0


def forward_annualized(monthly: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Annualized log return over months t+1 .. t+horizon, stored at month t.

    The value at t is unknown until month t+horizon has passed, which is why
    every model only trains on months at least `horizon` months before the
    forecast date (see `models.walk_forward`).
    """
    log_return = np.log1p(monthly)
    future_sum = log_return[::-1].rolling(horizon).sum()[::-1].shift(-1)
    return future_sum * (12.0 / horizon)


def real_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Monthly real total returns for equities and bonds."""
    equity = equity_total_return(frame["price"], frame["dividend"])
    bond = bond_total_return(frame["long_yield"])
    return pd.DataFrame(
        {
            "equity": deflate(equity, frame["cpi"]),
            "bond": deflate(bond, frame["cpi"]),
        }
    )
