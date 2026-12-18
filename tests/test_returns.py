from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from decadecast import returns


def test_bond_return_is_the_coupon_when_the_yield_is_flat():
    y = pd.Series([0.05] * 4)
    r = returns.bond_total_return(y)
    assert np.isnan(r.iloc[0])
    assert r.iloc[1:].to_numpy() == pytest.approx(0.05 / 12)


def test_bond_loses_value_when_yields_rise():
    r = returns.bond_total_return(pd.Series([0.04, 0.05]))
    # Duration of a 10-year par bond is about 8, so a 1 point rise costs about 8%.
    assert -0.09 < r.iloc[1] < -0.06


def test_equity_return_adds_a_twelfth_of_the_dividend():
    price = pd.Series([100.0, 101.0])
    dividend = pd.Series([12.0, 12.0])
    r = returns.equity_total_return(price, dividend)
    assert r.iloc[1] == pytest.approx((101 + 1) / 100 - 1)


def test_missing_trailing_dividend_carries_forward():
    r = returns.equity_total_return(pd.Series([100.0, 100.0]), pd.Series([12.0, np.nan]))
    assert r.iloc[1] == pytest.approx(0.01)


def test_deflate():
    r = returns.deflate(pd.Series([np.nan, 0.03]), pd.Series([100.0, 101.0]))
    assert r.iloc[1] == pytest.approx(1.03 / 1.01 - 1)


def test_forward_window_starts_next_month():
    monthly = pd.Series(np.zeros(30))
    monthly.iloc[10] = 0.5
    fwd = returns.forward_annualized(monthly, horizon=12)
    # A forecast made at t covers months t+1..t+12, so month 10's return belongs to
    # the forecasts made at months 0..9 and never to the one made at month 10 itself.
    assert fwd.iloc[:10].to_numpy() == pytest.approx(np.log1p(0.5))
    assert fwd.iloc[10] == 0.0


def test_forward_is_nan_until_the_horizon_has_passed():
    fwd = returns.forward_annualized(pd.Series(np.full(30, 0.01)), horizon=12)
    assert fwd.iloc[17] == pytest.approx(np.log1p(0.01) * 12)
    assert fwd.iloc[18:].isna().all()
