from __future__ import annotations

import numpy as np
import pytest

from decadecast import features


def test_cape_needs_ten_years_of_lagged_earnings(toy_frame):
    f = features.build(toy_frame)
    first = f["cape"].first_valid_index()
    assert first == toy_frame.index[0] + 120 - 1 + features.FUNDAMENTAL_LAG


def test_earnings_news_reaches_cape_only_after_the_lag(toy_frame):
    base = features.build(toy_frame)
    month = 200
    changed = toy_frame.copy()
    changed.iloc[month, changed.columns.get_loc("earnings")] *= 10
    after = features.build(changed)
    lag = features.FUNDAMENTAL_LAG
    assert np.allclose(
        base["cape"].iloc[: month + lag], after["cape"].iloc[: month + lag], equal_nan=True
    )
    assert after["cape"].iloc[month + lag] < base["cape"].iloc[month + lag]


def test_inflation_uses_last_months_cpi(toy_frame):
    base = features.build(toy_frame)
    changed = toy_frame.copy()
    changed.iloc[-1, changed.columns.get_loc("cpi")] *= 2
    after = features.build(changed)
    assert after["inflation_12m"].iloc[-1] == pytest.approx(base["inflation_12m"].iloc[-1])


def test_cape_yield_is_the_inverse(toy_frame):
    f = features.build(toy_frame).dropna()
    assert (f["cape_yield"] * f["cape"]).to_numpy() == pytest.approx(1.0)
