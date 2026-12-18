from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from decadecast import evaluate


def test_oos_r2_reference_points():
    y = np.array([1.0, 2.0, 3.0])
    bench = np.full(3, 2.0)
    assert evaluate.oos_r2(y, y, bench) == 1.0
    assert evaluate.oos_r2(y, bench, bench) == 0.0
    assert evaluate.oos_r2(y, np.full(3, 5.0), bench) < 0


def test_block_indices_are_contiguous_runs():
    rng = np.random.default_rng(1)
    idx = evaluate.block_indices(100, 10, rng)
    assert len(idx) == 100
    assert idx.min() >= 0 and idx.max() < 100
    steps = np.diff(idx.reshape(10, 10), axis=1) % 100
    assert (steps == 1).all()


def test_expanding_percentile_does_not_look_ahead():
    values = pd.Series([1.0, 3.0, 2.0, 5.0])
    first = evaluate.expanding_percentile(values)
    changed = values.copy()
    changed.iloc[-1] = -100.0
    second = evaluate.expanding_percentile(changed)
    assert first.iloc[:3].equals(second.iloc[:3])
    assert first.iloc[0] == 0.5


def test_equity_weight_bounds_and_warmup():
    premium = pd.Series(np.linspace(-1, 1, 50))
    w = evaluate.equity_weight(premium, warmup=10)
    assert w.iloc[:10].to_numpy() == pytest.approx(0.6)
    assert w.between(0.4, 0.8).all()
    assert w.iloc[-1] > 0.79


def test_weight_is_applied_the_following_month():
    months = pd.period_range("2000-01", periods=3, freq="M")
    weight = pd.Series([1.0, 0.0, 0.0], index=months)
    rets = pd.DataFrame({"equity": [0.1, 0.2, 0.3], "bond": [0.0, 0.0, 0.0]}, index=months)
    out = evaluate.portfolio_returns(weight, rets)
    assert list(out.index) == list(months[1:])
    assert out.iloc[0] == pytest.approx(0.2)
    assert out.iloc[1] == pytest.approx(0.0)


def test_performance_drawdown():
    p = evaluate.performance(pd.Series([0.1, -0.5, 0.2]))
    assert p["max_drawdown"] == pytest.approx(-0.5)


def test_paired_difference_of_identical_series_is_zero():
    s = pd.Series(np.random.default_rng(2).normal(0.01, 0.04, 240))
    d = evaluate.paired_difference(s, s)
    assert d == {"difference": 0.0, "low": 0.0, "high": 0.0}


def test_score_runs_on_aligned_series():
    idx = pd.period_range("1950-01", periods=300, freq="M")
    rng = np.random.default_rng(3)
    y = pd.Series(rng.normal(size=300), index=idx)
    s = evaluate.score(y, y + rng.normal(scale=0.1, size=300), pd.Series(0.0, index=idx))
    assert s["oos_r2"] > 0.9
    assert s["oos_r2_low"] <= s["oos_r2"] <= s["oos_r2_high"]
