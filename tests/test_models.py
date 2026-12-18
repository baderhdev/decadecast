from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from decadecast import models


def _panel(n=400):
    months = pd.period_range("1900-01", periods=n, freq="M")
    rng = np.random.default_rng(0)
    feats = pd.DataFrame(
        {name: rng.normal(size=n) for name in models.EQUITY_FEATURES}, index=months
    )
    feats["cape_yield"] = 0.05
    target = pd.Series(np.arange(n, dtype=float), index=months)
    return feats, target


def test_training_window_only_holds_realized_outcomes():
    feats, target = _panel()
    today = feats.index[300]
    _, outcome = models.training_window(feats, target, [], today, horizon=120)
    assert outcome.index.max() == today - 120


def test_mean_model_ignores_outcomes_not_yet_realized():
    feats, target = _panel()
    mean = models.equity_models()[0]
    forecasts = models.walk_forward(mean, feats, target, "1925-01", "1925-12", horizon=120)
    cutoff = pd.Period("1925-01", "M") - 120
    assert forecasts.to_numpy() == pytest.approx(target.loc[:cutoff].mean())


def test_formula_model_needs_no_history():
    feats, target = _panel()
    cape = models.equity_models()[1]
    out = cape.forecast(feats.iloc[:0], target.iloc[:0], feats.iloc[:3])
    assert out == pytest.approx(np.log1p(0.05))


@pytest.mark.parametrize("model", models.equity_models()[2:], ids=lambda m: m.name)
def test_fitted_models_produce_finite_forecasts(model):
    feats, target = _panel()
    out = models.walk_forward(model, feats, target, "1920-01", "1921-12", horizon=120)
    assert out.notna().all()
    assert np.isfinite(out).all()


def test_bond_formula_is_yield_less_past_inflation():
    feats = pd.DataFrame({"long_yield": [0.05], "inflation_10y": [0.03]})
    formula = models.bond_models()[1]
    out = formula.forecast(feats, pd.Series(dtype=float), feats)
    assert out[0] == pytest.approx(np.log(1.05) - np.log(1.03))
