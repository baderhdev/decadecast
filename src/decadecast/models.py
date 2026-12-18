"""Ten-year return forecasters and the walk-forward loop that tests them.

Every model predicts the annualized real log return over the next ten years.
None of them sees a target before it is fully realized: at month t a model may
only train on months s with s + HORIZON <= t.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import EQUITY_FEATURES
from .returns import HORIZON


@dataclass
class Forecaster:
    """A named model with the feature columns it uses.

    `kind` is "mean" (average of past outcomes), "formula" (no fitting: the
    value is computed straight from today's features), or "fit" (an sklearn
    estimator trained on past outcomes).
    """

    name: str
    asset: str
    kind: str
    columns: list[str] = field(default_factory=list)
    make_estimator: object = None
    formula: object = None

    def forecast(self, train: pd.DataFrame, target: pd.Series, today: pd.DataFrame) -> np.ndarray:
        if self.kind == "mean":
            return np.full(len(today), target.mean())
        if self.kind == "formula":
            return np.asarray(self.formula(today), dtype=float)
        estimator = self.make_estimator()
        estimator.fit(train[self.columns].to_numpy(), target.to_numpy())
        return estimator.predict(today[self.columns].to_numpy())


def _boosting() -> HistGradientBoostingRegressor:
    # Fixed settings, chosen before looking at results and never tuned: shallow
    # trees and a small learning rate, since the data has few independent decades.
    return HistGradientBoostingRegressor(
        max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=20, random_state=0
    )


def equity_models() -> list[Forecaster]:
    return [
        Forecaster("Historical mean", "equity", "mean"),
        Forecaster(
            "CAPE yield",
            "equity",
            "formula",
            formula=lambda f: np.log1p(f["cape_yield"]),
        ),
        Forecaster("CAPE regression", "equity", "fit", ["log_cape"], LinearRegression),
        Forecaster(
            "Ridge, 5 features",
            "equity",
            "fit",
            EQUITY_FEATURES,
            lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        ),
        Forecaster("Gradient boosting, 5 features", "equity", "fit", EQUITY_FEATURES, _boosting),
    ]


def bond_models() -> list[Forecaster]:
    return [
        Forecaster("Historical mean", "bond", "mean"),
        Forecaster(
            "Yield less past inflation",
            "bond",
            "formula",
            formula=lambda f: np.log1p(f["long_yield"]) - np.log1p(f["inflation_10y"]),
        ),
        Forecaster(
            "Yield regression",
            "bond",
            "fit",
            ["long_yield", "inflation_10y"],
            LinearRegression,
        ),
    ]


def training_window(
    features: pd.DataFrame, target: pd.Series, columns: list[str], today: pd.Period, horizon: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Rows whose ten-year outcome was fully known by `today`."""
    cutoff = today - horizon
    usable = target.loc[:cutoff].notna()
    if columns:
        usable &= features.loc[:cutoff, columns].notna().all(axis=1)
    rows = usable[usable].index
    return features.loc[rows], target.loc[rows]


def walk_forward(
    model: Forecaster,
    features: pd.DataFrame,
    target: pd.Series,
    first: str,
    last: str,
    horizon: int = HORIZON,
) -> pd.Series:
    """Out-of-sample forecasts for every month from `first` to `last`.

    The model is refit each January on all outcomes known by then and used for
    the twelve monthly forecasts that follow.
    """
    months = features.loc[first:last].index
    forecasts = pd.Series(np.nan, index=months, name=model.name)
    for year in sorted({month.year for month in months}):
        block = months[months.year == year]
        train, outcome = training_window(features, target, model.columns, block[0], horizon)
        if outcome.index.max() + horizon > block[0]:
            raise AssertionError("training target not yet realized")
        today = features.loc[block]
        if model.columns:
            today = today.dropna(subset=model.columns)
        if today.empty or outcome.empty:
            continue
        forecasts.loc[today.index] = model.forecast(train, outcome, today)
    return forecasts
