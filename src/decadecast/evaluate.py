"""Forecast scoring, uncertainty, an allocation test, and figures.

Ten-year outcomes that start one month apart share 119 of their 120 months, so
1,151 scored monthly forecasts hold only about ten independent decades of evidence.
Every interval here comes from a circular block bootstrap with blocks long
enough to keep that overlap together.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {
    "Historical mean": "#7f7f7f",
    "CAPE yield": "#1f77b4",
    "CAPE regression": "#2ca02c",
    "Ridge, 5 features": "#9467bd",
    "Gradient boosting, 5 features": "#d62728",
    "Yield less past inflation": "#1f77b4",
    "Yield regression": "#2ca02c",
    "Realized": "#000000",
    "60/40": "#7f7f7f",
}


# ----------------------------------------------------------------- scoring


def oos_r2(realized: np.ndarray, forecast: np.ndarray, benchmark: np.ndarray) -> float:
    """Out-of-sample R² against a benchmark forecast (Campbell and Thompson, 2008).

    Positive means smaller squared errors than the benchmark; negative means larger.
    """
    model_sse = np.sum((realized - forecast) ** 2)
    bench_sse = np.sum((realized - benchmark) ** 2)
    return float(1.0 - model_sse / bench_sse)


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """One circular block bootstrap resample of positions 0..n-1."""
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    positions = (starts[:, None] + np.arange(block)[None, :]) % n
    return positions.ravel()[:n]


def bootstrap(
    statistic: Callable[[np.ndarray], float],
    n: int,
    block: int,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% percentile interval of `statistic(indices)` over block resamples."""
    rng = np.random.default_rng(seed)
    draws = np.array([statistic(block_indices(n, block, rng)) for _ in range(n_boot)])
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def score(
    realized: pd.Series, forecast: pd.Series, benchmark: pd.Series, block: int = 120
) -> dict[str, float]:
    """Accuracy of one model on the months where all three series exist."""
    frame = pd.concat([realized, forecast, benchmark], axis=1, keys=["y", "f", "b"]).dropna()
    y, f, b = (frame[c].to_numpy() for c in ("y", "f", "b"))
    r2_low, r2_high = bootstrap(lambda i: oos_r2(y[i], f[i], b[i]), len(y), block)
    return {
        "months": len(y),
        "oos_r2": oos_r2(y, f, b),
        "oos_r2_low": r2_low,
        "oos_r2_high": r2_high,
        "mean_error": float(np.mean(y - f)),
        "rmse": float(np.sqrt(np.mean((y - f) ** 2))),
        "correlation": float(np.corrcoef(y, f)[0, 1]),
    }


def by_decade(realized: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Average forecast and realized annualized real return, by decade of the forecast date."""
    frame = forecasts.assign(Realized=realized).dropna()
    decade = (frame.index.year // 10) * 10
    table = np.expm1(frame.groupby(decade).mean())
    table.index = [f"{d}s" for d in table.index]
    return table


def error_band(realized: pd.Series, forecast: pd.Series) -> tuple[float, float]:
    """10th and 90th percentiles of past forecast errors (realized minus forecast)."""
    errors = (realized - forecast).dropna()
    low, high = np.percentile(errors, [10, 90])
    return float(low), float(high)


# --------------------------------------------------------------- allocation


def expanding_percentile(values: pd.Series) -> pd.Series:
    """Rank of each value among all values up to and including it, from 0 to 1."""
    out = pd.Series(np.nan, index=values.index)
    history: list[float] = []
    for month, value in values.items():
        if np.isnan(value):
            continue
        history.append(value)
        out.loc[month] = (np.sum(np.array(history) < value) + 0.5) / len(history)
    return out


def equity_weight(
    premium: pd.Series, low: float = 0.4, high: float = 0.8, warmup: int = 120
) -> pd.Series:
    """Equity share from the forecast equity premium, between `low` and `high`.

    The premium is ranked against the model's own earlier forecasts, so a
    middling forecast gives 60%, the same as the static benchmark. Nothing
    after month t is used. The first `warmup` months, while the ranking has
    little history, stay at the midpoint.
    """
    rank = expanding_percentile(premium)
    weight = low + (high - low) * rank
    started = premium.notna().cumsum()
    weight[(started <= warmup) & premium.notna()] = (low + high) / 2
    return weight


def portfolio_returns(weight: pd.Series, returns: pd.DataFrame) -> pd.Series:
    """Monthly real return when the weight set at the end of month t is held in month t+1."""
    held = weight.shift(1).dropna()
    aligned = returns.loc[held.index]
    return held * aligned["equity"] + (1 - held) * aligned["bond"]


def performance(monthly: pd.Series) -> dict[str, float]:
    wealth = (1 + monthly).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    log_return = np.log1p(monthly)
    decade = log_return.rolling(120).sum() * 12 / 120
    return {
        "annual_return": float(np.expm1(log_return.mean() * 12)),
        "annual_volatility": float(monthly.std() * np.sqrt(12)),
        "max_drawdown": float(drawdown.min()),
        "worst_10y_annual_return": float(np.expm1(decade.min())),
    }


def paired_difference(
    strategy: pd.Series, benchmark: pd.Series, block: int = 60
) -> dict[str, float]:
    """Annualized mean log-return difference with a block-bootstrap 95% interval."""
    frame = pd.concat([strategy, benchmark], axis=1, keys=["s", "b"]).dropna()
    diff = (np.log1p(frame["s"]) - np.log1p(frame["b"])).to_numpy() * 12
    low, high = bootstrap(lambda i: float(np.mean(diff[i])), len(diff), block)
    return {"difference": float(np.mean(diff)), "low": low, "high": high}


# ------------------------------------------------------------------ figures


def plot_forecasts(realized: pd.Series, forecasts: pd.DataFrame, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(
        realized.index.to_timestamp(),
        np.expm1(realized) * 100,
        color=COLORS["Realized"],
        lw=2,
        label="Realized",
    )
    for name in forecasts:
        ax.plot(
            forecasts.index.to_timestamp(),
            np.expm1(forecasts[name]) * 100,
            color=COLORS.get(name),
            lw=1.2,
            label=name,
        )
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_ylabel("Next 10 years, annual real return (%)")
    ax.set_xlabel("Forecast date")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scatter(signal: pd.Series, realized: pd.Series, label: str, path: Path) -> None:
    frame = pd.concat([signal, realized], axis=1, keys=["x", "y"]).dropna()
    fig, ax = plt.subplots(figsize=(6, 5))
    decades = (frame.index.year // 10) * 10
    points = ax.scatter(
        frame["x"] * 100, np.expm1(frame["y"]) * 100, c=decades, cmap="viridis", s=6
    )
    lims = [min(frame["x"].min(), np.expm1(frame["y"]).min()) * 100, frame["x"].max() * 100]
    ax.plot(lims, lims, color="#999999", lw=1, ls="--", label="Forecast = outcome")
    ax.set_xlabel(label)
    ax.set_ylabel("Realized next 10 years, annual real return (%)")
    fig.colorbar(points, ax=ax, label="Decade of forecast")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_allocation(weights: pd.DataFrame, wealth: pd.DataFrame, path: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for name in weights:
        top.plot(
            weights.index.to_timestamp(), weights[name] * 100, color=COLORS.get(name), label=name
        )
    top.axhline(60, color=COLORS["60/40"], lw=1, ls="--", label="60/40")
    top.set_ylabel("Equity share (%)")
    top.legend(frameon=False, fontsize=8, ncol=2)
    for name in wealth:
        bottom.plot(
            wealth.index.to_timestamp(), wealth[name], color=COLORS.get(name, None), label=name
        )
    bottom.set_yscale("log")
    bottom.set_ylabel("Real wealth from $1")
    bottom.legend(frameon=False, fontsize=8, ncol=2)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
