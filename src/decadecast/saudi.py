"""What public Saudi data can and cannot say about a ten-year assumption.

The US test needs a century of prices, earnings and yields. For Saudi Arabia
the public data this project can download is much thinner:

- TASI daily closes from January 2013 (Saudi Exchange historical reports),
  a price index, so dividends are not included;
- Saudi Arabia's annual consumer price index (World Bank, via datahub.io);
- daily Brent crude prices (US EIA, via datahub.io).

No history of TASI earnings, dividend yields or Saudi government bond yields
was available, so the valuation forecasts cannot be rebuilt. What the data
does allow is a measure of how precise a Saudi assumption based on Saudi
history alone can be, and how strongly Saudi stocks move with oil.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, evaluate  # noqa: E402

# Pinned to commits, each file checked against a SHA-256.
TASI_URL = (
    "https://raw.githubusercontent.com/baderhdev/Tailwise/"
    "d35a709503e49acf7a37eafb4b3fa5ac8f3cac49/data/raw/"
    "TASI_daily_close_2013-01-01_to_2026-10-20.csv"
)
TASI_SHA256 = "623c849cdeadb531470c21e2f3f3959597031618804378b23fd8358b8c65e7cb"
CPI_URL = (
    "https://raw.githubusercontent.com/datasets/cpi/"
    "d367087b675c3e4ec1e536b79e6283899ec2acd9/data/cpi.csv"
)
CPI_SHA256 = "f70f17a4761ed0d1bac29afd9d7c2b43aa96116e7a498eedb5388bf01165061a"
BRENT_URL = (
    "https://raw.githubusercontent.com/datasets/oil-prices/"
    "4f8c5fa7996e08ed10e24f221a4bca5f7cf6c6f1/data/brent-daily.csv"
)
BRENT_SHA256 = "95b902eba443741ffb94f74e44fc87f1542902e6d8a5652e343045679781efd8"

# The TASI file ends on 2026-10-20, so October 2026 is incomplete.
LAST_FULL_MONTH = "2026-09"
BLOCK = 24  # months per bootstrap block for monthly returns


def load_tasi(data_dir: Path = data.DEFAULT_DATA_DIR) -> pd.Series:
    path = data.fetch(TASI_URL, TASI_SHA256, data_dir / "tasi_daily.csv")
    return _daily_series(path, "Close")


def load_brent(data_dir: Path = data.DEFAULT_DATA_DIR) -> pd.Series:
    path = data.fetch(BRENT_URL, BRENT_SHA256, data_dir / "brent_daily.csv")
    return _daily_series(path, "Price")


def load_saudi_cpi(data_dir: Path = data.DEFAULT_DATA_DIR) -> pd.Series:
    """Annual CPI for Saudi Arabia, 2010 = 100, indexed by year."""
    path = data.fetch(CPI_URL, CPI_SHA256, data_dir / "world_bank_cpi.csv")
    table = pd.read_csv(path)
    saudi = table[table["Country Code"] == "SAU"].set_index("Year")["CPI"].sort_index()
    if saudi.empty or (saudi <= 0).any():
        raise ValueError("no usable Saudi CPI in the World Bank file")
    return saudi


def _daily_series(path: Path, column: str) -> pd.Series:
    table = pd.read_csv(path, parse_dates=["Date"])
    series = table.set_index("Date")[column].astype(float)
    if not series.index.is_monotonic_increasing or not series.index.is_unique:
        raise ValueError(f"{path} dates must be unique and increasing")
    if series.isna().any() or (series <= 0).any():
        raise ValueError(f"{path} has missing or non-positive values")
    return series


def month_end_returns(daily: pd.Series, last_month: str = LAST_FULL_MONTH) -> pd.Series:
    """Simple returns from one month's last close to the next, up to `last_month`."""
    closes = daily.groupby(daily.index.to_period("M")).last()
    closes = closes.loc[:last_month]
    return closes.pct_change().dropna()


def annualized_mean(monthly: pd.Series, block: int = BLOCK) -> dict[str, float]:
    """Annualized geometric mean return with a block-bootstrap 95% interval."""
    log_returns = np.log1p(monthly.to_numpy())
    low, high = evaluate.bootstrap(
        lambda i: float(np.expm1(log_returns[i].mean() * 12)), len(log_returns), block
    )
    return {
        "first_month": str(monthly.index[0]),
        "last_month": str(monthly.index[-1]),
        "months": len(monthly),
        "annual_return": float(np.expm1(log_returns.mean() * 12)),
        "low": low,
        "high": high,
    }


def annual_inflation(cpi: pd.Series, first_year: int, last_year: int) -> float:
    """Average yearly inflation from the `first_year` index level to `last_year`'s."""
    years = last_year - first_year
    return float((cpi.loc[last_year] / cpi.loc[first_year]) ** (1 / years) - 1)


def oil_link(stocks: pd.Series, oil: pd.Series, block: int = BLOCK) -> dict[str, float]:
    """Monthly correlation of stock and oil returns (with interval) and the oil beta."""
    both = pd.concat([stocks, oil], axis=1, keys=["s", "o"]).dropna()
    s, o = both["s"].to_numpy(), both["o"].to_numpy()
    low, high = evaluate.bootstrap(lambda i: float(np.corrcoef(s[i], o[i])[0, 1]), len(s), block)
    return {
        "months": len(s),
        "correlation": float(np.corrcoef(s, o)[0, 1]),
        "correlation_low": low,
        "correlation_high": high,
        "beta": float(np.cov(s, o)[0, 1] / np.var(o, ddof=1)),
    }


def run(us_price: pd.Series, out_dir: Path, data_dir: Path = data.DEFAULT_DATA_DIR) -> dict:
    """Compare TASI with US stocks on one basis: nominal price return, no dividends.

    TASI is a price index and no Saudi dividend history was available, so the
    US side uses the S&P Composite level alone, in dollars, not its total return.
    """
    tasi = month_end_returns(load_tasi(data_dir))
    brent = month_end_returns(load_brent(data_dir))
    cpi = load_saudi_cpi(data_dir)
    first, last = tasi.index[0], tasi.index[-1]

    tasi_stats = annualized_mean(tasi)
    # The World Bank index is an annual average, so this is approximate: average
    # inflation from 2012 to the last published year, set against the TASI span.
    cpi_last_year = int(min(cpi.index.max(), last.year))
    inflation = annual_inflation(cpi, first.year - 1, cpi_last_year)
    tasi_stats["saudi_inflation"] = inflation
    tasi_stats["inflation_years"] = f"{first.year - 1} to {cpi_last_year}"
    tasi_stats["real_annual_return_approx"] = (1 + tasi_stats["annual_return"]) / (
        1 + inflation
    ) - 1

    us = us_price.pct_change().dropna()
    comparisons = {
        "TASI, 2013 to 2026": tasi_stats,
        "US stocks, same months": annualized_mean(us.loc[first:last]),
        "US stocks, 1871 to 2026": annualized_mean(us),
    }
    for stats in comparisons.values():
        stats["interval_width"] = stats["high"] - stats["low"]
    _plot_intervals(comparisons, out_dir / "saudi_history_intervals.png")
    return {
        "history": comparisons,
        "oil_link": oil_link(tasi, brent),
        "independent_decades": len(tasi) / 120,
    }


def _plot_intervals(comparisons: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    names = list(comparisons)[::-1]
    for y, name in enumerate(names):
        stats = comparisons[name]
        ax.plot([stats["low"] * 100, stats["high"] * 100], [y, y], color="#1f77b4", lw=6)
        ax.plot(stats["annual_return"] * 100, y, "o", color="black")
    ax.axvline(0, color="#cccccc", lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Average annual price return, nominal, no dividends, with 95% interval (%)")
    ax.set_title("How precisely history pins down the average return")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
