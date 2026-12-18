from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from decadecast import saudi


def _daily(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_month_end_returns_use_last_close_and_stop_at_last_full_month():
    daily = _daily(np.arange(1.0, 81.0))  # about four months of business days
    months = daily.index.to_period("M")
    out = saudi.month_end_returns(daily, last_month="2020-03")
    assert str(out.index[-1]) == "2020-03"
    jan_last = daily[months == pd.Period("2020-01", "M")].iloc[-1]
    feb_last = daily[months == pd.Period("2020-02", "M")].iloc[-1]
    assert out.loc["2020-02"] == pytest.approx(feb_last / jan_last - 1)


def test_annual_inflation_is_geometric():
    cpi = pd.Series({2010: 100.0, 2012: 121.0})
    assert saudi.annual_inflation(cpi, 2010, 2012) == pytest.approx(0.10)


def test_annualized_mean_of_a_constant_return():
    monthly = pd.Series(np.full(48, 0.01), index=pd.period_range("2000-01", periods=48, freq="M"))
    stats = saudi.annualized_mean(monthly, block=12)
    assert stats["annual_return"] == pytest.approx(1.01**12 - 1)
    assert stats["low"] == pytest.approx(stats["high"])


def test_oil_beta_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2000-01", periods=200, freq="M")
    oil = pd.Series(rng.normal(0, 0.1, 200), index=idx)
    stocks = 0.3 * oil + pd.Series(rng.normal(0, 0.01, 200), index=idx)
    link = saudi.oil_link(stocks, oil)
    assert link["beta"] == pytest.approx(0.3, abs=0.02)
    assert link["correlation_low"] <= link["correlation"] <= link["correlation_high"]


def test_daily_series_rejects_bad_values(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Date,Close\n2020-01-02,10\n2020-01-01,11\n")
    with pytest.raises(ValueError, match="increasing"):
        saudi._daily_series(path, "Close")
    path.write_text("Date,Close\n2020-01-01,10\n2020-01-02,0\n")
    with pytest.raises(ValueError, match="non-positive"):
        saudi._daily_series(path, "Close")


def test_saudi_cpi_is_filtered_by_country_code(tmp_path, monkeypatch):
    path = tmp_path / "world_bank_cpi.csv"
    path.write_text(
        "Country,Country Code,Year,CPI\n"
        "Saudi Arabia,SAU,2011,105\nSaudi Arabia,SAU,2010,100\nAruba,ABW,2010,50\n"
    )
    monkeypatch.setattr(saudi.data, "fetch", lambda url, sha, p: path)
    cpi = saudi.load_saudi_cpi(tmp_path)
    assert list(cpi.index) == [2010, 2011]
    assert cpi.loc[2011] == 105


def test_run_compares_tasi_and_us_on_nominal_price_returns(tmp_path, monkeypatch):
    days = pd.bdate_range("2013-01-01", "2026-10-20")
    tasi = pd.Series(np.exp(np.arange(len(days)) * 0.0001), index=days)
    monkeypatch.setattr(saudi, "load_tasi", lambda data_dir: tasi)
    monkeypatch.setattr(saudi, "load_brent", lambda data_dir: tasi * 0.5)
    cpi = pd.Series(100.0 * 1.02 ** np.arange(15), index=range(2011, 2026))
    monkeypatch.setattr(saudi, "load_saudi_cpi", lambda data_dir: cpi)
    months = pd.period_range("1871-01", "2026-11", freq="M", name="month")
    us_price = pd.Series(1.01 ** np.arange(len(months)), index=months)

    result = saudi.run(us_price, tmp_path)

    history = result["history"]
    assert list(history) == [
        "TASI, 2013 to 2026",
        "US stocks, same months",
        "US stocks, 1871 to 2026",
    ]
    same = history["US stocks, same months"]
    assert (same["first_month"], same["last_month"]) == ("2013-02", "2026-09")
    assert same["annual_return"] == pytest.approx(1.01**12 - 1)
    assert (tmp_path / "saudi_history_intervals.png").exists()
