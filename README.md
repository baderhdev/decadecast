# Decadecast

How much do today's prices tell you about the next ten years of stock and bond
returns, and does machine learning tell you more?

Every long-horizon allocation starts from capital market assumptions: an
expected return for each asset class over the next decade. Asset managers
publish them and build client portfolios on them, and long-horizon investors
such as pension and sovereign funds set their strategic allocation on numbers
like these. Decadecast builds five forecasts for US stocks and three for US
government bonds, and tests each one the only honest way: at every month since
1921, using only what was known at that month, and scored against what then
happened over the following ten years. My other projects deal with risk
([Tailwise](https://github.com/baderhdev/Tailwise) estimates how much a
portfolio can lose); this one is about the return side.

**Headline result.** The only stock forecast that beat the plain historical
average was the one with no fitting at all: the cyclically adjusted earnings
yield (1 / CAPE). It cut squared forecast errors by 30% relative to the
historical mean (out-of-sample R² +0.30, 95% interval +0.01 to +0.47).
Fitting a regression on CAPE added nothing (+0.02), and the two machine
learning models did worse than the historical mean: ridge regression on five
features scored −0.80 and gradient boosting −0.34. Ten-year outcomes overlap,
so a century of monthly forecasts holds only about ten independent decades,
and flexible models had too little to learn from. For bonds, the starting
yield predicts the *nominal* ten-year return almost exactly (correlation
0.96), but none of the *real* forecasts beat the historical mean, because
inflation over the next decade is the part nobody predicted.

**As of November 2026** the CAPE is 39.6, higher than in 97% of months since
1881. The earnings-yield forecast for US stocks is **2.5% a year after
inflation** for the next ten years. In the past, outcomes landed between 5.8
points below and 5.9 points above this forecast 80% of the time, which puts
the range at roughly −3% to +8% a year.

![Ten-year forecasts made at each date against what happened](reports/equity_forecasts.png)

## Data

The US test uses one file: Robert Shiller's monthly US market data (S&P Composite level,
dividends, earnings, CPI and a long-term government bond yield, January 1871
to November 2026), in the tidy CSV kept by the
[datahub.io core datasets](https://github.com/datasets/s-and-p-500). It is
downloaded at a pinned commit and checked against a SHA-256. Shiller's
original is at [shillerdata.com](https://shillerdata.com/).

| | Value |
|---|---:|
| Months | 1,871 (1871-01 to 2026-11) |
| First month with a CAPE (10 years of earnings, lagged 6 months) | 1881-06 |
| Forecast dates scored (ten years fully passed) | 1,151 (1921-01 to 2016-11) |
| Independent ten-year periods in that span | about 10 |

December 2026 is dropped because Shiller marks the newest month as provisional
(one day's close). Dividends for October and November 2026 are not published
yet and are carried forward from September; this touches two months of
returns and no scored forecast.

The Saudi section uses three more pinned files, described there.

## Method

**Returns.** Stocks: monthly price change plus one twelfth of the annual
dividend, Shiller's convention. Bonds: a ten-year bond bought at par at last
month's yield and sold a month later at this month's yield, with one month of
coupon (the method in Swinkels, 2019). Both are deflated by CPI. The target at
month *t* is the annualized real log return over months *t+1* to *t+120*.

Sanity check on these series: from 1926 to 2025 they give US stocks 10.4% a
year nominal (7.3% real) and ten-year bonds 4.8% nominal (1.8% real), in line
with standard long-run figures.

**No look-ahead.** Shiller fills in a month's earnings and dividends from
reports published after it, so both are lagged six months before use; CPI is
lagged one month. A model making a forecast at month *t* may only train on
months whose ten-year outcome had fully happened by *t*, that is months up to
*t − 120*. Models are refit every January. A test checks that no training
target is unrealized at the forecast date. The results barely move with the
earnings lag: the CAPE yield scores +0.31, +0.30, +0.30 and +0.29 with lags of
0, 3, 6 and 12 months.

**Stock models.**

| Model | What it does |
|---|---|
| Historical mean | Average of every ten-year real return known at the forecast date |
| CAPE yield | 1 / CAPE, used directly as the forecast. Nothing is fitted |
| CAPE regression | Linear regression of the ten-year return on log CAPE |
| Ridge, 5 features | Ridge regression on log CAPE, dividend yield, real bond yield, past-year inflation and past-year price momentum |
| Gradient boosting, 5 features | sklearn `HistGradientBoostingRegressor` on the same five features (200 shallow trees, settings fixed in advance, never tuned) |

**Bond models.** Historical mean; starting yield less the past ten years'
inflation (no fitting); and a regression on the yield and past inflation.

**Scoring.** Out-of-sample R² against the historical mean (Campbell and
Thompson, 2008): the share of the historical mean's squared error that a model
removes. Negative means worse than the average. Because neighbouring forecasts
share 119 of their 120 months, the intervals come from a circular block
bootstrap with ten-year blocks (2,000 resamples).

## Results

### Stocks

| Model | Out-of-sample R² | 95% interval | Average miss (realized − forecast) | Correlation with outcome |
|---|---:|---:|---:|---:|
| CAPE yield | **+0.30** | +0.01 to +0.47 | +0.2 pts | 0.49 |
| CAPE regression | +0.02 | −0.63 to +0.42 | +2.3 pts | 0.42 |
| Gradient boosting, 5 features | −0.34 | −1.28 to +0.20 | +2.6 pts | 0.25 |
| Ridge, 5 features | −0.80 | −3.05 to +0.28 | +3.2 pts | 0.12 |

The fitted models were also too pessimistic on average: realized returns beat
them by 2 to 3 points a year.

By period (out-of-sample R², no intervals; each holds only three or four
independent decades):

| Forecasts made | CAPE yield | CAPE regression | Ridge | Gradient boosting |
|---|---:|---:|---:|---:|
| 1921 to 1949 | +0.32 | −0.22 | −3.12 | −0.55 |
| 1950 to 1979 | +0.39 | +0.37 | +0.21 | +0.27 |
| 1980 to 2016 | +0.16 | −0.24 | −0.29 | −0.97 |

The CAPE yield is the only model that stays positive in every period. Its
weakest stretch is the most recent: forecasts made from 2010 to 2016 averaged 4.2%
a year and the outcome was 10.8%, because US valuations kept rising instead of
returning to their old range.

![CAPE yield at each forecast date against the realized ten-year return](reports/cape_yield_scatter.png)

### Bonds

| Model | Out-of-sample R² | 95% interval |
|---|---:|---:|
| Yield less past inflation | −0.14 | −0.81 to +0.28 |
| Yield regression | −0.88 | −2.43 to +0.18 |

In nominal terms the starting yield is close to a perfect forecast: its
correlation with the next ten years' nominal bond return is 0.96, and the
average gap is 0.8 points a year. The real return is a different matter. Past
inflation was a poor guide to future inflation in the 1940s and 1970s, so the
real forecasts failed then (R² −0.56 for 1921 to 1949 and −0.37 for 1950 to
1979) and worked only once inflation settled (+0.48 for 1980 to 2016).

### Does acting on the forecasts help?

Each model's equity premium (stock forecast minus the bond forecast "yield
less past inflation") sets the stock share of a stock and bond portfolio,
between 40% and 80%. The premium is ranked against that model's own earlier
forecasts, so an average premium gives 60%, the same as the benchmark.
Weights are set at month end and held the next month. Rule and bounds were
chosen before running it and are the only ones tried. Real returns, 1931-01
to 2026-11, no costs or taxes.

| Portfolio | Real return a year | Volatility | Worst drawdown | Average stock share | Difference vs 60/40 (95% interval) |
|---|---:|---:|---:|---:|---:|
| 60/40 | 5.1% | 9.5% | −41.7% | 60% | |
| CAPE yield | 5.2% | 9.2% | −37.4% | 56% | +0.13 pts (−0.25 to +0.50) |
| CAPE regression | 5.4% | 9.9% | −40.9% | 58% | +0.32 pts (−0.19 to +0.80) |
| Ridge, 5 features | 5.5% | 10.7% | −51.9% | 62% | +0.43 pts (−0.06 to +0.89) |
| Gradient boosting, 5 features | 5.3% | 10.2% | −51.3% | 59% | +0.18 pts (−0.57 to +0.86) |

No tilt beat 60/40 by a margin the data can confirm. The CAPE yield tilt
earned about the same with less risk: lower volatility and a shallower worst
drawdown. The two machine learning tilts swung between the bounds more often
and had worst drawdowns of over 50%, against 42% for 60/40.

![Stock share chosen by each model, and real wealth](reports/allocation.png)

## Can the same test run on Saudi stocks?

Not yet, and the reason is itself a finding. The valuation test needs a long
history of index earnings or dividend yields. I could not find one for the
Tadawul All Share Index (TASI) in any downloadable form. I searched GitHub
and PyPI for Tadawul and TASI datasets and packages, looked for published
P/E and dividend yield histories, and tried Saudi Exchange's own site, which
refuses automated downloads. The open projects I found either scrape that
site, hold only a few months of data, or list tickers without prices. Saudi
government bond and sukuk yields and SAIBOR history were not available either.

What is available is the index level itself: daily TASI closes from January
2013 to October 2026 (originally from Saudi Exchange, as used in
[Tailwise](https://github.com/baderhdev/Tailwise)), Saudi annual inflation
from the World Bank, and daily Brent prices. That is enough to ask a simpler
question: how much does Saudi history alone tell you about the average return?

TASI is a price index and its dividend history is part of what is missing,
so every row below is on the same basis: the nominal price return, in each
index's own currency, with no dividends. For the US that is the S&P
Composite level alone, not the total return used in the rest of this
project.

| Price index, nominal, no dividends | Months | Average annual return | 95% interval |
|---|---:|---:|---:|
| TASI, 2013-02 to 2026-09 | 164 | 2.9% | −5.9% to +11.8% |
| US stocks (S&P Composite), same months | 164 | 12.8% | +7.3% to +18.2% |
| US stocks (S&P Composite), 1871 to 2026 | 1,870 | 4.9% | +1.9% to +7.8% |

Intervals come from a circular block bootstrap of monthly log returns with
24-month blocks. TASI returns run from one month-end close to the next;
Shiller's US prices are monthly averages, which smooths them slightly and
narrows the US intervals a little. Saudi inflation averaged 1.8% a year over
2012 to 2025, so TASI's price return was about 1.1% a year after inflation,
before dividends.

The TASI interval is about 18 points wide: history says the average lies
somewhere between losing 6% a year and making 12%. That is 1.4 independent
decades of data. A ten-year assumption for Saudi stocks cannot come from its
own past returns, which is why valuation data matters more for younger
markets, not less.

Oil is part of the story but explains less than people often assume. TASI's
monthly returns had a correlation of 0.36 with Brent's (95% interval 0.18 to
0.49) over the same 164 months, so oil moved with about an eighth of the
variation in the index.

![Average nominal price return and 95% interval: TASI against US stocks](reports/saudi_history_intervals.png)

## What I'd take from this

- For a long-horizon assumption, a simple valuation anchor beats a fitted
  model. With about ten independent decades, every parameter estimated costs
  more than it adds.
- A good forecast is a range, not a number. The current 2.5% comes with a
  historical range of about −3% to +8% a year.
- Bond yields forecast nominal returns well. The real return depends on
  inflation, which needs its own assumption.
- The CAPE tilt reduced risk more than it added return, and the gain in
  return was too small to tell apart from luck.
- For Saudi stocks, 14 years of index history pin the average return down
  only to a range of about 18 points. A Saudi assumption needs valuation
  data that is not yet public in downloadable form.

## Reproduce

```bash
uv sync
uv run decadecast          # downloads four small CSVs, then about 20 seconds
uv run pytest -q
```

A rerun from a fresh download reproduced `results.json` byte for byte.

Outputs in `reports/`: `results.json` (every number above), `forecasts.csv`
(every forecast and outcome as annualized real *log* returns),
`equity_by_decade.csv` and `bond_by_decade.csv` (as simple returns),
`equity_weights.csv`, and the figures, including
`saudi_history_intervals.png`.

## Repository layout

```
src/decadecast/
  data.py       pinned download, SHA-256 check, parsing, validation
  returns.py    real total returns and ten-year forward targets
  features.py   CAPE and other features, lagged to when they were public
  models.py     the eight forecasters and the walk-forward loop
  evaluate.py   out-of-sample R², block bootstrap, allocation test, figures
  saudi.py      TASI, Saudi inflation and Brent: return intervals and oil link
  pipeline.py   runs everything and writes reports/
tests/          38 unit tests on synthetic data (one reads the real file if present)
```

## Limitations

- **The Saudi section is descriptive.** TASI is a price index without
  dividends, so the comparison uses price returns only, which understate what
  either market paid investors. Saudi inflation is annual, and 164 months is
  too short for a ten-year forecast test.
- **One country, and the one that won.** US stocks had one of the best
  centuries of any market. A CAPE-based forecast may look better here than it
  would across markets that disappointed or closed.
- **Hindsight in the choice of model.** Shiller introduced the CAPE in the
  late 1980s after studying this same history, so the CAPE yield is not an
  idea someone could have picked in 1921, even though no parameter is fitted.
- **Few independent observations.** About ten non-overlapping decades. The
  intervals are wide and a single different decade could change the ranking
  of the two regression models.
- **Monthly averages.** Shiller's prices and yields are monthly averages of
  daily values. That smooths returns and understates volatility and
  drawdowns slightly, for every portfolio alike.
- **The bond series is synthetic.** Returns are rebuilt from a yield. Before
  1953 Shiller's long rate is a long-term government bond yield, not the
  ten-year Treasury used after that.
- **No cash, costs or taxes**, and only two asset classes. The allocation
  test is a check on the signal, not a strategy.
- **The range is not a guarantee.** The −3% to +8% band comes from past
  forecast errors, which overlap and came from a different valuation range;
  today's CAPE was exceeded only in 1999 to 2000 and in the past year.

## Data and citation

Shiller, R. J., *Irrational Exuberance*, data at
[shillerdata.com](https://shillerdata.com/), via the
[datahub.io core dataset](https://github.com/datasets/s-and-p-500)
(Public Domain Dedication and License).

Campbell, J. Y., and Shiller, R. J. (1988). Stock prices, earnings, and
expected dividends. *Journal of Finance*, 43(3).
Campbell, J. Y., and Thompson, S. B. (2008). Predicting excess stock returns
out of sample. *Review of Financial Studies*, 21(4).
Swinkels, L. (2019). Treasury bond return data starting in 1962. *Data*, 4(3).

TASI daily closes: Saudi Exchange (Tadawul), via the data file in
[Tailwise](https://github.com/baderhdev/Tailwise); rights remain with Saudi
Exchange. Saudi consumer price inflation: World Bank, World Development
Indicators (CC BY 4.0), via the
[datahub.io CPI dataset](https://github.com/datasets/cpi). Brent spot price:
US Energy Information Administration, via the
[datahub.io oil prices dataset](https://github.com/datasets/oil-prices)
(Public Domain Dedication and License).
