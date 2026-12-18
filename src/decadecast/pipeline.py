"""Run the whole study: forecasts, scores, the allocation test, and today's numbers.

    uv run decadecast            # writes reports/results.json, reports/*.csv and figures

Takes about 20 seconds after the one-time download (four small CSVs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluate, features, models, returns, saudi

FIRST_FORECAST = "1921-01"  # earliest month with 30 years of completed ten-year outcomes
LAST_SCORED = "2016-11"  # last forecast whose ten years have fully passed
ALLOCATION_START = "1931-01"  # after ten years of forecasts to rank against
BENCHMARK_EQUITY_SHARE = 0.6
PERIODS = [("1921-01", "1949-12"), ("1950-01", "1979-12"), ("1980-01", "2016-11")]


def run(data_dir: Path, out_dir: Path) -> dict:
    frame = data.load(data_dir)
    monthly = returns.real_returns(frame)
    feats = features.build(frame)
    targets = {asset: returns.forward_annualized(monthly[asset]) for asset in monthly}
    last = str(frame.index[-1])

    results: dict = {"data": _data_summary(frame, feats), "forecasts": {}, "today": {}}
    tables = {}
    for asset, specs in (("equity", models.equity_models()), ("bond", models.bond_models())):
        target = targets[asset]
        table = pd.DataFrame(
            {m.name: models.walk_forward(m, feats, target, FIRST_FORECAST, last) for m in specs}
        )
        tables[asset] = table
        scored = table.loc[:LAST_SCORED]
        realized = target.loc[:LAST_SCORED]
        bench = scored["Historical mean"]
        results["forecasts"][asset] = {
            name: evaluate.score(realized, scored[name], bench) for name in table
        }
        results.setdefault("by_period", {})[asset] = {
            f"{a} to {b}": {
                name: evaluate.oos_r2(
                    realized.loc[a:b].to_numpy(),
                    scored[name].loc[a:b].to_numpy(),
                    bench.loc[a:b].to_numpy(),
                )
                for name in table
                if name != "Historical mean"
            }
            for a, b in PERIODS
        }
        results["today"][asset] = {
            name: {
                "forecast": float(np.expm1(table[name].iloc[-1])),
                "error_band_10_90": [float(e) for e in evaluate.error_band(realized, scored[name])],
            }
            for name in table
        }
        evaluate.by_decade(realized, scored).to_csv(out_dir / f"{asset}_by_decade.csv")

    forecasts = pd.concat(tables, axis=1)
    forecasts.columns = [f"{asset}: {name}" for asset, name in forecasts.columns]
    forecasts.assign(
        **{f"realized {a}": targets[a] for a in targets},
        cape=feats["cape"],
    ).loc[FIRST_FORECAST:].to_csv(out_dir / "forecasts.csv")

    results["nominal_bond_check"] = _nominal_bond_check(frame)
    results["allocation"] = _allocation(tables, monthly, out_dir)
    results["saudi"] = saudi.run(frame["price"], out_dir, data_dir)
    results["current_inputs"] = {
        "month": last,
        "cape": float(feats["cape"].iloc[-1]),
        "long_yield": float(feats["long_yield"].iloc[-1]),
        "inflation_10y": float(feats["inflation_10y"].iloc[-1]),
    }

    evaluate.plot_forecasts(
        targets["equity"].loc[FIRST_FORECAST:],
        tables["equity"],
        "US stocks: ten-year forecasts made at each date vs what happened",
        out_dir / "equity_forecasts.png",
    )
    evaluate.plot_forecasts(
        targets["bond"].loc[FIRST_FORECAST:],
        tables["bond"],
        "10-year US government bonds: forecasts vs what happened",
        out_dir / "bond_forecasts.png",
    )
    evaluate.plot_scatter(
        feats["cape_yield"].loc[FIRST_FORECAST:],
        targets["equity"].loc[FIRST_FORECAST:],
        "CAPE yield at the forecast date (%)",
        out_dir / "cape_yield_scatter.png",
    )
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def _allocation(tables: dict, monthly: pd.DataFrame, out_dir: Path) -> dict:
    """Tilt a 60/40 portfolio between 40% and 80% stocks by each model's equity premium."""
    bond_forecast = tables["bond"]["Yield less past inflation"]
    weights = {}
    for name in tables["equity"]:
        if name == "Historical mean":
            continue
        premium = tables["equity"][name] - bond_forecast
        weights[name] = evaluate.equity_weight(premium)
    weights = pd.DataFrame(weights).loc[: monthly.index[-1]]
    window = slice(ALLOCATION_START, None)

    static = pd.Series(BENCHMARK_EQUITY_SHARE, index=weights.index)
    bench = evaluate.portfolio_returns(static, monthly).loc[window]
    series = {"60/40": bench}
    out = {"60/40": evaluate.performance(bench)}
    for name in weights:
        strategy = evaluate.portfolio_returns(weights[name], monthly).loc[window]
        series[name] = strategy
        out[name] = {
            **evaluate.performance(strategy),
            "average_equity_share": float(weights[name].loc[window].mean()),
            "vs_60_40": evaluate.paired_difference(strategy, bench),
        }
    wealth = (1 + pd.DataFrame(series)).cumprod()
    evaluate.plot_allocation(weights.loc[window], wealth, out_dir / "allocation.png")
    weights.to_csv(out_dir / "equity_weights.csv")
    return out


def _nominal_bond_check(frame: pd.DataFrame) -> dict:
    """How well the starting yield alone predicts the next ten years' nominal bond return."""
    nominal = returns.forward_annualized(returns.bond_total_return(frame["long_yield"]))
    start = np.log1p(frame["long_yield"])
    both = pd.concat([start, nominal], axis=1, keys=["yield", "realized"])
    both = both.loc[FIRST_FORECAST:LAST_SCORED].dropna()
    gap = np.expm1(both["realized"]) - np.expm1(both["yield"])
    return {
        "correlation": float(both.corr().iloc[0, 1]),
        "mean_absolute_gap": float(gap.abs().mean()),
    }


def _data_summary(frame: pd.DataFrame, feats: pd.DataFrame) -> dict:
    return {
        "first_month": str(frame.index[0]),
        "last_month": str(frame.index[-1]),
        "months": len(frame),
        "first_cape_month": str(feats["cape"].first_valid_index()),
        "dividends_carried_forward": int(frame["dividend"].isna().sum()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=data.DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = run(args.data_dir, args.out_dir)
    for asset, scores in results["forecasts"].items():
        print(f"\n{asset}: out-of-sample R² vs historical mean, {FIRST_FORECAST} to {LAST_SCORED}")
        for name, s in scores.items():
            print(
                f"  {name:32s} {s['oos_r2']:+.2f} [{s['oos_r2_low']:+.2f}, {s['oos_r2_high']:+.2f}]"
            )
    print("\nAverage annual price return, nominal, no dividends, with 95% interval:")
    for name, s in results["saudi"]["history"].items():
        print(f"  {name:45s} {s['annual_return']:+.1%} [{s['low']:+.1%}, {s['high']:+.1%}]")
    print(f"\nWritten to {args.out_dir}/")


if __name__ == "__main__":
    main()
