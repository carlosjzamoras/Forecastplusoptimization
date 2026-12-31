"""Score the four-week average baseline on the holdout weeks.

    python -m src.baseline

Reads data/clean.parquet, prints the scores and writes every forecast to
data/baseline_backtest.parquet.
"""

import argparse
from pathlib import Path

import pandas as pd

from src.backtest import (
    QUANTILES,
    backtest_dates,
    daily_units,
    next_week_units,
    score,
    weekly_dates,
)

AVERAGE_DAYS = 28
ERROR_WEEKS = 52
MIN_ERROR_WEEKS = 26

AVERAGE_ONLY = "average only"
WITH_ERRORS = "average + past errors"


def four_week_average(units):
    """Return average weekly units over the 28 days up to each date."""
    return units.rolling(AVERAGE_DAYS).sum() / (AVERAGE_DAYS / 7)


def with_errors(units):
    """Return the "average + past errors" quantiles, one table of dates by items for each.

    Has every weekly date, and is empty where an item has too little history.
    """
    average = four_week_average(units).loc[weekly_dates(units)]
    error = next_week_units(units).loc[average.index] - average
    # The latest error known on a forecast date is the one from a week earlier.
    known_errors = error.shift(1).rolling(ERROR_WEEKS, min_periods=MIN_ERROR_WEEKS)
    return {
        name: (average + known_errors.quantile(q)).clip(lower=0)
        for name, q in QUANTILES.items()
    }


def baseline_forecasts(units):
    """Return both baselines' quantiles for every backtest date.

    "average only" uses the four-week average for every quantile. "average +
    past errors" shifts it by the matching quantile of the errors the same
    average made for that item over the previous 52 weeks.
    """
    dates = backtest_dates(units)
    average = four_week_average(units)
    flat = {name: average for name in QUANTILES}
    spread = with_errors(units)
    models = []
    for model, quantiles in {AVERAGE_ONLY: flat, WITH_ERRORS: spread}.items():
        columns = {name: wide.loc[dates].stack() for name, wide in quantiles.items()}
        table = pd.DataFrame(columns).rename_axis(["forecast_date", "item_id"])
        if len(table) != len(dates) * units.shape[1] or table.isna().any(axis=None):
            raise ValueError("Some items have too little history for the baseline")
        models.append(table.reset_index().assign(model=model))
    return pd.concat(models, ignore_index=True)


def run(clean):
    """Return the backtest forecasts with actual sales and departments."""
    units = daily_units(clean)
    actual = next_week_units(units).stack().rename("actual")
    items = clean[["item_id", "dept_id"]].drop_duplicates()
    forecasts = baseline_forecasts(units).merge(
        actual.rename_axis(["forecast_date", "item_id"]).reset_index(),
        on=["forecast_date", "item_id"],
        how="left",
        validate="many_to_one",
    )
    return forecasts.merge(items, on="item_id", validate="many_to_one")


def report(forecasts):
    """Return the printed summary."""
    one = forecasts[forecasts["model"] == WITH_ERRORS]
    dates = one["forecast_date"]
    by_dept = score(one, ["dept_id"]).sort_index()
    by_dept.insert(0, "units_per_week", one.groupby("dept_id")["actual"].mean())
    return "\n".join(
        [
            f"{one['item_id'].nunique()} items x {dates.nunique()} forecast dates, "
            f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}",
            f"Average actual sales: {one['actual'].mean():.2f} units per item per week, "
            f"{(one['actual'] == 0).mean():.0%} of item-weeks had none",
            "",
            "Pinball loss (units, lower is better) and coverage (targets 0.50, 0.80, 0.95)",
            score(forecasts, ["model"]).T.to_string(float_format="{:.3f}".format),
            "",
            f"By department, {WITH_ERRORS}",
            by_dept.T.to_string(float_format="{:.3f}".format),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Score the baseline forecast.")
    parser.add_argument("--data", default="data/clean.parquet")
    parser.add_argument("--out", default="data/baseline_backtest.parquet")
    args = parser.parse_args()

    if not Path(args.data).is_file():
        parser.exit(1, f"error: {args.data} not found, run python -m src.data first\n")
    try:
        forecasts = run(pd.read_parquet(args.data))
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(out, index=False)
    print(report(forecasts))
    print(f"\nWrote {len(forecasts):,} forecasts to {args.out}")


if __name__ == "__main__":
    main()
