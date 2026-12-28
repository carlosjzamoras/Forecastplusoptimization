"""Weekly backtest shared by the baseline and the model.

A forecast date is the last day whose sales are known. The target is the units
sold over the 7 days after it.
"""

from src.data import HOLDOUT_DAYS

HORIZON_DAYS = 7
N_BACKTEST_DATES = HOLDOUT_DAYS // HORIZON_DAYS
QUANTILES = {"q50": 0.5, "q80": 0.8, "q95": 0.95}


def daily_units(clean):
    """Return units with one row per date and one column per item."""
    return clean.pivot(index="date", columns="item_id", values="units").sort_index()


def next_week_units(units):
    """Return the target for every date, or NaN where the week isn't complete."""
    return units.rolling(HORIZON_DAYS).sum().shift(-HORIZON_DAYS)


def weekly_dates(units):
    """Return every 7th date, counting back from the last one."""
    return units.index[::-HORIZON_DAYS][::-1]


def backtest_dates(units):
    """Return the forecast dates whose target weeks fill the holdout."""
    return weekly_dates(units)[-N_BACKTEST_DATES - 1 : -1]


def pinball_loss(actual, forecast, quantile):
    """Return the loss per row, in units.

    Each unit of under-forecast costs `quantile` and each unit of over-forecast
    costs `1 - quantile`, so the true quantile has the lowest expected loss.
    """
    error = actual - forecast
    return (quantile * error).where(error >= 0, (quantile - 1) * error)


def score(forecasts, by):
    """Return mean pinball loss and coverage for each group in `by`.

    `forecasts` has one row per item and forecast date, with the columns q50,
    q80, q95 and actual. Coverage is the share of rows where actual sales were
    at or below the forecast.
    """
    rows = forecasts[by].copy()
    for name, quantile in QUANTILES.items():
        rows[f"loss_{name}"] = pinball_loss(
            forecasts["actual"], forecasts[name], quantile
        )
    rows["loss_mean"] = rows[[f"loss_{name}" for name in QUANTILES]].mean(axis=1)
    for name in QUANTILES:
        rows[f"cover_{name}"] = (forecasts["actual"] <= forecasts[name]).astype(float)
    return rows.groupby(by, sort=False).mean()
