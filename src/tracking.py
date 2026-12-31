"""Forecast error week by week, against the baseline, for the app.

Only looks at weeks that had ended by a given date, as someone planning on that date would.
"""

import pandas as pd

from src.backtest import HORIZON_DAYS, QUANTILES, score
from src.baseline import with_errors

MODEL, BASELINE = "Model", "Baseline"


def ended(forecasts, date):
    """Return the forecasts whose week had ended by `date`, so that its sales were known."""
    finished = forecasts["forecast_date"] + pd.Timedelta(days=HORIZON_DAYS) <= date
    return forecasts[finished]


def error_by_week(units, forecasts, date):
    """Return mean pinball loss and coverage for each ended week, for the model and baseline.

    `units` has daily sales by item, and `forecasts` the columns that src.forecast writes. Both
    are scored on the same items, so an item too new for the baseline is left out that week.
    """
    model = ended(forecasts, date)
    keys = ["forecast_date", "item_id"]
    base = pd.DataFrame(
        {name: wide.stack() for name, wide in with_errors(units).items()}
    ).rename_axis(keys)
    base = model[[*keys, "actual"]].merge(base.dropna().reset_index(), on=keys)
    model = model.merge(base[keys], on=keys)
    both = pd.concat(
        [model.assign(model=MODEL), base.assign(model=BASELINE)], ignore_index=True
    )
    scores = score(both, ["forecast_date", "model"]).reset_index()
    return scores.sort_values(["forecast_date", "model"], ignore_index=True)


def item_history(forecasts, item, date, weeks=26):
    """Return an item's forecasts and actual sales for its last ended weeks."""
    mine = ended(forecasts, date)
    mine = mine[mine["item_id"] == item].sort_values("forecast_date").tail(weeks)
    return mine[["forecast_date", *QUANTILES, "actual"]].reset_index(drop=True)
