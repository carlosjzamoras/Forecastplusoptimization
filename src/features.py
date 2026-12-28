"""Build the model's features, with one row per item and weekly forecast date.

Sales and price features use only days up to the forecast date. The calendar
features describe the target week, because dates, events and SNAP days are
known in advance.
"""

import pandas as pd

from src.backtest import HORIZON_DAYS, daily_units, next_week_units, weekly_dates
from src.baseline import four_week_average

PRICE_AVERAGE_DAYS = 91
CATEGORIES = ["item_id", "dept_id", "cat_id"]
FEATURES = [
    *CATEGORIES,
    "units_7d",
    "weekly_avg_4w",
    "weekly_avg_13w",
    "weekly_std_52w",
    "daily_std_28d",
    "zero_share_28d",
    "price",
    "price_vs_13w",
    "month",
    "event_days",
    "snap_days",
]


def sales_features(units):
    """Return each sales feature as a table of dates by items."""
    last_week = units.rolling(HORIZON_DAYS).sum()
    # Every 7th day going back a year, so the weeks in the spread don't overlap.
    last_year = pd.concat([last_week.shift(HORIZON_DAYS * k) for k in range(52)])
    return {
        "units_7d": last_week,
        # Four times this is the 28-day total, so that isn't a separate feature.
        "weekly_avg_4w": four_week_average(units),
        "weekly_avg_13w": units.rolling(91).sum() / 13,
        "weekly_std_52w": last_year.groupby(level="date").std(),
        "daily_std_28d": units.rolling(28).std(),
        "zero_share_28d": (units == 0).where(units.notna()).rolling(28).mean(),
    }


def price_features(clean):
    """Return the latest price, and its ratio to the 13-week average price."""
    price = clean.pivot(index="date", columns="item_id", values="sell_price")
    average = price.rolling(PRICE_AVERAGE_DAYS, min_periods=1).mean()
    return {"price": price, "price_vs_13w": price / average}


def calendar_features(clean):
    """Return the month, event days and SNAP days of the week after each date."""
    days = clean.drop_duplicates("date").set_index("date").sort_index()
    daily = pd.DataFrame(
        {"event_days": days["event_name_1"].notna(), "snap_days": days["snap"]}
    ).astype(float)
    week = next_week_units(daily)
    week["month"] = (week.index + pd.Timedelta(days=1)).month
    return week


def build_features(clean):
    """Return the features and target for every weekly date.

    `target` is NaN on the last date, whose week hasn't happened yet. An item's
    rows start once it has the 28 days of sales that the averages need.
    """
    units = daily_units(clean)
    weeks = weekly_dates(units)
    wide = {
        **sales_features(units),
        **price_features(clean),
        "target": next_week_units(units),
    }
    table = pd.DataFrame(
        {name: values.loc[weeks].stack(future_stack=True) for name, values in wide.items()}
    )
    table = table.rename_axis(["forecast_date", "item_id"]).reset_index()
    table = table[table["weekly_avg_4w"].notna()]
    items = clean[CATEGORIES].drop_duplicates()
    table = table.merge(items, on="item_id", validate="many_to_one")
    table = table.merge(
        calendar_features(clean), left_on="forecast_date", right_index=True
    )
    for name in CATEGORIES:
        table[name] = table[name].astype("category")
    return table[["forecast_date", *FEATURES, "target"]].reset_index(drop=True)
