"""Write a small synthetic dataset in the M5 file format.

    python -m tests.sample data/sample

The numbers are random. No real M5 data is included.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_DAYS = 500
CALENDAR_DAYS = 528  # like M5, the calendar runs 28 days past the sales
STORES = ["CA_1", "TX_1"]
DEPTS = {"FOODS_1": 8, "HOBBIES_1": 4, "HOUSEHOLD_1": 6}

# Items with a known quirk, used by the tests.
LATE_ITEM = "FOODS_1_001"  # first priced in week 11
NEW_ITEM = "FOODS_1_002"  # first priced too late to have a year of history
INACTIVE_ITEM = "FOODS_1_003"  # stops selling before the holdout


def make_calendar():
    dates = pd.date_range("2011-01-29", periods=CALENDAR_DAYS)
    week = np.arange(CALENDAR_DAYS) // 7
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": 11101 + week // 52 * 100 + week % 52,
            "weekday": dates.day_name(),
            "wday": np.arange(CALENDAR_DAYS) % 7 + 1,
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{i}" for i in range(1, CALENDAR_DAYS + 1)],
            "event_name_1": None,
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            "snap_CA": (dates.day <= 10).astype(int),
            "snap_TX": (dates.day % 2 == 0).astype(int),
            "snap_WI": 0,
        }
    )
    calendar.loc[8, ["event_name_1", "event_type_1"]] = ["SuperBowl", "Sporting"]
    return calendar


def make_sample(seed=0):
    """Return sales, calendar and prices as they appear in the raw files."""
    rng = np.random.default_rng(seed)
    calendar = make_calendar()
    weeks = calendar["wm_yr_wk"].unique()
    sales_rows, price_rows = [], []
    for store in STORES:
        for dept, n_items in DEPTS.items():
            for i in range(1, n_items + 1):
                item = f"{dept}_{i:03d}"
                first_week = {LATE_ITEM: 10, NEW_ITEM: 40}.get(item, 0)
                units = rng.poisson(rng.uniform(0.5, 5), N_DAYS)
                units[: first_week * 7] = 0
                if item == INACTIVE_ITEM:
                    units[400:] = 0
                sales_rows.append(
                    {
                        "id": f"{item}_{store}_evaluation",
                        "item_id": item,
                        "dept_id": dept,
                        "cat_id": dept.split("_")[0],
                        "store_id": store,
                        "state_id": store.split("_")[0],
                        **{f"d_{d}": u for d, u in enumerate(units, start=1)},
                    }
                )
                price = round(rng.uniform(1, 20), 2)
                price_rows += [(store, item, w, price) for w in weeks[first_week:]]
    prices = pd.DataFrame(
        price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]
    )
    return pd.DataFrame(sales_rows), calendar, prices


def write_sample(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sales, calendar, prices = make_sample()
    sales.to_csv(out_dir / "sales_train_evaluation.csv", index=False)
    calendar.to_csv(out_dir / "calendar.csv", index=False)
    prices.to_csv(out_dir / "sell_prices.csv", index=False)


if __name__ == "__main__":
    write_sample(sys.argv[1])
