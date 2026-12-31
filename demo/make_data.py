"""Make up the sales data for the public demo, and forecast it with the real pipeline.

    python -m demo.make_data

M5 data can't be published, so nothing here is copied or estimated from it. Only the file format,
the department names and the style of the item names are the same. Writes demo/data/*.parquet,
which are in git so that the demo doesn't have to train a model when it starts.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import CALENDAR_FILE, PRICES_FILE, SALES_FILE, build

FOLDER = Path(__file__).parent / "data"
STORE, STATE = "DEMO_1", "CA"
N_ITEMS = 100
START, N_WEEKS = "2023-12-30", 156  # three years of weeks from Saturday to Friday
# Items, typical daily sales and typical price of each department. All invented.
DEPTS = {
    "FOODS_1": (12, 1.2, 3.5),
    "FOODS_2": (16, 1.6, 4.0),
    "FOODS_3": (30, 2.4, 3.0),
    "HOBBIES_1": (15, 0.9, 7.0),
    "HOBBIES_2": (7, 0.4, 3.0),
    "HOUSEHOLD_1": (18, 1.1, 5.5),
    "HOUSEHOLD_2": (18, 0.5, 6.5),
}
WEEKDAYS = np.array([1.3, 1.35, 0.95, 0.85, 0.85, 0.85, 1.0])  # from Saturday
EVENTS = {"02-08": "SuperBowl", "07-04": "IndependenceDay", "11-27": "Thanksgiving"}
EVENTS |= {"12-25": "Christmas"}


def make_calendar():
    dates = pd.date_range(START, periods=7 * N_WEEKS)
    calendar = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": np.arange(len(dates)) // 7 + 1,
            "weekday": dates.day_name(),
            "month": dates.month,
            "year": dates.year,
            "d": [f"d_{day}" for day in range(1, len(dates) + 1)],
            "event_name_1": dates.strftime("%m-%d").map(EVENTS),
            "event_type_1": None,
            "event_name_2": None,
            "event_type_2": None,
            f"snap_{STATE}": (dates.day <= 10).astype(int),
        }
    )
    calendar.loc[calendar["event_name_1"].notna(), "event_type_1"] = "National"
    return calendar


def make_raw(seed=0):
    """Return invented sales, calendar and prices as they would be in the M5 files."""
    rng = np.random.default_rng(seed)
    calendar = make_calendar()
    days = len(calendar)
    season = np.arange(days) / 365.25 * 2 * np.pi
    event = calendar["event_name_1"].notna().to_numpy()
    snap = calendar[f"snap_{STATE}"].to_numpy()
    sales, prices = [], []
    for dept, (n_items, typical, price) in DEPTS.items():
        food = dept.startswith("FOODS")
        for number in range(1, n_items + 1):
            item = f"{dept}_{number:03d}"
            usual = round(price * rng.lognormal(0, 0.45), 2)
            # Now and then a few weeks on offer, when more is sold.
            offer = np.repeat(rng.random(N_WEEKS // 3) < 0.08, 3)
            weekly_price = np.where(offer, round(0.85 * usual, 2), usual)
            # Demand drifts slowly, so recent weeks say more than old ones.
            drift = np.zeros(N_WEEKS)
            for week in range(1, N_WEEKS):
                drift[week] = 0.95 * drift[week - 1] + rng.normal(0, 0.09)
            mean = typical * rng.lognormal(0, 0.8) * np.tile(WEEKDAYS, N_WEEKS)
            mean *= np.exp(np.repeat(drift, 7) + 0.12 * np.sin(season + rng.uniform(0, 6.28)))
            mean *= np.where(np.repeat(offer, 7), 1.35, 1) * np.where(event, 0.8, 1)
            mean *= np.where(snap & food, 1.15, 1)
            # More spread than a Poisson, as in real shops.
            units = rng.poisson(mean * rng.gamma(3, 1 / 3, days))
            sales.append(
                {
                    "item_id": item,
                    "dept_id": dept,
                    "cat_id": dept.split("_")[0],
                    "store_id": STORE,
                    "state_id": STATE,
                    **dict(zip(calendar["d"], units)),
                }
            )
            prices += [(STORE, item, week, p) for week, p in enumerate(weekly_price, start=1)]
    columns = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
    return pd.DataFrame(sales), calendar, pd.DataFrame(prices, columns=columns)


def make_clean(out):
    """Build the clean table with the same code as for the real data."""
    with tempfile.TemporaryDirectory() as folder:
        for table, name in zip(make_raw(), (SALES_FILE, CALENDAR_FILE, PRICES_FILE)):
            table.to_csv(Path(folder) / name, index=False)
        return build(folder, out, store=STORE, n_items=N_ITEMS)


def main():
    make_clean(FOLDER / "clean.parquet")
    with tempfile.TemporaryDirectory() as folder:
        files = {
            "--data": FOLDER / "clean.parquet",
            "--out": FOLDER / "forecasts.parquet",
            "--past-out": FOLDER / "past_forecasts.parquet",
            "--models-dir": Path(folder) / "models",
            "--tracking-uri": f"sqlite:///{folder}/mlflow.db",
        }
        options = [str(part) for pair in files.items() for part in pair]
        subprocess.run([sys.executable, "-m", "src.forecast", *options], check=True)


if __name__ == "__main__":
    main()
