"""Build the clean daily demand table from the raw M5 files.

    python -m src.data

Reads sales_train_evaluation.csv, calendar.csv and sell_prices.csv from
data/raw and writes data/clean.parquet, with one row per item per day.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SALES_FILE = "sales_train_evaluation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"

ITEM_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
EVENT_COLS = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]

# The last 8 weeks are kept for the Day 2 backtest, so they can't influence
# which items are chosen.
HOLDOUT_DAYS = 56
MIN_HISTORY_DAYS = 365
RECENT_DAYS = 28


def load_raw(raw_dir, store):
    """Read the three M5 files, keeping only the rows for one store."""
    raw_dir = Path(raw_dir)
    missing = [
        name
        for name in (SALES_FILE, CALENDAR_FILE, PRICES_FILE)
        if not (raw_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing from {raw_dir}: {', '.join(missing)}")

    sales = pd.read_csv(raw_dir / SALES_FILE)
    sales = sales[sales["store_id"] == store].reset_index(drop=True)
    if sales.empty:
        raise ValueError(f"No sales rows for store {store}")

    # sell_prices.csv has almost 7 million rows, so filter it chunk by chunk.
    chunks = pd.read_csv(raw_dir / PRICES_FILE, chunksize=1_000_000)
    prices = pd.concat(
        [chunk[chunk["store_id"] == store] for chunk in chunks], ignore_index=True
    )

    calendar = pd.read_csv(raw_dir / CALENDAR_FILE, parse_dates=["date"])
    calendar["d"] = calendar["d"].str.removeprefix("d_").astype(int)
    return sales, calendar, prices


def day_columns(sales):
    """Return the d_1, d_2, ... columns in day order."""
    cols = [c for c in sales.columns if c.startswith("d_")]
    return sorted(cols, key=lambda c: int(c.removeprefix("d_")))


def select_items(sales, calendar, prices, n_items, holdout_days=HOLDOUT_DAYS, seed=0):
    """Choose items using only the days before the holdout.

    An item is eligible if it was first priced at least a year before the
    holdout starts and sold at least once in the last four training weeks. The
    sample is random within each department, in proportion to the number of
    eligible items, so slow sellers are represented as well as fast ones.
    """
    train_cols = day_columns(sales)[:-holdout_days]
    if len(train_cols) < MIN_HISTORY_DAYS:
        raise ValueError("Not enough training days before the holdout")
    last_train_day = int(train_cols[-1].removeprefix("d_"))

    first_day_of_week = calendar.groupby("wm_yr_wk")["d"].min()
    first_priced = prices.groupby("item_id")["wm_yr_wk"].min().map(first_day_of_week)
    has_history = (
        sales["item_id"].map(first_priced) <= last_train_day - MIN_HISTORY_DAYS + 1
    )
    is_active = sales[train_cols[-RECENT_DAYS:]].sum(axis=1) > 0
    eligible = sales.loc[has_history & is_active, ["item_id", "dept_id"]]
    if len(eligible) < n_items:
        raise ValueError(f"Asked for {n_items} items but only {len(eligible)} qualify")

    # Largest-remainder rounding makes the department counts add up to n_items.
    share = eligible["dept_id"].value_counts().sort_index() * n_items / len(eligible)
    counts = np.floor(share).astype(int)
    leftover = n_items - counts.sum()
    counts[(share - counts).nlargest(leftover).index] += 1

    chosen = [
        group.sort_values("item_id").sample(counts[dept], random_state=seed)
        for dept, group in eligible.groupby("dept_id")
    ]
    return sorted(pd.concat(chosen)["item_id"])


def reshape(sales, calendar, prices):
    """Return one row per item per day, from each item's first priced day."""
    long = sales.melt(
        id_vars=ITEM_COLS,
        value_vars=day_columns(sales),
        var_name="d",
        value_name="units",
    )
    long["d"] = long["d"].str.removeprefix("d_").astype(int)

    state = sales["state_id"].iloc[0]
    calendar = calendar.rename(columns={f"snap_{state}": "snap"})
    calendar = calendar[
        ["d", "date", "wm_yr_wk", "weekday", "month", "year", *EVENT_COLS, "snap"]
    ]
    long = long.merge(calendar, on="d", how="left", validate="many_to_one")
    long = long.merge(
        prices[["item_id", "wm_yr_wk", "sell_price"]],
        on=["item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )

    # Before its first price an item wasn't on sale, so its zeros aren't demand.
    first_priced = (
        long[long["sell_price"].notna()].groupby("item_id")["d"].min().rename("first")
    )
    long = long[long["d"] >= long["item_id"].map(first_priced)]

    first_cols = ["item_id", "date", "units", "sell_price"]
    long = long[first_cols + [c for c in long.columns if c not in first_cols]]
    return long.sort_values(["item_id", "date"], ignore_index=True)


def validate(clean):
    """Raise ValueError listing every problem found in the clean table."""
    problems = []
    if clean.empty:
        raise ValueError("Clean data is empty")

    required = ["item_id", "date", "units", "sell_price"]
    nulls = clean[required].isna().sum()
    for col, count in nulls[nulls > 0].items():
        problems.append(f"{count} rows with no {col}")

    duplicates = clean.duplicated(["item_id", "date"]).sum()
    if duplicates:
        problems.append(f"{duplicates} duplicate item-days")

    # Every item should run without a break to the last date in the table.
    dates = clean.groupby("item_id")["date"].agg(["min", "nunique"])
    expected = (clean["date"].max() - dates["min"]).dt.days + 1
    gaps = (dates["nunique"] != expected).sum()
    if gaps:
        problems.append(f"{gaps} items with date gaps")

    negative = (clean["units"] < 0).sum()
    if negative:
        problems.append(f"{negative} rows with negative sales")

    bad_prices = (clean["sell_price"] <= 0).sum()
    if bad_prices:
        problems.append(f"{bad_prices} rows with a price of zero or less")

    if problems:
        raise ValueError("Clean data failed checks: " + "; ".join(problems))


def build(raw_dir, out, store="CA_1", n_items=100, holdout_days=HOLDOUT_DAYS, seed=0):
    """Build, check and save the clean table, then return it."""
    sales, calendar, prices = load_raw(raw_dir, store)
    items = select_items(sales, calendar, prices, n_items, holdout_days, seed)
    clean = reshape(
        sales[sales["item_id"].isin(items)],
        calendar,
        prices[prices["item_id"].isin(items)],
    )
    validate(clean)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(out, index=False)
    return clean


def main():
    parser = argparse.ArgumentParser(description="Build the clean M5 demand table.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out", default="data/clean.parquet")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--n-items", type=int, default=100)
    parser.add_argument("--holdout-days", type=int, default=HOLDOUT_DAYS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.holdout_days < 1 or args.n_items < 1:
        parser.error("--holdout-days and --n-items must be at least 1")

    try:
        clean = build(**vars(args))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(
        f"Wrote {len(clean):,} rows for {clean['item_id'].nunique()} items, "
        f"{clean['date'].min():%Y-%m-%d} to {clean['date'].max():%Y-%m-%d}, "
        f"to {args.out}"
    )


if __name__ == "__main__":
    main()
