import pandas as pd
import pytest

from src.data import HOLDOUT_DAYS, build, day_columns, load_raw, select_items, validate
from tests.sample import INACTIVE_ITEM, LATE_ITEM, N_DAYS, NEW_ITEM, write_sample

# 18 items per store, of which NEW_ITEM and INACTIVE_ITEM don't qualify.
N_ELIGIBLE = 16


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("raw")
    write_sample(path)
    return path


@pytest.fixture(scope="session")
def raw(raw_dir):
    return load_raw(raw_dir, "CA_1")


@pytest.fixture(scope="session")
def built(raw_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "clean.parquet"
    build(raw_dir, out, n_items=N_ELIGIBLE)
    return pd.read_parquet(out)


@pytest.fixture
def clean(built):
    return built.copy()


def test_no_duplicate_item_days(clean):
    assert not clean.duplicated(["item_id", "date"]).any()


def test_no_date_gaps(clean):
    for _, dates in clean.groupby("item_id")["date"]:
        assert list(dates) == list(pd.date_range(dates.min(), clean["date"].max()))


def test_no_negative_sales(clean):
    assert (clean["units"] >= 0).all()


def test_values_match_raw_files(clean, raw):
    sales, calendar, prices = raw
    row = clean[(clean["item_id"] == "HOBBIES_1_002") & (clean["d"] == 200)].iloc[0]
    raw_sales = sales[sales["item_id"] == "HOBBIES_1_002"].iloc[0]
    raw_day = calendar[calendar["d"] == 200].iloc[0]
    raw_price = prices[
        (prices["item_id"] == "HOBBIES_1_002")
        & (prices["wm_yr_wk"] == raw_day["wm_yr_wk"])
    ].iloc[0]
    assert row["units"] == raw_sales["d_200"]
    assert row["date"] == raw_day["date"]
    assert row["snap"] == raw_day["snap_CA"]
    assert row["sell_price"] == raw_price["sell_price"]


def test_only_the_requested_store(clean):
    assert set(clean["store_id"]) == {"CA_1"}


def test_rows_before_first_price_are_dropped(clean):
    days = clean.groupby("item_id")["d"].agg(["min", "max"])
    assert days.loc[LATE_ITEM, "min"] == 71
    assert (days["min"].drop(LATE_ITEM) == 1).all()
    assert (days["max"] == N_DAYS).all()


def test_new_and_inactive_items_are_not_selected(clean):
    assert clean["item_id"].nunique() == N_ELIGIBLE
    assert not {NEW_ITEM, INACTIVE_ITEM} & set(clean["item_id"])


def test_selection_ignores_holdout_sales(raw):
    sales, calendar, prices = raw
    before = select_items(sales, calendar, prices, n_items=8)
    changed = sales.copy()
    holdout = day_columns(sales)[-HOLDOUT_DAYS:]
    changed[holdout] = 0
    changed.loc[changed["item_id"] == INACTIVE_ITEM, holdout] = 1000
    assert select_items(changed, calendar, prices, n_items=8) == before


def test_selection_covers_departments_and_is_repeatable(raw):
    first = select_items(*raw, n_items=8)
    assert len(set(first)) == 8
    assert {item.rsplit("_", 1)[0] for item in first} == set(raw[0]["dept_id"])
    assert select_items(*raw, n_items=8) == first


def test_too_many_items_is_an_error(raw):
    with pytest.raises(ValueError, match="only 16 qualify"):
        select_items(*raw, n_items=N_ELIGIBLE + 1)


def test_validate_catches_duplicates(clean):
    with pytest.raises(ValueError, match="duplicate"):
        validate(pd.concat([clean, clean.iloc[[5]]]))


def test_validate_catches_date_gaps(clean):
    with pytest.raises(ValueError, match="date gaps"):
        validate(clean.drop(index=5))


def test_validate_catches_negative_sales(clean):
    clean.loc[5, "units"] = -1
    with pytest.raises(ValueError, match="negative"):
        validate(clean)


def test_validate_catches_missing_prices(clean):
    clean.loc[5, "sell_price"] = None
    with pytest.raises(ValueError, match="no sell_price"):
        validate(clean)


def test_missing_raw_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="calendar.csv"):
        load_raw(tmp_path, "CA_1")
