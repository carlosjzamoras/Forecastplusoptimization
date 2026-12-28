import numpy as np
import pandas as pd
import pytest

from src import simulate
from src.backtest import backtest_dates, daily_units, next_week_units
from src.optimize import item_costs
from src.simulate import (
    FORECAST,
    LIMIT_SHARES,
    OPTIMIZER,
    RULE,
    VERSIONS,
    check_orders,
    compare_versions,
    fit_to_limits,
    high_end,
    report,
    rule_target,
    run,
    summarize,
    version_report,
)

N_DAYS = 500
KEYS = ["limits", "policy", "forecast_date", "item_id"]


@pytest.fixture(scope="module")
def clean():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2015-01-01", periods=N_DAYS, name="date")
    parts = [
        pd.DataFrame(
            {
                "item_id": f"item_{i}",
                "date": dates,
                "units": rng.poisson(mean, N_DAYS),
                "sell_price": 2.0 + 3 * i,
            }
        )
        for i, mean in enumerate((0.1, 1, 5, 9))
    ]
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def forecasts(clean):
    units = daily_units(clean)
    actual = next_week_units(units).loc[backtest_dates(units)].stack().rename("actual")
    table = actual.rename_axis(["forecast_date", "item_id"]).reset_index()
    mean = table.groupby("item_id")["actual"].transform("mean")
    return table.assign(q50=mean, q80=mean * 1.3 + 0.5, q95=mean * 1.6 + 1)


@pytest.fixture(scope="module")
def results(clean, forecasts):
    return run(clean, forecasts)


def test_every_way_of_ordering_covers_every_week(results):
    assert len(results) == len(LIMIT_SHARES) * 3 * 8 * 4
    assert not results.duplicated(KEYS).any()


def test_all_orders_stay_within_the_limits(results):
    totals = results.groupby(KEYS[:3]).agg(
        spend=("spend", "sum"),
        units=("order", "sum"),
        budget=("budget", "first"),
        capacity=("capacity", "first"),
    )
    limited = totals.dropna()
    assert len(limited) == 2 * 3 * 8
    assert (limited["spend"] <= limited["budget"] + 1e-4).all()
    assert (limited["units"] <= limited["capacity"] + 1e-4).all()
    # Otherwise this test would pass without any limit mattering.
    assert (limited["units"] > limited["capacity"] - 1).any()


def test_stock_carries_over_and_costs_add_up(results):
    for _, item in results.groupby(["limits", "policy", "item_id"]):
        assert list(item["stock"].iloc[1:]) == list(item["left"].iloc[:-1])
    balance = results["stock"] + results["order"] + results["short"] - results["left"]
    assert (balance == results["actual"]).all()
    assert (results["short"] * results["left"] == 0).all()
    first = results[results["forecast_date"] == results["forecast_date"].min()]
    assert (first.groupby("item_id")["stock"].nunique() == 1).all()


def test_without_limits_the_optimizer_only_follows_the_forecast(results):
    free = results[results["limits"] == "no limits"].set_index("policy")
    assert list(free.loc[OPTIMIZER, "order"]) == list(free.loc[FORECAST, "order"])


def test_orders_do_not_use_later_sales_or_prices(clean, forecasts, results):
    date = sorted(forecasts["forecast_date"].unique())[3]
    changed, later = clean.copy(), clean["date"] > date
    changed.loc[later, "units"] = 1000
    changed.loc[later, "sell_price"] = 99.0
    changed_forecasts = forecasts.copy()
    changed_forecasts.loc[forecasts["forecast_date"] >= date, "actual"] = 1000
    after = run(changed, changed_forecasts)
    known = results["forecast_date"] <= date
    columns = [*KEYS, "stock", "order", "spend"]
    pd.testing.assert_frame_equal(results.loc[known, columns], after.loc[known, columns])


def test_rule_target_by_hand():
    costs = item_costs(pd.Series({"a": 10.0}))
    # The 4 / 5.5 quantile of a normal distribution is 0.6046 deviations up.
    target = rule_target(pd.Series({"a": 20.0}), pd.Series({"a": 10.0}), costs)
    assert target["a"] == 26


def test_fit_to_limits_by_hand():
    wanted = pd.Series({"a": 10, "b": 5, "c": 1})
    cost = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0})
    assert fit_to_limits(wanted, cost, None, None).equals(wanted)
    # Half of each is 5, 2.5 and 0.5. The one unit left over goes to b.
    assert list(fit_to_limits(wanted, cost, 8, None)) == [5, 3, 0]
    assert list(fit_to_limits(wanted, cost, None, 8)) == [5, 3, 0]
    assert list(fit_to_limits(wanted, cost, 0, None)) == [0, 0, 0]


def test_check_orders_catches_broken_limits():
    orders, cost = pd.Series([2, 3]), pd.Series([1.0, 2.0])
    check_orders(orders, cost, 8, 5)
    with pytest.raises(ValueError, match="budget"):
        check_orders(orders, cost, 7.99, 5)
    with pytest.raises(ValueError, match="capacity"):
        check_orders(orders, cost, 8, 4)
    with pytest.raises(ValueError, match="whole"):
        check_orders(orders - 2.5, cost, None, None)


def test_summary_and_report(results):
    table = summarize(results)
    rows = results[(results["limits"] == "no limits") & (results["policy"] == RULE)]
    row = table.loc[("no limits", RULE)]
    assert row["cost"] == pytest.approx(rows["cost"].sum() / 8)
    assert row["vs rule"] == 0
    assert row["filled"] == pytest.approx(1 - rows["short"].sum() / rows["actual"].sum())
    text = report(results)
    assert "4 items x 8 weekly orders" in text
    assert all(limits in text for limits in LIMIT_SHARES)


def test_missing_forecasts_are_an_error(clean, forecasts):
    with pytest.raises(ValueError, match="one row per item and date"):
        simulate.run(clean, forecasts.iloc[1:])


def test_high_end_picks_the_right_columns(forecasts):
    table = forecasts.assign(tail=9.0, q95_raw=5.0, tail_raw=7.0)
    calibrated = forecasts["q95"]
    for version, (q95, tail) in {
        "neither": (5.0, None),
        "tail only": (5.0, 7.0),
        "calibration only": (calibrated, None),
        "both": (calibrated, 9.0),
    }.items():
        picked = high_end(table, version)
        assert (picked["q95"] == q95).all()
        assert ("tail" in picked) == (tail is not None)
        assert tail is None or (picked["tail"] == tail).all()


def test_each_correction_does_its_own_job(clean, forecasts):
    table = forecasts.assign(
        q95_raw=forecasts["q95"],
        tail_raw=forecasts["q95"] + 10,
        q95=forecasts["q95"] + 6,
        tail=forecasts["q95"] + 16,
    )
    options = {"hold_rate": 0.05}
    both = run(clean, high_end(table, "both"), **options)
    versions = compare_versions(clean, table, both, **options)
    assert len(versions) == len(VERSIONS) * len(LIMIT_SHARES)
    free = versions.xs("no limits", level="limits")
    actual = ["short_cost", "hold_cost", "cost"]
    # A larger spike raises the expected shortage, but not what is worth stocking.
    assert free.loc["tail only", actual].equals(free.loc["neither", actual].rename("tail only"))
    planned = free["planned_short_cost"]
    assert planned["tail only"] > planned["neither"]
    # A higher 0.95 forecast does change the orders.
    assert free.loc["calibration only", "hold_cost"] > free.loc["neither", "hold_cost"]
    assert free.loc["calibration only", "short_cost"] <= free.loc["neither", "short_cost"]
    text = version_report(versions)
    assert all(version in text for version in VERSIONS)
