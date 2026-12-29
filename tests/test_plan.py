from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.optimize import Infeasible, expected_costs, optimize_orders
from src.plan import (
    SUPPLIERS,
    Constraints,
    Week,
    assign_suppliers,
    change_report,
    fits,
    load_week,
    most_fill,
    plan_report,
    planned_fill,
    solve,
    spend_by_supplier,
)
from src.simulate import OPTIMIZER, run
from tests.test_optimize import problem
from tests.test_simulate import clean, forecasts  # noqa: F401, fixtures


def make_week(seed=0, n_items=30):
    """Return a week whose budget is 80% of what unlimited orders cost."""
    stock, costs, demand = problem(seed, n_items)
    spend = (optimize_orders(stock, costs, demand).orders * costs["unit_cost"]).sum()
    return Week(
        date=pd.Timestamp("2016-05-15"),
        stock=stock,
        costs=costs,
        demand=demand,
        supplier=assign_suppliers(stock.index),
        limits=Constraints(budget=0.8 * spend),
    )


@pytest.mark.parametrize("seed", range(5))
def test_a_supplier_cap_moves_spend_to_the_others(seed):
    week = make_week(seed)
    before = solve(week, week.limits)
    spend = spend_by_supplier(week, before.orders)
    capped = week.limits.with_cap("S2", 0.5 * spend["S2"])
    after = solve(week, capped, before.orders)
    now = spend_by_supplier(week, after.orders)
    assert now["S2"] <= 0.5 * spend["S2"] + 1e-6
    assert now.sum() <= week.limits.budget + 1e-6
    # The budget was tight, so what S2 loses is worth spending elsewhere.
    assert now.drop("S2").sum() > spend.drop("S2").sum()
    assert after.expected_cost > before.expected_cost
    assert after.expected_cost == pytest.approx(
        sum(expected_costs(after.orders, week.stock, week.costs, week.demand))
    )


def test_a_cap_of_zero_orders_nothing_from_that_supplier():
    week = make_week()
    orders = solve(week, Constraints(supplier_caps={"S1": 0})).orders
    assert (orders[week.supplier == "S1"] == 0).all()
    assert (orders[week.supplier != "S1"] > 0).any()


def test_a_cap_that_never_binds_changes_no_order():
    week = make_week()
    before = solve(week, week.limits)
    limits = week.limits.with_cap("S2", 200_000)
    after = solve(week, limits, before.orders)
    assert (after.orders == before.orders).all()
    assert "No orders change" in change_report(week, before, after, limits)


def test_current_orders_are_kept_only_if_they_are_allowed_and_as_cheap():
    week = make_week()
    best = solve(week, week.limits)
    assert solve(week, week.limits, best.orders * 0).orders.equals(best.orders)
    tighter = replace(week.limits, budget=week.limits.budget / 2)
    assert not fits(week, best.orders, tighter)
    assert fits(week, solve(week, tighter, best.orders).orders, tighter)


def test_a_minimum_fill_is_met_at_a_higher_cost():
    week = make_week()
    before = solve(week, week.limits)
    now, most = planned_fill(week, before.orders), most_fill(week, week.limits)
    assert now < most < 1
    limits = replace(week.limits, min_fill=(now + most) / 2)
    after = solve(week, limits, before.orders)
    assert fits(week, after.orders, limits)
    assert after.expected_cost > before.expected_cost
    assert 0 <= after.gap <= 0.005
    assert "required" in plan_report(week, limits, after)


def test_a_minimum_fill_already_met_changes_nothing():
    week = make_week()
    before = solve(week, week.limits)
    limits = replace(week.limits, min_fill=planned_fill(week, before.orders) - 0.01)
    assert solve(week, limits, before.orders).orders.equals(before.orders)


def test_an_impossible_fill_names_the_highest_possible_one():
    week = make_week()
    with pytest.raises(Infeasible, match="At most .* the minimum is 99.9%") as error:
        solve(week, replace(week.limits, min_fill=0.999))
    most = float(str(error.value).split("At most ")[1].split("%")[0]) / 100
    assert most == pytest.approx(most_fill(week, week.limits), abs=0.001)
    assert most <= most_fill(week, week.limits)
    # A tighter cap can also make an earlier minimum impossible. The message names it,
    # because it may have been set several requests ago.
    solve(week, Constraints(min_fill=0.999))
    with pytest.raises(Infeasible, match="filled with the S1 cap at \\$0.00, and the minimum"):
        solve(week, Constraints(supplier_caps={"S1": 0}, min_fill=0.999))


def test_bad_supplier_caps_are_an_error():
    week = make_week()
    with pytest.raises(ValueError, match="No items from supplier S9"):
        solve(week, Constraints(supplier_caps={"S9": 10}))
    with pytest.raises(ValueError, match="cap for S1 must be zero or more"):
        solve(week, Constraints(supplier_caps={"S1": -1}))
    with pytest.raises(ValueError, match="supplier must list the same items"):
        optimize_orders(week.stock, week.costs, week.demand, supplier_caps={"S1": 1})


def test_every_supplier_gets_a_similar_number_of_items():
    items = pd.Index([f"item_{i}" for i in range(100)])
    supplier = assign_suppliers(items)
    assert supplier.equals(assign_suppliers(items))
    assert sorted(supplier.value_counts()) == [33, 33, 34]
    assert set(supplier) == set(SUPPLIERS)


def test_the_week_continues_the_simulation(clean, forecasts):
    week = load_week(clean, forecasts)
    results = run(clean, forecasts)
    last = results[
        (results["limits"] == "limits at 80%")
        & (results["policy"] == OPTIMIZER)
        & (results["forecast_date"] == week.date)
    ].set_index("item_id")
    assert week.date == forecasts["forecast_date"].max()
    assert (week.stock == last["stock"]).all()
    plan = solve(week, week.limits)
    assert plan.expected_cost == pytest.approx(
        last["planned_short_cost"].iloc[0] + last["planned_hold_cost"].iloc[0]
    )


def test_the_week_ignores_sales_after_its_date(clean, forecasts):
    date = sorted(forecasts["forecast_date"].unique())[1]
    later = forecasts["forecast_date"] >= date
    changed = forecasts.assign(actual=forecasts["actual"].where(~later, 999))
    one, other = load_week(clean, forecasts, date), load_week(clean, changed, date)
    assert one.stock.equals(other.stock)
    assert np.isclose(
        solve(one, one.limits).expected_cost, solve(other, other.limits).expected_cost
    )


def test_an_unknown_date_is_an_error(clean, forecasts):
    with pytest.raises(ValueError, match="No forecasts for 1999-01-01"):
        load_week(clean, forecasts, "1999-01-01")
