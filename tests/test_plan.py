from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.optimize import Infeasible, demand_scenarios, expected_costs, optimize_orders
from src.plan import (
    SUPPLIERS,
    Constraints,
    MinimumClash,
    Week,
    assign_suppliers,
    change_report,
    fits,
    kept_cost,
    load_week,
    minimum_effect,
    minimums_cost,
    most_fill,
    overstock,
    plan_report,
    planned_fill,
    solve,
    spend_by_supplier,
    with_changes,
)
from src.simulate import OPTIMIZER, run
from tests.test_optimize import problem_forecasts
from tests.test_simulate import clean, forecasts  # noqa: F401, fixtures


def make_week(seed=0, n_items=30):
    """Return a week whose budget is 80% of what unlimited orders cost."""
    stock, costs, forecast = problem_forecasts(seed, n_items)
    demand = demand_scenarios(forecast)
    spend = (optimize_orders(stock, costs, demand).orders * costs["unit_cost"]).sum()
    return Week(
        date=pd.Timestamp("2016-05-15"),
        stock=stock,
        costs=costs,
        forecast=forecast,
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


def test_overstock_uses_the_stock_first_and_is_never_more_than_the_order():
    week = make_week(n_items=4)
    items = week.stock.index
    week = replace(
        week,
        stock=pd.Series([0, 6, 20, 0], index=items),
        demand=pd.DataFrame(np.full((4, 20), 10.0), index=items),
    )
    # Short by 1, 3 beyond demand, already 10 beyond without the order, exactly enough.
    orders = pd.Series([9, 7, 5, 10], index=items)
    assert overstock(week, orders).tolist() == [0, 3, 5, 0]


def test_a_minimum_is_met_and_its_overstock_is_called_out():
    week = make_week()
    before = solve(week, week.limits)
    dollars = round(1.5 * spend_by_supplier(week, before.orders)["S1"], 2)
    limits = replace(week.limits, min_spend={"S1": dollars})
    after = solve(week, limits, before.orders)
    assert spend_by_supplier(week, after.orders)["S1"] >= dollars - 1e-6
    assert after.expected_cost > before.expected_cost
    assert after.without_minimums.equals(before.orders)
    units, cost, more_units, more_cost = minimum_effect(week, after, week.supplier == "S1")
    assert 0 < more_units <= units
    assert 0 < more_cost <= cost
    report = change_report(week, before, after, limits)
    added = after.expected_cost - before.expected_cost
    assert f"The supplier minimums add ${added:,.2f} of that" in report
    assert f"Overstock from S1: {units} units, ${cost:,.2f} at cost" in report
    assert f"Its minimum causes {more_units} units, ${more_cost:,.2f} of it" in report


def test_the_cost_of_a_minimum_leaves_out_the_forecast_change():
    week = make_week()
    before = solve(week, week.limits)
    item = before.orders.idxmax()
    changed = replace(week.limits, forecast_changes={item: -30})
    dollars = round(1.5 * spend_by_supplier(week, before.orders)["S1"], 2)
    after = solve(week, replace(changed, min_spend={"S1": dollars}), before.orders)
    added = after.expected_cost - solve(week, changed).expected_cost
    assert minimums_cost(with_changes(week, changed), after) == pytest.approx(added)
    assert added != pytest.approx(after.expected_cost - before.expected_cost)


def test_a_minimum_that_is_already_met_adds_nothing():
    week = make_week()
    before = solve(week, week.limits)
    limits = replace(week.limits, min_units={"S1": 1})
    after = solve(week, limits, before.orders)
    assert after.orders.equals(before.orders)
    assert "Its minimum adds nothing to it" in plan_report(week, limits, after)


def test_a_clash_gives_the_smallest_overrun_of_each_limit():
    week = make_week()
    budget = week.limits.budget
    limits = replace(week.limits.with_cap("S1", 200), min_spend={"S1": budget + 50})
    with pytest.raises(MinimumClash) as error:
        solve(week, limits)
    over = error.value.over
    assert set(over) == {"budget", "S1"}
    assert 50 <= over["budget"] < 60
    assert over["S1"] == pytest.approx(over["budget"] + budget - 200, abs=0.02)
    agreed = replace(limits, over=over)
    after = solve(week, agreed)
    assert fits(week, after.orders, agreed)
    assert not fits(week, after.orders, limits)
    # A cent less isn't enough, so the overrun really is the smallest.
    with pytest.raises(MinimumClash):
        solve(week, replace(limits, over={**over, "budget": 50 - 0.01}))
    assert plan_report(week, agreed, after).count("OVER by $") == 2


def test_an_impossible_fill_is_not_blamed_on_a_minimum():
    week = make_week()
    limits = replace(week.limits, min_fill=0.999, min_units={"S1": 5})
    with pytest.raises(Infeasible, match="At most") as error:
        solve(week, limits)
    assert not isinstance(error.value, MinimumClash)


def test_a_forecast_change_moves_one_item_and_does_not_add_up():
    week = make_week()
    item = week.demand.mean(axis=1).idxmax()
    limits = replace(week.limits, forecast_changes={item: -50})
    lower = with_changes(week, limits)
    assert lower.demand.loc[item].mean() == pytest.approx(week.demand.loc[item].mean() / 2, rel=0.1)
    assert lower.demand.drop(item).equals(week.demand.drop(item))
    assert with_changes(lower, limits).demand.equals(lower.demand)
    assert with_changes(lower, week.limits).demand.equals(week.demand)
    before = solve(week, week.limits)
    after = solve(week, limits, before.orders)
    assert after.orders[item] < before.orders[item]
    assert after.expected_cost <= kept_cost(week, before, limits) + 1e-6
    with pytest.raises(ValueError, match="no item nothing"):
        solve(week, replace(week.limits, forecast_changes={"nothing": 5}))
