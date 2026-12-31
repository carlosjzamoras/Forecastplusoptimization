"""The planner requests of 2026-12-29: quantile target, prices, lost revenue, one more unit, CSV."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import answers
from src.agent import apply_calls, names_left_out, read_questions
from src.answers import answer, target_answer, unit_gains
from src.evaluate import to_calls
from src.explain import build_facts
from src.llm import Call, Reply
from src.optimize import demand_at, demand_scenarios, limit_values, optimize_orders, planned_cost
from src.plan import (
    SELLING_PRICE,
    UNIT_COST,
    Constraints,
    MinimumClash,
    change_report,
    expected_profit,
    limit_arguments,
    lost_sales,
    ordinal,
    solve,
    target_orders,
    with_changes,
)
from tests.test_agent import FakeLLM, talk
from tests.test_plan import make_week


@pytest.fixture(scope="module")
def week():
    return make_week()


@pytest.fixture(scope="module")
def plan(week):
    return solve(week, week.limits)


def priced(week, item, dollars, which=UNIT_COST):
    return replace(week.limits, price_changes={(item, which): (dollars, "dollars")})


def test_the_curve_passes_through_the_forecasts(week):
    known = demand_at(week.forecast, [0.5, 0.8, 0.95])
    for column, name in enumerate(["q50", "q80", "q95"]):
        assert (known[column] - week.forecast[name]).abs().max() <= 0.5 + 1e-9
    between = demand_at(week.forecast, [0.9])[0]
    assert (known[1] <= between).all() and (between <= known[2]).all()


def test_ordinals():
    names = ["90th", "81st", "82nd", "83rd", "11th", "92.5th"]
    assert [ordinal(share) for share in (0.9, 0.81, 0.82, 0.83, 0.11, 0.925)] == names


def test_a_stock_target_is_met_for_every_item_or_says_what_it_takes(week, plan):
    limits = replace(week.limits, quantile=0.9)
    level = target_orders(week, limits)
    with pytest.raises(MinimumClash) as error:
        solve(week, limits, plan.orders)
    needed = (level * week.costs["unit_cost"]).sum() - week.limits.budget
    assert error.value.over == {"budget": pytest.approx(needed, abs=0.011)}
    agreed = replace(limits, over=error.value.over)
    after = solve(week, agreed, plan.orders)
    assert after.orders.equals(level.rename("order"))
    free = solve(week, Constraints(quantile=0.9))
    assert (free.orders >= level).all()
    # A target below what is worth stocking anyway changes nothing without limits.
    assert solve(week, Constraints(quantile=0.3)).expected_cost == pytest.approx(
        solve(week, Constraints()).expected_cost
    )


def test_a_target_and_a_supplier_minimum_hold_together(week, plan):
    spend = (plan.orders * week.costs["unit_cost"])[week.supplier == "S1"].sum()
    limits = Constraints(quantile=0.6, min_spend={"S1": round(3 * spend, 2)})
    after = solve(week, limits)
    assert (after.orders >= target_orders(week, limits)).all()
    assert (after.orders * week.costs["unit_cost"])[week.supplier == "S1"].sum() >= 3 * spend - 0.01
    assert after.without_minimums is not None


def test_the_value_of_the_target_lies_between_a_lower_and_a_higher_one(week):
    limits = limit_arguments(week, Constraints(quantile=0.95))
    worth = limit_values(week.stock, week.costs, week.demand, **limits)["floor"].sum()
    floor = limits["floor"]
    lower, now, higher = (
        optimize_orders(week.stock, week.costs, week.demand, floor=units).expected_cost
        for units in ((floor - 1).clip(lower=0), floor, floor + (floor > 0))
    )
    assert 0 < now - lower <= worth + 1e-6
    assert worth <= higher - now + 1e-6


def test_a_price_change_starts_from_the_first_price_and_does_not_add_up(week):
    item = week.stock.index[0]
    first = week.costs.loc[item]
    price = round(first["unit_cost"] + first["short_cost"], 2)
    limits = priced(week, item, 0.1)
    once = with_changes(week, limits)
    now = once.costs.loc[item]
    assert now["unit_cost"] == pytest.approx(first["unit_cost"] + 0.1)
    assert now["price"] == price
    assert now["short_cost"] == pytest.approx(price - now["unit_cost"])
    assert now["hold_cost"] / now["unit_cost"] == pytest.approx(
        first["hold_cost"] / first["unit_cost"]
    )
    pd.testing.assert_frame_equal(with_changes(once, limits).costs, once.costs)
    back = with_changes(once, week.limits).costs
    assert np.allclose(back[week.costs.columns], week.costs)
    sold = with_changes(week, priced(week, item, 1, SELLING_PRICE)).costs.loc[item]
    assert (sold["price"], sold["unit_cost"]) == (price + 1, first["unit_cost"])


def test_an_item_that_costs_more_than_it_sells_for_is_not_ordered(week, plan):
    item = plan.orders.idxmax()
    limits = priced(week, item, 100)
    after = solve(week, limits, plan.orders)
    assert plan.orders[item] > 0 and after.orders[item] == 0
    report = change_report(week, plan, after, limits)
    assert "so each unit sold loses" in report
    assert "With the new prices, the current orders would cost" in report
    assert "Expected profit on the week's sales goes from" in report
    # Every unit of a forced order is charged its loss.
    forced = solve(week, replace(limits, budget=None, quantile=0.8))
    costs = with_changes(week, limits).costs
    assert forced.expected_cost > costs.loc[item, "loss_cost"] * forced.orders[item] > 0
    facts = build_facts(week, plan, after, week.limits, limits)
    assert facts["expected_profit"].startswith("expected profit on the week's sales falls")
    assert facts[f"unit_cost_{item}"].startswith(f"the unit cost of {item} rises from $")


def test_a_price_cannot_fall_to_zero(week):
    item = week.stock.index[0]
    with pytest.raises(ValueError, match=f"The unit cost of {item} is .*zero or below"):
        solve(week, priced(week, item, -1000))


def test_profit_and_planned_cost_differ_by_a_constant(week, plan):
    """So the solver, which minimizes the cost, also chooses the highest profit."""
    now = with_changes(week, priced(week, plan.orders.idxmax(), 0.2))
    totals = [
        expected_profit(now, orders) + planned_cost(orders, now.stock, now.costs, now.demand)
        for orders in (plan.orders, plan.orders + 3, plan.orders * 0)
    ]
    assert totals == pytest.approx([totals[0]] * 3)


def test_lost_margin_is_the_shortage_cost(week, plan):
    now = with_changes(week, week.limits)
    units, revenue, margin = lost_sales(now, plan.orders)
    short = now.demand.sub(now.stock + plan.orders, axis=0).clip(lower=0).mean(axis=1)
    assert units == pytest.approx(short.sum())
    assert margin == pytest.approx((short * week.costs["short_cost"]).sum())
    assert revenue > margin


def test_the_target_comparison_changes_nothing_and_states_the_overrun(week, plan):
    text = target_answer(week, week.limits, plan, 0.9)
    with pytest.raises(MinimumClash) as error:
        solve(week, replace(week.limits, quantile=0.9))
    assert f"${error.value.over['budget']:,.2f} over the total budget" in text
    now = with_changes(week, week.limits)
    for figure in lost_sales(now, plan.orders)[1:]:
        assert f"${figure:,.2f}" in text
    assert "It fits in the current limits." in target_answer(week, Constraints(), plan, 0.8)


def test_the_gain_of_a_unit_is_what_the_solver_would_count(week, plan):
    now = with_changes(week, week.limits)
    gains = unit_gains(now, plan.orders)
    for item in week.stock.index[:5]:
        more = plan.orders.copy()
        more[item] += 1
        cost = planned_cost(more, now.stock, now.costs, now.demand)
        assert gains[item] == pytest.approx(plan.expected_cost - cost)
    # Without limits, the best plan has nothing left to gain.
    free = solve(week, Constraints())
    assert unit_gains(now, free.orders).max() <= 1e-9
    assert unit_gains(now, free.orders, -1)[free.orders > 0].max() <= 1e-9


def test_one_more_unit_shows_what_it_replaces(week, plan):
    gains = unit_gains(with_changes(week, week.limits), plan.orders)
    item = gains.idxmax()
    text = answer("gain", week, week.limits, plan, item)
    assert f"would lower planned cost by an estimated ${gains[item]:,.2f}" in text
    assert "The limits have no room for that unit on its own" in text
    assert "planned cost changes by +$" in text
    loose = solve(week, Constraints())
    text = answer("gain", week, Constraints(), loose, item)
    assert "No other order has to change" in text
    assert item in answer("gain", week, week.limits, plan, "all").splitlines()[2]


def test_the_csv_has_the_supplier_and_never_replaces_a_file(week, plan, tmp_path, monkeypatch):
    monkeypatch.setattr(answers, "EXPORTS", tmp_path / "new")
    text = answer("export", week, week.limits, plan, ("S1",))
    path = tmp_path / "new" / "orders_2016-05-15_S1.csv"
    assert str(path) in text
    table = pd.read_csv(path)
    mine = plan.orders[(week.supplier == "S1") & (plan.orders > 0)]
    assert dict(zip(table["item_id"], table["order_units"], strict=True)) == mine.to_dict()
    assert set(table["supplier"]) == {"S1"}
    answer("export", week, week.limits, plan, ("S1",))
    assert len(list(path.parent.iterdir())) == 2
    unordered = plan.orders.idxmin()
    source = week.supplier[unordered]
    answer("export", week, week.limits, plan, (unordered, source))
    assert len(pd.read_csv(path.parent / f"orders_2016-05-15_{unordered}.csv")) == 1
    other = next(name for name in ("S1", "S2") if name != source)
    with pytest.raises(ValueError, match=f"comes from {source}, not {other}"):
        answer("export", week, week.limits, plan, (unordered, other))


def test_the_new_calls_are_read():
    items = ["FOODS_3_406"]
    calls = to_calls({"quantile": 0.9, "FOODS_3_406 unit cost": 2})
    limits = apply_calls(calls, Constraints(), items)
    assert limits.quantile == 0.9
    assert limits.price_changes == {("FOODS_3_406", UNIT_COST): (2, "dollars")}
    calls = to_calls({"quantile": 0, "FOODS_3_406 unit cost": 0})
    assert apply_calls(calls, limits, items) == Constraints()
    both = to_calls({"FOODS_3_406 unit cost": "10%", "FOODS_3_406 selling price": "=3.5"})
    assert len(apply_calls(both, Constraints(), items).price_changes) == 2
    for bad in ({"quantile": 1}, {"quantile": 90}, {"FOODS_3_406 unit cost": "=0"}):
        with pytest.raises(ValueError):
            apply_calls(to_calls(bad), Constraints(), items)
    asks = to_calls({"show target": 0.8, "show export": ["foods_3_406", "s1"]})
    found = [("target", 0.8), ("export", ("FOODS_3_406", "S1"))]
    assert read_questions(asks, items) == found
    assert names_left_out("export S1 and FOODS_3_406", asks) == []
    with pytest.raises(ValueError):
        read_questions([Call("", "export_orders", {"names": []})], items)


@pytest.mark.parametrize("choice", ["over", "without", ""])
def test_the_chat_asks_before_a_target_goes_over(week, plan, choice):
    llm = FakeLLM(Reply(calls=to_calls({"quantile": 0.9})))
    limits, after, shown = talk(week, llm, "use the 90th quantile", "y", choice)
    assert "Stock target for every item: none -> the 90th quantile of its demand" in shown
    assert "The stock target of the 90th quantile doesn't fit in the other limits" in shown
    assert "over the total budget" in shown
    if choice == "over":
        assert limits.quantile == 0.9 and "OVER by $" in shown
        assert (after.orders >= target_orders(week, limits)).all()
    else:
        assert limits == week.limits and after.orders.equals(plan.orders)


def test_the_chat_changes_a_price_and_refuses_an_impossible_one(week, plan):
    item = plan.orders.idxmax()
    cost = week.costs.loc[item, "unit_cost"]
    name = f"{item} unit cost"
    llm = FakeLLM(
        Reply(calls=to_calls({name: -1000})),
        Reply(calls=to_calls({name: 0.25})),
        Reply(calls=to_calls({"show cost": "all"})),
    )
    limits, _, shown = talk(week, llm, "down $1000", "up 25 cents", "y", "what does it cost?")
    assert "zero or below" in shown and llm.answers[0][1] is True
    assert f"charges for {item}: ${cost:,.2f} -> ${cost + 0.25:,.2f} a unit" in shown
    assert limits.price_changes == {(item, UNIT_COST): (0.25, "dollars")}
    assert "Expected lost sales: $" in shown and "Prices were different too" in shown


def test_scenarios_still_end_at_the_tail(week):
    assert np.allclose(demand_scenarios(week.forecast)[19], np.floor(week.forecast["tail"] + 0.5))
