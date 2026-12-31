"""A minimum order for each item in a group, picked by supplier and the start of its name."""

from dataclasses import replace

import pandas as pd
import pytest

from src.agent import apply_calls, names_left_out
from src.evaluate import to_calls
from src.explain import build_facts, check, plain_text
from src.llm import Reply
from src.optimize import planned_cost
from src.plan import (
    Constraints,
    MinimumClash,
    change_report,
    group_orders,
    least_orders,
    limit_worth,
    minimum_effect,
    plan_report,
    solve,
    spend_by_supplier,
)
from tests.test_agent import FakeLLM, talk
from tests.test_plan import make_week


@pytest.fixture(scope="module")
def week():
    """Return a week with item names like those of M5: FOODS_1 to 3 and HOBBIES_1."""
    week = make_week()
    departments = ["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1"]
    names = pd.Index(
        [f"{departments[i % 4]}_{i:03d}" for i in range(len(week.stock))], name="item_id"
    )
    tables = ("stock", "costs", "forecast", "demand", "supplier")
    return replace(week, **{name: getattr(week, name).set_axis(names) for name in tables})


@pytest.fixture(scope="module")
def plan(week):
    return solve(week, week.limits)


def group(week, supplier, start):
    return (week.supplier == supplier) & week.stock.index.str.startswith(start)


def each(units, name="S2:FOODS_"):
    return to_calls({f"{name} min each": units})


def test_every_item_in_the_group_gets_the_minimum_and_no_other_item_has_to(week, plan):
    mine = group(week, "S2", "FOODS_")
    assert (plan.orders[mine] < 10).any()
    limits = Constraints(min_each={("S2", "FOODS"): 10})
    after = solve(week, limits, plan.orders)
    assert (after.orders[mine] >= 10).all()
    # Without a budget, the other items don't change.
    free = solve(week, Constraints())
    assert after.orders[~mine].equals(free.orders[~mine])
    assert after.orders[mine].equals(free.orders[mine].clip(lower=10))


@pytest.mark.parametrize(
    ("chosen", "text"),
    [
        (("", ""), "all items"),
        (("S1", ""), "all S1 items"),
        (("", "HOBBIES"), "items starting with HOBBIES"),
        (("", "FOODS_1_000"), "FOODS_1_000"),
    ],
)
def test_a_group_can_be_any_supplier_any_name_or_one_item(week, chosen, text):
    supplier, start = chosen
    least = group_orders(week, Constraints(min_each={chosen: 3}))
    wanted = week.stock.index.str.startswith(start) & (
        (week.supplier == supplier) | (supplier == "")
    )
    assert (least[wanted] == 3).all() and (least[~wanted] == 0).all()
    limits = Constraints(min_each={chosen: 3})
    assert f"Minimum for {text}: 3 units of each (" in plan_report(
        week, limits, solve(week, limits)
    )


def test_an_item_in_several_groups_gets_the_highest_minimum(week):
    limits = Constraints(min_each={("S2", "FOODS"): 10, ("S2", ""): 4, ("", "FOODS_1"): 12})
    least = group_orders(week, limits)
    foods_1 = week.stock.index.str.startswith("FOODS_1")
    assert (least[foods_1] == 12).all()
    assert (least[group(week, "S2", "FOODS_2")] == 10).all()
    assert (least[group(week, "S2", "HOBBIES")] == 4).all()
    with_target = least_orders(week, replace(limits, quantile=0.9))
    assert (with_target >= least).all() and (with_target > least).any()


def test_a_minimum_that_does_not_fit_gives_the_smallest_overrun(week, plan):
    limits = replace(week.limits, min_each={("S2", "FOODS"): 100})
    needed = 100 * week.costs["unit_cost"][group(week, "S2", "FOODS_")].sum()
    with pytest.raises(MinimumClash) as error:
        solve(week, limits, plan.orders)
    assert error.value.over == {"budget": pytest.approx(needed - week.limits.budget, abs=0.011)}
    agreed = replace(limits, over=error.value.over)
    assert solve(week, agreed).orders.sum() == 100 * group(week, "S2", "FOODS_").sum()


def test_it_holds_with_a_supplier_minimum_and_a_minimum_fill(week, plan):
    spend = spend_by_supplier(week, plan.orders)["S1"]
    limits = Constraints(
        min_each={("S2", "FOODS"): 10}, min_spend={"S1": 2 * spend}, min_fill=0.9
    )
    after = solve(week, limits)
    assert (after.orders[group(week, "S2", "FOODS_")] >= 10).all()
    assert spend_by_supplier(week, after.orders)["S1"] >= 2 * spend - 0.01
    report = plan_report(week, limits, after)
    assert "The supplier and per-item minimums add $" in report
    assert "The minimums cause" in report and "Its minimum" not in report


def test_the_report_and_the_explanation_give_the_cost_and_overstock(week, plan):
    mine = group(week, "S2", "FOODS_")
    limits = replace(week.limits, min_each={("S2", "FOODS"): 10})
    after = solve(week, limits, plan.orders)
    units, dollars, more, more_dollars = minimum_effect(week, after, mine)
    assert 0 < more <= units
    report = change_report(week, plan, after, limits)
    added = after.expected_cost - plan.expected_cost
    assert f"The per-item minimums add ${added:,.2f} of that" in report
    assert f"Overstock from S2 items starting with FOODS: {units} units, ${dollars:,.2f}" in report
    assert f"Its minimum causes {more} units, ${more_dollars:,.2f} of it" in report
    facts = build_facts(week, plan, after, week.limits, limits)
    assert facts["overstock_per_item"] == (
        f"the per-item minimum for S2 items starting with FOODS adds {more} units of overstock "
        f"worth ${more_dollars:,.2f}"
    )
    assert facts["new_limit_min_each_S2_FOODS"].endswith("is now 10 units")
    assert "the per-item minimum for S2 items starting with FOODS" in facts["limits_that_matter"]
    assert facts["overstock_per_item"][1:] in plain_text(facts)
    text = "{planned_cost} because {overstock_per_item}. {limits_that_matter}."
    assert check(text, facts) is None


def test_the_worth_of_a_minimum_lies_between_a_lower_and_a_higher_one(week):
    def cost(units):
        return solve(week, Constraints(min_each={("S2", "FOODS"): units})).expected_cost

    limits = Constraints(min_each={("S2", "FOODS"): 30})
    worth, shared = limit_worth(week, limits)
    value = worth["min_each_S2_FOODS"]
    assert 0 < cost(30) - cost(29) <= value + 1e-6 <= cost(31) - cost(30) + 2e-6
    assert not shared
    # Lowering only one of two equal minimums wouldn't help, so neither has a value of its own.
    both = replace(limits, min_each={("S2", "FOODS"): 30, ("", "FOODS"): 30})
    worth, shared = limit_worth(week, both)
    assert worth["min_each_S2_FOODS"] > 0
    assert shared == {"min_each_S2_FOODS", "min_each_all_FOODS"}
    after = solve(week, both)
    facts = build_facts(week, solve(week, Constraints()), after, Constraints(), both)
    assert not any(name.startswith("value_of_min_each") for name in facts)


def test_calls_are_read_replaced_and_removed():
    limits = apply_calls(each(10), Constraints())
    assert limits.min_each == {("S2", "FOODS"): 10}
    assert apply_calls(each(15, "S2:foods"), limits).min_each == {("S2", "FOODS"): 15}
    two = apply_calls(each(5, "all:HOBBIES_1"), limits)
    assert apply_calls(each(0), two).min_each == {("", "HOBBIES_1"): 5}
    # Zero for a wider group also removes the narrower ones in it.
    assert apply_calls(each(0, "all:all"), two) == Constraints()
    assert apply_calls(each(0), Constraints()) == Constraints()
    with pytest.raises(ValueError, match="no minimum for only FOODS_1_000.*S2 items starting"):
        apply_calls(each(0, "all:FOODS_1_000"), limits)


@pytest.mark.parametrize(
    ("calls", "message"),
    [
        (each(-1), "can't be negative"),
        (each(2.5), "whole units"),
        (each(5, "S9:FOODS_"), "Unknown supplier S9"),
        (each(5, "S1:"), "must be text"),
        (each(5) + each(6, "S2:FOODS"), "set twice"),
        (each(True), "must be a number"),
    ],
)
def test_bad_values_are_an_error(calls, message):
    with pytest.raises(ValueError, match=message):
        apply_calls(calls, Constraints())


def test_the_start_of_a_name_that_no_change_is_about_is_found():
    text = "Minimum of all S2 items to 10 units where the item starts with FOODS_"
    assert names_left_out(text, each(10)) == []
    assert names_left_out(text, each(10, "S2:all")) == ["FOODS_"]
    assert names_left_out("10 of each FOODS_3 item", each(10, "all:FOODS")) == ["FOODS_3"]


def test_the_chat_confirms_the_group_before_solving(week, plan):
    text = "Minimum of all S2 items to  10 units where the item starts with FOODS_"
    mine = group(week, "S2", "FOODS_")
    llm = FakeLLM(Reply(calls=each(10)), Reply(calls=each(0)))
    limits, after, shown = talk(week, llm, text, "y", "drop that minimum", "n")
    assert limits.min_each == {("S2", "FOODS"): 10}
    assert (after.orders[mine] >= 10).all()
    met = (plan.orders[mine] >= 10).sum()
    assert (
        f"for S2 items starting with FOODS ({mine.sum()} items), even if it means overstock: "
        f"no minimum -> 10 of each (the current plan meets that for {met} of {mine.sum()} items)"
    ) in shown
    assert "10 of each -> no minimum" in shown
    assert "Check this first" not in shown


def test_the_chat_rejects_a_group_without_items(week):
    llm = FakeLLM(Reply(calls=each(10, "S2:TOYS_")))
    limits, _, shown = talk(week, llm, "10 of each S2 item starting with TOYS_")
    assert limits == week.limits
    assert "This plan has no S2 items starting with TOYS" in shown


@pytest.mark.parametrize("choice", ["over", "without", ""])
def test_the_chat_asks_before_going_over_and_keeps_the_earlier_minimum(week, choice):
    llm = FakeLLM(Reply(calls=each(2)), Reply(calls=each(100)))
    limits, after, shown = talk(week, llm, "at least 2", "y", "at least 100", "y", choice)
    assert "The per-item minimum for S2 items starting with FOODS of 100 units doesn't fit" in shown
    assert "That leaves no room to order anything beyond the minimums." in shown
    assert limits.min_each == {("S2", "FOODS"): 100 if choice == "over" else 2}
    if choice == "over":
        assert (after.orders[group(week, "S2", "FOODS_")] == 100).all()
        assert "OVER by $" in shown


def test_the_solver_finds_the_cheapest_plan_with_a_minimum(week):
    """One unit more or less of any item never makes the plan cheaper."""
    limits = Constraints(min_each={("", "FOODS_1"): 7})
    best = solve(week, limits)
    least = group_orders(week, limits)
    for item in week.stock.index:
        for step in (-1, 1):
            other = best.orders.copy()
            other[item] += step
            if other[item] >= least[item]:
                cost = planned_cost(other, week.stock, week.costs, week.demand)
                assert cost >= best.expected_cost - 1e-9
