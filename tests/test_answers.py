import numpy as np
import pandas as pd
import pytest

from src.answers import about, answer, find_name, stockout_risk, substitutes
from src.plan import SUPPLIERS, Constraints, solve
from tests.test_plan import make_week


@pytest.fixture(scope="module")
def week():
    return make_week()


@pytest.fixture(scope="module")
def plan(week):
    return solve(week, week.limits)


def test_names_are_found_however_they_are_typed():
    items = ["FOODS_3_406", "FOODS_3_711"]
    assert find_name("item foods_3_406", items) == "FOODS_3_406"
    assert about(" s2 ", items) == "S2"
    assert about("Supplier S2", items) == "S2"
    assert about("ALL", items) == "all"
    with pytest.raises(ValueError, match='no "x"'):
        about("item x", items)


def test_the_order_answer_adds_up_to_the_plan(week, plan):
    lines = answer("orders", week, week.limits, plan, "all").splitlines()
    rows = {line.split()[0]: line.split()[1:] for line in lines[2:]}
    assert sum(int(rows[name][1]) for name in SUPPLIERS) == plan.orders.sum()
    assert int(rows["Total"][1]) == plan.orders.sum()
    text = answer("orders", week, week.limits, plan, "S1")
    mine = plan.orders[(week.supplier == "S1") & (plan.orders > 0)]
    assert all(item in text for item in mine.index)
    assert f"({mine.sum()} in total" in text


def test_the_risk_falls_with_the_order_and_rises_with_demand(week, plan):
    risk = stockout_risk(week, week.limits, plan.orders)
    assert risk.between(0, 1).all()
    assert (stockout_risk(week, week.limits, plan.orders + 5) <= risk).all()
    assert (stockout_risk(week, week.limits, plan.orders + 10_000) == 0).all()
    item = plan.orders.idxmax()
    higher = stockout_risk(week, Constraints(forecast_changes={item: 50}), plan.orders)
    assert higher[item] > risk[item]
    assert higher.drop(item).equals(risk.drop(item))


def test_the_risk_matches_the_forecast_it_comes_from(week):
    """Stock at the 80% forecast should run out about 20% of the time."""
    big = week.forecast["q50"] > 5
    assert big.any()
    for name, chance in {"q50": 0.5, "q80": 0.2, "q95": 0.05}.items():
        orders = np.floor(week.forecast[name]) - week.stock
        risk = stockout_risk(week, week.limits, orders)[big]
        assert risk.mean() == pytest.approx(chance, abs=0.05)


def test_the_risk_is_given_with_what_it_is_based_on(week, plan):
    item = plan.orders.idxmax()
    text = answer("stockout", week, week.limits, plan, item)
    assert f"Stockout risk for {item} (from {week.supplier[item]}) this week: " in text
    assert f"{week.stock[item]} in stock and {plan.orders[item]} on order" in text
    assert "estimate from the forecasts" in text
    assert "The 10 items most likely" in answer("stockout", week, week.limits, plan, "all")


def test_substitutes_share_a_department_and_a_price_but_not_a_supplier(week):
    ids = ["FOODS_1_001", "FOODS_1_002", "FOODS_1_003", "FOODS_1_004", "FOODS_2_001"]
    price = pd.Series([10.0, 12.0, 13.0, 10.0, 10.0], index=ids)
    few = make_week(n_items=5)
    costs = pd.DataFrame({"unit_cost": price * 0.6, "short_cost": price * 0.4, "hold_cost": 1.0})
    few = type(few)(
        few.date,
        few.stock.set_axis(ids),
        costs,
        few.forecast.set_axis(ids),
        few.demand.set_axis(ids),
        pd.Series(["S1", "S2", "S2", "S1", "S2"], index=ids),
        Constraints(),
    )
    # 003 costs 30% more, 004 has the same supplier, and the last is in another department.
    assert substitutes(few, "FOODS_1_001").to_dict() == {"FOODS_1_002": 12.0}
    text = answer("substitutes", few, few.limits, solve(few, few.limits), "S1")
    assert "FOODS_1_001 ($10.00): FOODS_1_002 (S2, $12.00)" in text
    assert "no product names" in text
    with pytest.raises(ValueError, match="Name a supplier or an item"):
        answer("substitutes", few, few.limits, solve(few, few.limits), "all")
