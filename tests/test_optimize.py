from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.optimize import (
    CURVE,
    LINES,
    Infeasible,
    closest_orders,
    demand_scenarios,
    expected_costs,
    filled_share,
    item_costs,
    limit_values,
    optimize_orders,
    target_probability,
)


def problem(seed, n_items):
    """Return random stock, costs and demand scenarios."""
    stock, costs, forecasts = problem_forecasts(seed, n_items)
    return stock, costs, demand_scenarios(forecasts)


def problem_forecasts(seed, n_items):
    rng = np.random.default_rng(seed)
    items = pd.Index([f"item_{i}" for i in range(n_items)], name="item_id")
    q50 = rng.gamma(1, 5, n_items)
    q80 = q50 + rng.gamma(1, 3, n_items)
    q95 = q80 + rng.gamma(1, 3, n_items)
    forecasts = pd.DataFrame({"q50": q50, "q80": q80, "q95": q95, "tail": q95 * 1.3}, index=items)
    price = pd.Series(rng.uniform(1, 20, n_items).round(2), index=items)
    stock = pd.Series(rng.integers(0, 6, n_items), index=items)
    return stock, item_costs(price), forecasts


def best_target(demand, costs):
    """Return the newsvendor stock level: the matching quantile of demand."""
    return pd.Series(
        [
            np.quantile(row, ratio, method="inverted_cdf")
            for row, ratio in zip(demand.to_numpy(), target_probability(costs))
        ],
        index=demand.index,
    )


def test_costs_by_hand():
    costs = item_costs(pd.Series({"a": 10.0}), cost_share=0.6, hold_rate=0.25)
    assert costs.loc["a"].to_dict() == {
        "unit_cost": 6.0,
        "short_cost": 4.0,
        "hold_cost": 1.5,
    }
    assert target_probability(costs)["a"] == pytest.approx(4 / 5.5)


@pytest.fixture
def three_items():
    return pd.DataFrame(
        {"q50": [0.0, 10.0, 100.0], "q80": [1.2, 13.0, 130.0], "q95": [2.7, 16.0, 160.0],
         "tail": [6.0, 30.0, 190.0]}
    )


@pytest.mark.parametrize("shape", [CURVE, LINES])
def test_scenarios_follow_the_forecast_quantiles(three_items, shape):
    demand = demand_scenarios(three_items, n=1000, shape=shape)
    assert (demand.diff(axis=1).iloc[:, 1:] >= 0).all(axis=None)
    assert (demand >= 0).all(axis=None)
    assert (demand == demand.round()).all(axis=None)
    big = demand.loc[2]
    for value, probability in {100: 0.5, 130: 0.8, 160: 0.95}.items():
        assert (big <= value).mean() == pytest.approx(probability, abs=0.02)
    # Demand above q95 averages out to the tail.
    assert big.iloc[-50:].mean() == pytest.approx(190, abs=0.5)


def test_the_curve_by_hand():
    # The square roots are 10, 11 and 12. Their mirror is 9 at 0.2 and 8 at 0.05.
    row = pd.DataFrame({"q50": [100.0], "q80": [121.0], "q95": [144.0], "tail": [150.0]})
    demand = demand_scenarios(row, n=1000).iloc[0]
    for value, probability in {64: 0.05, 81: 0.2, 100: 0.5, 121: 0.8, 144: 0.95}.items():
        assert demand.iloc[round(probability * 1000)] == pytest.approx(value, abs=1)
    # Just past halfway from 0.5 to 0.8, the normal score of 0.65 is 0.3853 of 0.8416.
    assert demand.iloc[650] == pytest.approx((10 + 0.3853 / 0.8416) ** 2, abs=1)


@pytest.mark.parametrize("shape", [CURVE, LINES])
def test_the_largest_scenario_is_the_tail(three_items, shape):
    assert list(demand_scenarios(three_items, shape=shape).iloc[:, -1]) == [6, 30, 190]


@pytest.mark.parametrize("hold_rate", [0.25, 0.05])
def test_the_curve_plans_the_right_cost_when_demand_is_known(hold_rate):
    """Give both shapes the true quantiles, so any gap comes from the shape alone."""
    rng = np.random.default_rng(0)
    mean = np.exp(rng.normal(1.9, 1.1, 300))
    actual = rng.poisson(mean[:, None] * rng.gamma(4, 1 / 4, (300, 2000)))
    # Spread the whole numbers out, because the model's quantiles aren't whole.
    smooth = np.sort(actual + rng.uniform(-0.5, 0.5, actual.shape), axis=1).clip(min=0)
    forecasts = pd.DataFrame(
        {
            **{f"q{q}": np.quantile(smooth, q / 100, axis=1) for q in (50, 80, 95)},
            "tail": smooth[:, 1900:].mean(axis=1),
        }
    )
    costs = item_costs(pd.Series(rng.uniform(1, 12, 300)), hold_rate=hold_rate)
    gaps = {}
    for shape in (CURVE, LINES):
        demand = demand_scenarios(forecasts, shape=shape)
        target = best_target(demand, costs)
        planned = sum(expected_costs(target, target * 0, costs, demand))
        real = sum(expected_costs(target, target * 0, costs, pd.DataFrame(actual)))
        gaps[shape] = abs(planned / real - 1)
    assert gaps[CURVE] < 0.03
    if hold_rate == 0.25:
        assert gaps[LINES] > 0.08


def test_bad_forecasts_are_an_error(three_items):
    columns = ["q50", "q80", "q95", "tail"]
    for row in ([5, 4, 6, 7], [-1, 2, 3, 4], [1, 2, np.nan, 4], [1, 2, 4, 3]):
        with pytest.raises(ValueError, match="Forecasts must be sorted"):
            demand_scenarios(pd.DataFrame([row], columns=columns))
    with pytest.raises(ValueError, match="Unknown shape"):
        demand_scenarios(three_items, shape="circle")


@pytest.mark.parametrize("seed", range(8))
def test_orders_respect_every_limit(seed):
    stock, costs, demand = problem(seed, 30)
    free = optimize_orders(stock, costs, demand).orders
    spend, units = (free * costs["unit_cost"]).sum(), free.sum()
    for budget_share, capacity_share in product((0, 0.3, 0.8, None), repeat=2):
        budget = None if budget_share is None else budget_share * spend
        capacity = None if capacity_share is None else capacity_share * units
        solution = optimize_orders(stock, costs, demand, budget, capacity)
        orders = solution.orders
        assert solution.status == "Optimal"
        assert (orders >= 0).all()
        assert orders.dtype.kind == "i"
        if budget is not None:
            assert (orders * costs["unit_cost"]).sum() <= budget + 1e-4
        if capacity is not None:
            assert orders.sum() <= capacity + 1e-4


@pytest.mark.parametrize("seed", range(5))
def test_without_limits_it_matches_the_newsvendor_formula(seed):
    stock, costs, demand = problem(seed, 30)
    orders = optimize_orders(stock, costs, demand).orders
    expected = (best_target(demand, costs) - stock).clip(lower=0)
    assert (orders == expected).all()


@pytest.mark.parametrize("seed", range(5))
def test_with_limits_nothing_cheaper_exists(seed):
    stock, costs, demand = problem(seed, 3)
    free = optimize_orders(stock, costs, demand).orders
    budget = 0.6 * (free * costs["unit_cost"]).sum()
    capacity = int(0.7 * free.sum())
    solution = optimize_orders(stock, costs, demand, budget, capacity)
    cheapest = min(
        sum(expected_costs(pd.Series(orders, index=stock.index), stock, costs, demand))
        for orders in product(*(range(n + 1) for n in free))
        if sum(orders) <= capacity and np.dot(orders, costs["unit_cost"]) <= budget
    )
    assert solution.expected_cost == pytest.approx(cheapest)


def test_a_tighter_limit_never_lowers_the_expected_cost():
    stock, costs, demand = problem(0, 30)
    results = [
        optimize_orders(stock, costs, demand, budget=budget).expected_cost
        for budget in (0, 50, 200, 1000, None)
    ]
    assert results == sorted(results, reverse=True)


def test_nothing_is_ordered_when_stock_is_high():
    stock, costs, demand = problem(0, 5)
    assert (optimize_orders(stock + 1000, costs, demand).orders == 0).all()


def test_expected_costs_by_hand():
    costs = item_costs(pd.Series({"a": 10.0}))
    demand = pd.DataFrame([[0.0, 4.0]], index=["a"])
    one = pd.Series({"a": 1})
    # With 2 units, half the time 2 are left at 1.50 and half the time 2 are short at 4.
    assert expected_costs(one, one, costs, demand) == pytest.approx((4.0, 1.5))


def test_the_solver_enforces_a_minimum_fill():
    stock, costs, demand = problem(0, 10)
    free = filled_share(optimize_orders(stock, costs, demand).orders, stock, demand)
    wanted = (1 + free) / 2
    orders = optimize_orders(stock, costs, demand, min_fill=wanted).orders
    assert filled_share(orders, stock, demand) >= wanted - 1e-9
    with pytest.raises(Infeasible):
        optimize_orders(stock, costs, demand, budget=0, min_fill=1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        optimize_orders(stock, costs, demand, min_fill=95)


def test_filled_share_by_hand():
    demand = pd.DataFrame([[0.0, 4.0], [2.0, 2.0]], index=["a", "b"])
    one = pd.Series({"a": 1, "b": 1})
    # Expected demand is 2 + 2. With 2 units each, only item a is short, by 2 half the time.
    assert filled_share(one, one, demand) == pytest.approx(3 / 4)
    assert filled_share(one, one, demand * 0) == 1


@pytest.mark.parametrize("seed", range(3))
def test_limit_values_match_what_loosening_a_limit_saves(seed):
    stock, costs, demand = problem(seed, 100)
    free = optimize_orders(stock, costs, demand).orders
    budget = 0.7 * (free * costs["unit_cost"]).sum()
    values = limit_values(stock, costs, demand, budget=budget, capacity=10 * free.sum())
    tight, loose = (
        optimize_orders(stock, costs, demand, budget=dollars).expected_cost
        for dollars in (budget, budget + 20)
    )
    assert values["budget"] == pytest.approx((tight - loose) / 20, rel=0.1)
    assert values["capacity"] == 0


def test_bad_inputs_are_an_error():
    stock, costs, demand = problem(0, 5)
    with pytest.raises(ValueError, match="budget must be zero or more"):
        optimize_orders(stock, costs, demand, budget=-1)
    with pytest.raises(ValueError, match="capacity must be zero or more"):
        optimize_orders(stock, costs, demand, capacity=float("nan"))
    with pytest.raises(ValueError, match="same items"):
        optimize_orders(stock.iloc[::-1], costs, demand)
    with pytest.raises(ValueError, match="missing"):
        optimize_orders(stock, costs.assign(unit_cost=np.nan), demand)


def two_suppliers(seed, n_items):
    stock, costs, demand = problem(seed, n_items)
    names = ["A" if i % 2 else "B" for i in range(n_items)]
    return stock, costs, demand, pd.Series(names, index=stock.index)


@pytest.mark.parametrize("seed", range(5))
def test_with_a_minimum_order_nothing_cheaper_exists(seed):
    stock, costs, demand, supplier = two_suppliers(seed, 3)
    free = optimize_orders(stock, costs, demand).orders
    b = supplier == "B"
    least = int(free[b].sum()) + 5  # more than anyone would order without it
    solution = optimize_orders(
        stock, costs, demand, budget=1e4, supplier=supplier, min_units={"B": least}
    )
    most = free + np.where(b, least, 0)
    cheapest = min(
        sum(expected_costs(pd.Series(orders, index=stock.index), stock, costs, demand))
        for orders in product(*(range(n + 1) for n in most))
        if np.dot(orders, b) >= least
    )
    assert solution.orders[b].sum() == least
    assert solution.expected_cost == pytest.approx(cheapest)


def test_a_minimum_is_met_even_without_any_demand():
    stock, costs, demand, supplier = two_suppliers(0, 6)
    orders = optimize_orders(
        stock + 1000, costs, demand, supplier=supplier, min_spend={"A": 500}
    ).orders
    spend = orders * costs["unit_cost"]
    assert 500 <= spend[supplier == "A"].sum() < 500 + costs["unit_cost"].max()
    assert (orders[supplier == "B"] == 0).all()


@pytest.mark.parametrize("seed", range(3))
def test_the_value_of_a_minimum_lies_between_a_lower_and_a_higher_one(seed):
    stock, costs, demand, supplier = two_suppliers(seed, 100)
    free = optimize_orders(stock, costs, demand).orders
    least = round(1.3 * (free * costs["unit_cost"])[supplier == "A"].sum())
    values = limit_values(stock, costs, demand, supplier=supplier, min_spend={"A": least})
    low, same, high = (
        optimize_orders(
            stock, costs, demand, supplier=supplier, min_spend={"A": dollars}
        ).expected_cost
        for dollars in (least - 30, least, least + 30)
    )
    # Each extra dollar costs at least as much as the last, apart from rounding to whole units.
    value = values["min_order_spend_A"]
    assert 0 < (same - low) / 30 <= value + 0.001
    assert value <= (high - same) / 30 + 0.001


@pytest.mark.parametrize("seed", range(5))
def test_the_overrun_is_as_small_as_it_can_be(seed):
    stock, costs, demand, supplier = two_suppliers(seed, 4)
    limits = {"supplier": supplier, "min_units": {"A": 9, "B": 3}}
    with pytest.raises(Infeasible):
        optimize_orders(stock, costs, demand, budget=5, **limits)
    orders = closest_orders(stock, costs, demand, budget=5, **limits)
    cheapest = costs["unit_cost"].groupby(supplier).min()
    spend = (orders * costs["unit_cost"]).sum()
    assert spend == pytest.approx(9 * cheapest["A"] + 3 * cheapest["B"])
    assert orders.groupby(supplier).sum().to_dict() == {"A": 9, "B": 3}


def test_bad_minimums_are_an_error():
    stock, costs, demand, supplier = two_suppliers(0, 4)
    with pytest.raises(ValueError, match="No items from supplier C"):
        optimize_orders(stock, costs, demand, supplier=supplier, min_units={"C": 1})
    with pytest.raises(ValueError, match="minimum spend for A must be zero or more"):
        optimize_orders(stock, costs, demand, supplier=supplier, min_spend={"A": -1})
