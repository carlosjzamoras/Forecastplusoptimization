from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.optimize import (
    demand_scenarios,
    expected_costs,
    item_costs,
    optimize_orders,
    target_probability,
)


def problem(seed, n_items):
    """Return random stock, costs and demand scenarios."""
    rng = np.random.default_rng(seed)
    items = pd.Index([f"item_{i}" for i in range(n_items)], name="item_id")
    q50 = rng.gamma(1, 5, n_items)
    q80 = q50 + rng.gamma(1, 3, n_items)
    q95 = q80 + rng.gamma(1, 3, n_items)
    forecasts = pd.DataFrame({"q50": q50, "q80": q80, "q95": q95}, index=items)
    price = pd.Series(rng.uniform(1, 20, n_items).round(2), index=items)
    stock = pd.Series(rng.integers(0, 6, n_items), index=items)
    return stock, item_costs(price), demand_scenarios(forecasts)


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


def test_scenarios_follow_the_forecast_quantiles():
    forecasts = pd.DataFrame({"q50": [100.0], "q80": [130.0], "q95": [160.0]})
    demand = demand_scenarios(forecasts, n=1000).iloc[0]
    assert demand.is_monotonic_increasing
    for value, probability in {40: 0.05, 70: 0.2, 100: 0.5, 130: 0.8, 160: 0.95}.items():
        assert (demand <= value).mean() == pytest.approx(probability, abs=0.02)
    assert demand.max() == 170


def test_scenarios_are_whole_and_not_negative():
    forecasts = pd.DataFrame({"q50": [0.0, 0.4], "q80": [1.2, 3.0], "q95": [2.7, 9.0]})
    demand = demand_scenarios(forecasts)
    assert (demand >= 0).all(axis=None)
    assert (demand == demand.round()).all(axis=None)


def test_the_tail_only_changes_the_largest_scenario():
    forecasts = pd.DataFrame({"q50": [10.0], "q80": [13.0], "q95": [16.0]})
    without = demand_scenarios(forecasts)
    with_tail = demand_scenarios(forecasts.assign(tail=30.0))
    assert without.iloc[0, -1] == 17  # 16.5, rounded up
    assert with_tail.iloc[0, -1] == 30
    pd.testing.assert_frame_equal(without.iloc[:, :-1], with_tail.iloc[:, :-1])
    # With more scenarios, demand above q95 still averages out to the tail.
    many = demand_scenarios(forecasts.assign(tail=30.0), n=1000).iloc[0]
    assert many.iloc[-50:].mean() == pytest.approx(30, abs=0.1)


def test_a_bad_tail_is_an_error():
    forecasts = pd.DataFrame({"q50": [10.0], "q80": [13.0], "q95": [16.0]})
    for tail in (15.0, np.nan):
        with pytest.raises(ValueError, match="tail must not be below q95"):
            demand_scenarios(forecasts.assign(tail=tail))


def test_bad_forecasts_are_an_error():
    for row in ([5, 4, 6], [-1, 2, 3], [1, 2, np.nan]):
        with pytest.raises(ValueError, match="Forecasts must be sorted"):
            demand_scenarios(pd.DataFrame([row], columns=["q50", "q80", "q95"]))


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
