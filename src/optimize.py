"""Choose whole-unit weekly orders that minimize expected cost, using HiGHS.

For each item, the model weighs running short against having stock left over,
across demand scenarios built from the q50, q80, q95 and tail forecasts. Spend and
total units can be capped.
"""

from dataclasses import dataclass

import highspy
import numpy as np
import pandas as pd

# Assumptions, because M5 has prices but no costs.
COST_SHARE = 0.60  # unit cost as a share of the price
HOLD_RATE = 0.25  # weekly cost of a leftover unit, as a share of its unit cost

N_SCENARIOS = 20


@dataclass(frozen=True)
class Solution:
    orders: pd.Series  # whole units per item
    expected_cost: float  # expected shortage cost plus holding cost
    status: str


def item_costs(price, cost_share=COST_SHARE, hold_rate=HOLD_RATE):
    """Return unit, shortage and holding cost per unit for each item.

    A unit short loses its margin. The unit cost isn't a cost of holding stock,
    because a leftover unit can still be sold the week after.
    """
    if not 0 < cost_share < 1 or hold_rate <= 0:
        raise ValueError("cost_share must be between 0 and 1, and hold_rate above 0")
    unit = (price * cost_share).round(2)
    return pd.DataFrame(
        {"unit_cost": unit, "short_cost": price - unit, "hold_cost": unit * hold_rate}
    )


def target_probability(costs):
    """Return the chance of not running short that is worth paying for.

    This is the newsvendor ratio: stock up until the expected shortage cost
    saved by one more unit no longer covers its expected holding cost.
    """
    return costs["short_cost"] / (costs["short_cost"] + costs["hold_cost"])


def demand_scenarios(forecasts, n=N_SCENARIOS):
    """Turn q50, q80 and q95 into n equally likely demands per item, ascending.

    Demand is read off straight lines between known quantiles, at the middle of
    n equal slices of probability. Two parts are assumed:

    - Below the median, the spread mirrors the one above it, but not below zero.
    - Above q95, demand is spread evenly around `tail`, the average demand in weeks
      that go above q95. If there is no `tail` column, the line from q80 to q95
      carries on, which leaves out large spikes.

    With the default n, the largest scenario is exactly `tail`.

    Demands are rounded, because sales come in whole units.
    """
    q50, q80, q95 = (forecasts[name].to_numpy(float) for name in ("q50", "q80", "q95"))
    if not ((0 <= q50) & (q50 <= q80) & (q80 <= q95)).all():
        raise ValueError("Forecasts must be sorted, not negative and not missing")
    line = q95 + (q95 - q80) / 3
    top = line
    if "tail" in forecasts:
        tail = forecasts["tail"].to_numpy(float)
        if not (tail >= q95).all():
            raise ValueError("The tail must not be below q95 or missing")
        top = 2 * tail - q95
    known = [0, 0.05, 0.2, 0.5, 0.8, 0.95, 1]
    values = np.column_stack(
        [2 * q50 - line, 2 * q50 - q95, 2 * q50 - q80, q50, q80, q95, top]
    ).clip(min=0)
    middles = (np.arange(n) + 0.5) / n
    demand = np.array([np.interp(middles, known, row) for row in values])
    return pd.DataFrame(np.floor(demand + 0.5), index=forecasts.index)


def expected_costs(orders, stock, costs, demand):
    """Return the total shortage cost and holding cost, averaged over the scenarios."""
    gap = demand.sub(stock + orders, axis=0)
    short = gap.clip(lower=0).mean(axis=1)
    left = (-gap).clip(lower=0).mean(axis=1)
    return (
        float((costs["short_cost"] * short).sum()),
        float((costs["hold_cost"] * left).sum()),
    )


def optimize_orders(stock, costs, demand, budget=None, capacity=None):
    """Return the orders with the lowest expected cost within the limits.

    `stock`, `costs` and `demand` have one row per item, in the same order.
    `budget` caps the total spend in dollars and `capacity` caps the total units.
    None means no cap.
    """
    if not stock.index.equals(costs.index) or not stock.index.equals(demand.index):
        raise ValueError("stock, costs and demand must list the same items")
    if any(table.isna().any(axis=None) for table in (stock, costs, demand)):
        raise ValueError("stock, costs and demand can't have missing values")
    for name, limit in {"budget": budget, "capacity": capacity}.items():
        if limit is not None and not limit >= 0:
            raise ValueError(f"{name} must be zero or more, got {limit}")

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # HiGHS stops at 0.01% from optimal by default. This is small enough to finish.
    h.setOptionValue("mip_rel_gap", 0.0)

    order = []
    chance = 1 / demand.shape[1]
    for on_hand, short_cost, hold_cost, scenarios in zip(
        stock, costs["short_cost"], costs["hold_cost"], demand.to_numpy(), strict=True
    ):
        # Ordering above the highest scenario only adds holding cost.
        most = max(0.0, scenarios.max() - on_hand)
        units = h.addIntegral(lb=0, ub=most)
        order.append(units)
        for wanted in scenarios:
            short = h.addVariable(lb=0, obj=chance * short_cost)
            left = h.addVariable(lb=0, obj=chance * hold_cost)
            h.addConstr(short >= wanted - on_hand - units)
            h.addConstr(left >= on_hand + units - wanted)
    # HiGHS accepts Python floats as limits, but not NumPy integers.
    if budget is not None:
        spend = h.qsum(cost * units for cost, units in zip(costs["unit_cost"], order))
        h.addConstr(spend <= float(budget))
    if capacity is not None:
        h.addConstr(h.qsum(order) <= float(capacity))
    h.minimize()

    status = h.modelStatusToString(h.getModelStatus())
    if status != "Optimal":
        raise RuntimeError(f"HiGHS stopped without an optimal order: {status}")
    values = np.array(h.getSolution().col_value)[[x.index for x in order]]
    orders = pd.Series(values.round().astype(int), index=stock.index, name="order")
    return Solution(orders, sum(expected_costs(orders, stock, costs, demand)), status)
