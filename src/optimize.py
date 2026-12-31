"""Choose whole-unit weekly orders that minimize expected cost, using HiGHS.

For each item, the model weighs running short against having stock left over,
across demand scenarios built from the q50, q80, q95 and tail forecasts. Total spend,
total units and the spend with each supplier can be capped. A minimum share of expected
demand can be required, and so can a minimum order from a supplier.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import highspy
import numpy as np
import pandas as pd

# Assumptions, because M5 has prices but no costs.
COST_SHARE = 0.60  # unit cost as a share of the price
HOLD_RATE = 0.25  # weekly cost of a leftover unit, as a share of its unit cost

N_SCENARIOS = 20

# Seconds before HiGHS gives up. An ordinary week takes a second or two, but a minimum
# fill just below the highest one possible can take much longer.
TIME_LIMIT = 120

# How demand is filled in between the forecasts. LINES is only kept to compare with.
CURVE, LINES = "curve", "straight lines"


@dataclass(frozen=True)
class Solution:
    orders: pd.Series  # whole units per item
    expected_cost: float  # expected shortage cost plus holding cost
    status: str
    gap: float = 0.0  # how far below this cost a better plan could be, as a share of it
    without_minimums: pd.Series | None = None  # the orders if no supplier had a minimum


class Infeasible(RuntimeError):
    """No orders meet every limit."""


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


def demand_scenarios(forecasts, n=N_SCENARIOS, shape=CURVE):
    """Turn q50, q80, q95 and tail into n equally likely demands per item, ascending.

    They are read off the curve of demand_at, at the middle of n equal slices of probability.
    With the default n, the largest scenario is exactly `tail`.
    """
    return demand_at(forecasts, (np.arange(n) + 0.5) / n, shape)


def demand_at(forecasts, probabilities, shape=CURVE):
    """Return the demand that each item stays at or below with each probability.

    Demand is read off a curve through the quantiles. Three parts are assumed:

    - Between quantiles, the square root of demand follows a normal distribution. Demand
      is then bunched low with a long upper end, as sales counts usually are.
    - Below the median, the spread of the square root mirrors the one above it, but
      not below zero.
    - Above q95, demand is spread evenly around `tail`, the average demand in weeks that
      go above q95.

    LINES uses straight lines between the quantiles, and mirrors demand itself.
    Demands are rounded, because sales come in whole units.
    """
    q50, q80, q95, tail = (
        forecasts[name].to_numpy(float) for name in ("q50", "q80", "q95", "tail")
    )
    if not ((0 <= q50) & (q50 <= q80) & (q80 <= q95) & (q95 <= tail)).all():
        raise ValueError("Forecasts must be sorted, not negative and not missing")
    probabilities = np.asarray(probabilities, dtype=float)
    if shape == CURVE:
        demand = _curve(q50, q80, q95, probabilities)
    elif shape == LINES:
        demand = _lines(q50, q80, q95, probabilities)
    else:
        raise ValueError(f"Unknown shape: {shape}")
    # The share of the way from 0.95 to 1. Halfway is the average, which is the tail.
    above = probabilities > 0.95
    share = (probabilities[above] - 0.95) / 0.05
    demand[:, above] = q95[:, None] + 2 * (tail - q95)[:, None] * share
    return pd.DataFrame(np.floor(demand + 0.5), index=forecasts.index)


def _curve(q50, q80, q95, probabilities):
    a, b, c = np.sqrt(q50), np.sqrt(q80), np.sqrt(q95)
    score = NormalDist().inv_cdf
    at = [score(p) for p in (0.05, 0.2, 0.5, 0.8, 0.95)]
    roots = np.column_stack([2 * a - c, 2 * a - b, a, b, c])
    # Carry the lowest line on to a point far below any slice that is used.
    slope = (roots[:, 1] - roots[:, 0]) / (at[1] - at[0])
    far = -8.0
    roots = np.column_stack([roots[:, 0] - slope * (at[0] - far), roots])
    scores = [score(p) for p in probabilities]
    return np.array([np.interp(scores, [far, *at], row) for row in roots]).clip(min=0) ** 2


def _lines(q50, q80, q95, probabilities):
    low = 2 * q50 - q95 - (q95 - q80) / 3
    values = np.column_stack([low, 2 * q50 - q95, 2 * q50 - q80, q50, q80, q95])
    known = [0, 0.05, 0.2, 0.5, 0.8, 0.95]
    return np.array([np.interp(probabilities, known, row) for row in values.clip(min=0)])


def expected_costs(orders, stock, costs, demand):
    """Return the total shortage cost and holding cost, averaged over the scenarios."""
    gap = demand.sub(stock + orders, axis=0)
    short = gap.clip(lower=0).mean(axis=1)
    left = (-gap).clip(lower=0).mean(axis=1)
    return (
        float((costs["short_cost"] * short).sum()),
        float((costs["hold_cost"] * left).sum()),
    )


def planned_cost(orders, stock, costs, demand):
    """Return what the solver minimizes: expected shortage and holding cost.

    `costs` can also have a `loss_cost`, what is lost on each unit bought for more than it sells
    for. It is charged on every unit ordered, because sooner or later each is sold at that loss.
    """
    loss = float((costs["loss_cost"] * orders).sum()) if "loss_cost" in costs else 0.0
    return sum(expected_costs(orders, stock, costs, demand)) + loss


def filled_share(orders, stock, demand):
    """Return the share of expected demand that the stock and the orders cover."""
    total = demand.mean(axis=1).sum()
    short = demand.sub(stock + orders, axis=0).clip(lower=0).mean(axis=1).sum()
    return 1.0 if total == 0 else float(1 - short / total)


def optimize_orders(
    stock,
    costs,
    demand,
    budget=None,
    capacity=None,
    supplier=None,
    supplier_caps=None,
    min_fill=None,
    min_spend=None,
    min_units=None,
    floor=None,
    gap=0.0,
):
    """Return the orders with the lowest expected cost within the limits.

    `stock`, `costs` and `demand` have one row per item, in the same order.
    `budget` caps the total spend in dollars and `capacity` caps the total units.
    None means no cap. `supplier` names each item's supplier, and `supplier_caps` maps
    a supplier to the most dollars to spend with it. `min_fill` is the smallest share of
    expected demand to cover, over all items together. `min_spend` and `min_units` map a
    supplier to the smallest order to place with it, in dollars or units. It must be met
    even if that means ordering more than anyone will buy. `floor` is the fewest units to order
    of each item. Only the minimums and the floor can make the problem infeasible, because
    ordering nothing meets every other limit. HiGHS may stop once a better plan could be at
    most `gap` cheaper, as a share of the cost.
    """
    h, order, _ = _model(
        stock,
        costs,
        demand,
        budget,
        capacity,
        supplier,
        supplier_caps,
        min_fill,
        min_spend,
        min_units,
        floor=floor,
    )
    # HiGHS would stop at 0.01% by default.
    h.setOptionValue("mip_rel_gap", float(gap))
    status = _minimize(h)
    values = np.array(h.getSolution().col_value)[[x.index for x in order]]
    orders = pd.Series(values.round().astype(int), index=stock.index, name="order")
    cost = planned_cost(orders, stock, costs, demand)
    return Solution(orders, cost, status, h.getInfo().mip_gap if gap else 0.0)


def closest_orders(
    stock,
    costs,
    demand,
    budget=None,
    capacity=None,
    supplier=None,
    supplier_caps=None,
    min_fill=None,
    min_spend=None,
    min_units=None,
    floor=None,
    gap=0.0,
):
    """Return orders that meet every minimum and go over the other limits as little as possible.

    What is minimized is the overrun of each limit as a share of that limit, added up, so
    that dollars and units can be compared. Expected cost plays no part.
    """
    free = costs.assign(short_cost=0.0, hold_cost=0.0, loss_cost=0.0)
    h, order, _ = _model(
        stock,
        free,
        demand,
        budget,
        capacity,
        supplier,
        supplier_caps,
        min_fill,
        min_spend,
        min_units,
        floor=floor,
        elastic=True,
    )
    h.setOptionValue("mip_rel_gap", float(gap))
    _minimize(h)
    values = np.array(h.getSolution().col_value)[[x.index for x in order]]
    return pd.Series(values.round().astype(int), index=stock.index, name="order")


def limit_values(
    stock,
    costs,
    demand,
    budget=None,
    capacity=None,
    supplier=None,
    supplier_caps=None,
    min_fill=None,
    min_spend=None,
    min_units=None,
    floor=None,
):
    """Return how much expected cost falls when each limit is loosened a little.

    These are the shadow prices, and zero means the limit isn't holding the plan back.
    They are per dollar of budget, supplier cap or minimum spend, per unit of capacity or
    minimum units, and per percentage point of `min_fill`. "floor" has a Series with the value of
    a unit less for each item. Whole-unit problems have no shadow
    prices, so they come from the same model with fractions of a unit allowed, and are approximate.
    """
    h, order, rows = _model(
        stock,
        costs,
        demand,
        budget,
        capacity,
        supplier,
        supplier_caps,
        min_fill,
        min_spend,
        min_units,
        floor=floor,
        whole=False,
    )
    _minimize(h)
    duals = h.getSolution().row_dual
    # A cap has a negative dual and a minimum order a positive one. The other sign is noise.
    values = {
        name: max(0.0, duals[row.index] * (1 if name.startswith("min_order") else -1))
        for name, row in rows.items()
    }
    if "min_fill" in values:
        # One point less allows this many more units short, summed over the scenarios.
        values["min_fill"] *= 0.01 * float(demand.to_numpy().sum())
    if floor is not None:
        # A floor is a bound on the order itself, so its value is that variable's dual.
        reduced = h.getSolution().col_dual
        values["floor"] = pd.Series(
            [
                max(0.0, reduced[units.index]) if least > 0 else 0.0
                for units, least in zip(order, floor, strict=True)
            ],
            index=stock.index,
        )
    return values


def _model(
    stock,
    costs,
    demand,
    budget,
    capacity,
    supplier,
    supplier_caps,
    min_fill,
    min_spend,
    min_units,
    floor=None,
    whole=True,
    elastic=False,
):
    """Return the HiGHS model, its order variables, and one row for each limit.

    With `elastic`, the caps can be exceeded, and the objective counts by how much.
    """
    supplier_caps, min_spend, min_units = supplier_caps or {}, min_spend or {}, min_units or {}
    if floor is None:
        floor = pd.Series(0, index=stock.index)
    if not floor.index.equals(stock.index) or not (floor >= 0).all():
        raise ValueError("floor must list the same items as stock, each zero or more")
    loss = costs["loss_cost"] if "loss_cost" in costs else pd.Series(0.0, index=costs.index)
    if not stock.index.equals(costs.index) or not stock.index.equals(demand.index):
        raise ValueError("stock, costs and demand must list the same items")
    if any(table.isna().any(axis=None) for table in (stock, costs, demand)):
        raise ValueError("stock, costs and demand can't have missing values")
    if named := {*supplier_caps, *min_spend, *min_units}:
        if supplier is None or not supplier.index.equals(stock.index):
            raise ValueError("supplier must list the same items as stock")
        unknown = sorted(named - set(supplier))
        if unknown:
            raise ValueError(f"No items from supplier {', '.join(unknown)}")
    limits = {"budget": budget, "capacity": capacity}
    limits |= {f"cap for {name}": cap for name, cap in supplier_caps.items()}
    limits |= {f"minimum spend for {name}": least for name, least in min_spend.items()}
    limits |= {f"minimum units for {name}": least for name, least in min_units.items()}
    for name, limit in limits.items():
        if limit is not None and not 0 <= limit < math.inf:
            raise ValueError(f"{name} must be zero or more, got {limit}")
    if min_fill is not None and not 0 <= min_fill <= 1:
        raise ValueError(f"min_fill must be between 0 and 1, got {min_fill}")

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(TIME_LIMIT))

    order, shortages = [], []
    chance = 1 / demand.shape[1]
    sources = [None] * len(stock) if supplier is None else supplier
    for on_hand, unit_cost, short_cost, hold_cost, loss_cost, scenarios, source, least in zip(
        stock,
        costs["unit_cost"],
        costs["short_cost"],
        costs["hold_cost"],
        loss,
        demand.to_numpy(),
        sources,
        floor,
        strict=True,
    ):
        # Ordering above the highest scenario only adds holding cost, unless it is what
        # brings the supplier up to its minimum. One item alone never has to go higher.
        most = max(
            0.0,
            scenarios.max() - on_hand,
            math.ceil(min_spend.get(source, 0) / unit_cost),
            math.ceil(min_units.get(source, 0)),
            least,
        )
        add = h.addIntegral if whole else h.addVariable
        units = add(lb=float(least), ub=float(most), obj=float(loss_cost))
        order.append(units)
        for wanted in scenarios:
            short = h.addVariable(lb=0, obj=chance * short_cost)
            shortages.append(short)
            left = h.addVariable(lb=0, obj=chance * hold_cost)
            h.addConstr(short >= wanted - on_hand - units)
            h.addConstr(left >= on_hand + units - wanted)

    def over(limit):
        return h.addVariable(lb=0, obj=1 / max(limit, 1.0)) if elastic else 0.0

    rows = {}
    # HiGHS accepts Python floats as limits, but not NumPy integers.
    if budget is not None:
        spend = h.qsum(cost * units for cost, units in zip(costs["unit_cost"], order))
        rows["budget"] = h.addConstr(spend - over(budget) <= float(budget))
    if capacity is not None:
        rows["capacity"] = h.addConstr(
            h.qsum(order) - over(capacity) <= float(capacity)
        )
    for name, cap in supplier_caps.items():
        spend = h.qsum(
            cost * units
            for cost, units, source in zip(costs["unit_cost"], order, supplier)
            if source == name
        )
        rows[name] = h.addConstr(spend - over(cap) <= float(cap))
    for name, least in min_spend.items():
        spend = h.qsum(
            cost * units
            for cost, units, source in zip(costs["unit_cost"], order, supplier)
            if source == name
        )
        rows[f"min_order_spend_{name}"] = h.addConstr(spend >= float(least))
    for name, least in min_units.items():
        units = h.qsum(units for units, source in zip(order, supplier) if source == name)
        rows[f"min_order_units_{name}"] = h.addConstr(units >= float(least))
    if min_fill is not None:
        allowed = (1 - min_fill) * demand.to_numpy().sum()
        rows["min_fill"] = h.addConstr(h.qsum(shortages) <= float(allowed))
    return h, order, rows


def _minimize(h):
    h.minimize()
    status = h.modelStatusToString(h.getModelStatus())
    if status == "Infeasible":
        raise Infeasible("No orders meet every limit")
    if status != "Optimal":
        raise RuntimeError(f"HiGHS stopped without an optimal order: {status}")
    return status
