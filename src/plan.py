"""Plan one week's order, then see what a different limit would do to it.

    python -m src.plan
    python -m src.plan --cap S2=300 --budget 1200
    python -m src.plan --min-fill 0.9
    python -m src.plan --min-spend S1=500 --min-units S2=50 --forecast FOODS_3_406=-15
    python -m src.plan --min-each S2:FOODS=10 --min-each HOBBIES=5
    python -m src.plan --quantile 0.9 --go-over
    python -m src.plan --unit-cost FOODS_3_406=2 --selling-price FOODS_3_711=-0.5

Everything goes through one function: solve(week, constraints) returns the orders,
the planned cost and the status. No LLM is involved. src.agent adds one on top.
"""

import argparse
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import price_features
from src.optimize import (
    COST_SHARE,
    HOLD_RATE,
    Infeasible,
    closest_orders,
    demand_at,
    demand_scenarios,
    filled_share,
    item_costs,
    limit_values,
    optimize_orders,
    planned_cost,
)
from src.simulate import OPTIMIZER, run

# An assumption, because M5 doesn't name suppliers.
SUPPLIERS = ("S1", "S2", "S3")

# Budget and capacity before any change, as a share of an average week of sales.
LIMIT_SHARE = 0.8

# When a minimum fill changes the plan, stop this close to the lowest cost, or $2.50 on $500.
# Finding the exact lowest cost can then take minutes. Otherwise it takes a second or two.
FILL_GAP = 0.005

# The highest stock target. Above it, the demand curve is little more than a guess.
MAX_QUANTILE = 0.99

# The two prices of an item that can change, and how a change is given.
UNIT_COST, SELLING_PRICE = "unit_cost", "selling_price"
DOLLARS, PERCENT, NEW_PRICE = "dollars", "percent", "new_price"

ITEM_ID = re.compile(r"[A-Z]+_\d+_\d+")


class MinimumClash(Infeasible):
    """A minimum order or the stock target doesn't fit in the limits.

    `over` is the smallest overrun it needs.
    """

    def __init__(self, over):
        super().__init__("the minimums don't fit in the limits")
        self.over = over


@dataclass(frozen=True)
class Constraints:
    """What one weekly order has to respect. None, or a missing supplier, means no limit."""

    budget: float | None = None  # dollars, all suppliers together
    capacity: float | None = None  # units, all suppliers together
    supplier_caps: Mapping[str, float] = field(default_factory=dict)  # dollars
    min_fill: float | None = None  # smallest share of expected demand to cover, 0 to 1
    # The smallest order to place with a supplier. It is met even if nobody needs the stock.
    min_spend: Mapping[str, float] = field(default_factory=dict)  # dollars
    min_units: Mapping[str, int] = field(default_factory=dict)
    # The fewest units to order of each item in a group, met in the same way. A group is a supplier
    # and the start of the item's name, and either can be "" for any. An item in several groups
    # gets the highest of their minimums.
    min_each: Mapping[tuple[str, str], int] = field(default_factory=dict)
    # Percent by which the planners expect an item to differ from the model's forecast.
    forecast_changes: Mapping[str, float] = field(default_factory=dict)
    # Stock every item for this quantile of its own demand, such as 0.9. Met like a minimum.
    quantile: float | None = None
    # What changed in an item's prices, from the ones in the data: an amount and DOLLARS, PERCENT
    # or NEW_PRICE, for each (item, UNIT_COST or SELLING_PRICE).
    price_changes: Mapping[tuple[str, str], tuple[float, str]] = field(default_factory=dict)
    # How far the user agreed to go over "budget", "capacity" or a supplier's cap.
    over: Mapping[str, float] = field(default_factory=dict)

    def without_minimums(self):
        """Return the same limits without the minimum orders. A stock target stays."""
        # The target may need an overrun of its own. Nothing else does.
        over = {} if self.quantile is None else self.over
        return replace(self, min_spend={}, min_units={}, min_each={}, over=over)

    @property
    def has_minimums(self):
        """Whether there is a minimum order, from a supplier or of each item in a group."""
        return bool(self.min_spend or self.min_units or self.min_each)

    def with_cap(self, supplier, dollars):
        return replace(self, supplier_caps={**self.supplier_caps, supplier: dollars})


@dataclass(frozen=True)
class Week:
    """What is known when the order is placed, with one row per item."""

    date: pd.Timestamp
    stock: pd.Series
    costs: pd.DataFrame
    forecast: pd.DataFrame  # the model's own, never changed
    demand: pd.DataFrame  # scenarios, from the forecast after any planner changes
    supplier: pd.Series
    limits: Constraints  # before any change
    base_costs: pd.DataFrame | None = None  # costs before any price change, if there can be one

    @property
    def first_costs(self):
        return self.costs if self.base_costs is None else self.base_costs


def assign_suppliers(items, seed=0):
    """Give each item one supplier at random, in groups of about the same size."""
    order = np.random.default_rng(seed).permutation(len(items))
    return pd.Series(np.array(SUPPLIERS)[order % len(SUPPLIERS)], index=items, name="supplier")


def load_week(
    clean, forecasts, date=None, cost_share=COST_SHARE, hold_rate=HOLD_RATE, seed=0
):
    """Return the week that starts at `date`, by default the last forecast date.

    The optimizer is replayed up to that date, so the stock is what its own earlier
    orders and the real sales left over.
    """
    dates = forecasts["forecast_date"]
    date = dates.max() if date is None else pd.Timestamp(date)
    if not (dates == date).any():
        known = ", ".join(f"{day:%Y-%m-%d}" for day in sorted(dates.unique()))
        raise ValueError(f"No forecasts for {date:%Y-%m-%d}. Choose from {known}")
    replay = run(
        clean,
        forecasts[dates <= date],
        cost_share=cost_share,
        hold_rate=hold_rate,
        seed=seed,
        policies=(OPTIMIZER,),
        limit_shares={"limits": LIMIT_SHARE},
    )
    now = replay[replay["forecast_date"] == date].set_index("item_id")
    forecast = forecasts[dates == date].set_index("item_id").loc[now.index]
    price = price_features(clean)["price"].loc[date, now.index]
    return Week(
        date=date,
        stock=now["stock"],
        costs=item_costs(price, cost_share, hold_rate),
        forecast=forecast[["q50", "q80", "q95", "tail"]],
        demand=demand_scenarios(forecast),
        supplier=assign_suppliers(now.index),
        limits=Constraints(now["budget"].iloc[0], now["capacity"].iloc[0]),
    )


def current_forecast(week, constraints):
    """Return the model's forecast with the planners' percentage changes applied.

    All four forecasts of an item move by the same percentage, so its range does too.
    """
    unknown = sorted(set(constraints.forecast_changes) - set(week.forecast.index))
    if unknown:
        raise ValueError(f"There is no item {', '.join(unknown)} in this plan")
    changes = pd.Series(constraints.forecast_changes, dtype=float)
    if not (changes >= -100).all():
        raise ValueError("A forecast can't fall by more than 100%")
    factor = (1 + changes / 100).reindex(week.forecast.index, fill_value=1.0)
    return week.forecast.mul(factor, axis=0)


def current_costs(week, constraints):
    """Return the costs of each item with the price changes applied, and its selling `price`.

    A new unit cost doesn't move the selling price, or the other way around. An item that costs
    more than it sells for loses `loss_cost` on each unit, and running short of it costs nothing.
    """
    first = week.first_costs
    costs = first.assign(price=(first["unit_cost"] + first["short_cost"]).round(2), loss_cost=0.0)
    for (item, which), (amount, unit) in constraints.price_changes.items():
        if item not in costs.index:
            raise ValueError(f"There is no item {item} in this plan")
        column, name = {
            UNIT_COST: ("unit_cost", "unit cost"),
            SELLING_PRICE: ("price", "selling price"),
        }[which]
        old = costs.loc[item, column]
        new = {DOLLARS: old + amount, PERCENT: old * (1 + amount / 100), NEW_PRICE: amount}[unit]
        if not round(new, 2) > 0:
            raise ValueError(
                f"The {name} of {item} is {money(old)}, so that would bring it to zero or below"
            )
        costs.loc[item, column] = round(new, 2)
    for item in {item for item, _ in constraints.price_changes}:
        margin = round(costs.loc[item, "price"] - costs.loc[item, "unit_cost"], 2)
        rate = first.loc[item, "hold_cost"] / first.loc[item, "unit_cost"]
        costs.loc[item, "short_cost"] = max(margin, 0.0)
        costs.loc[item, "loss_cost"] = max(-margin, 0.0)
        costs.loc[item, "hold_cost"] = rate * costs.loc[item, "unit_cost"]
    return costs


def with_changes(week, constraints):
    """Return the week with the planners' changes to forecasts and prices applied.

    Always starts from the original forecast and prices, so doing it twice changes nothing.
    """
    return replace(
        week,
        demand=demand_scenarios(current_forecast(week, constraints)),
        costs=current_costs(week, constraints),
        base_costs=week.first_costs,
    )


def ordinal(quantile):
    """Return 0.9 as "90th"."""
    number = f"{quantile * 100:.10g}"
    last = "th" if number[-2:] in ("11", "12", "13") or "." in number else None
    return number + (last or {"1": "st", "2": "nd", "3": "rd"}.get(number[-1], "th"))


def check_quantile(quantile):
    if not 0 < quantile <= MAX_QUANTILE:
        raise ValueError(
            f"The quantile must be above 0 and at most {MAX_QUANTILE:g} "
            f"(the {ordinal(MAX_QUANTILE)}), got {quantile:g}"
        )


def target_orders(week, constraints):
    """Return the fewest units of each item that reach the stock target, or None without one."""
    if constraints.quantile is None:
        return None
    check_quantile(constraints.quantile)
    wanted = demand_at(current_forecast(week, constraints), [constraints.quantile])[0]
    return (wanted - week.stock).clip(lower=0).astype(int)


def group_name(group):
    """Return what a group of items is called, such as "S2 items starting with FOODS"."""
    supplier, start = group
    if ITEM_ID.fullmatch(start):
        return f"{start} from {supplier}" if supplier else start
    items = f"{supplier} items" if supplier else "items"
    return f"{items} starting with {start}" if start else f"all {items}"


def in_group(week, group):
    """Return whether each item is in the group. A group without items is an error."""
    supplier, start = group
    items = week.stock.index
    chosen = pd.Series(items.str.upper().str.startswith(start.upper()), index=items)
    if supplier:
        chosen &= week.supplier == supplier
    if not chosen.any():
        raise ValueError(
            f"This plan has no {group_name(group).removeprefix('all ')}. IDs look like FOODS_3_406"
        )
    return chosen


def group_orders(week, constraints):
    """Return the fewest units of each item that its groups require, or None without a group."""
    if not constraints.min_each:
        return None
    least = pd.Series(0, index=week.stock.index)
    for group, units in constraints.min_each.items():
        least = least.mask(in_group(week, group) & (least < units), units)
    return least.astype(int)


def least_orders(week, constraints):
    """Return the fewest units of each item, for the stock target and the groups, or None."""
    target, groups = target_orders(week, constraints), group_orders(week, constraints)
    if target is None or groups is None:
        return groups if target is None else target
    return target.clip(lower=groups)


def lost_sales(week, orders):
    """Return expected lost sales: units, dollars of revenue and dollars of margin.

    `week` has to have the current prices, from with_changes.
    """
    short = week.demand.sub(week.stock + orders, axis=0).clip(lower=0).mean(axis=1)
    return (
        float(short.sum()),
        float((short * week.costs["price"]).sum()),
        float((short * week.costs["short_cost"]).sum()),
    )


def expected_profit(week, orders):
    """Return the expected margin on the week's sales, minus the cost of holding leftovers.

    Units already in stock cost what they did before any price change, and they sell first.
    `week` has to have the current prices, from with_changes.
    """
    costs = week.costs
    sold = week.demand.clip(upper=week.stock + orders, axis=0).mean(axis=1)
    old_units = week.demand.clip(upper=week.stock, axis=0).mean(axis=1)
    left = (-week.demand.sub(week.stock + orders, axis=0)).clip(lower=0).mean(axis=1)
    bought = week.first_costs["unit_cost"] * old_units + costs["unit_cost"] * (sold - old_units)
    return float((costs["price"] * sold - bought - costs["hold_cost"] * left).sum())


def units_by_supplier(week, orders):
    return orders.groupby(week.supplier).sum()


def overstock(week, orders):
    """Return the units of each order that go beyond expected demand.

    Stock on hand covers demand first. What is left of it afterwards is not counted, so the
    overstock is never more than the order. Any order that allows for demand above
    the average has some.
    """
    beyond = week.stock + orders - week.demand.mean(axis=1)
    return beyond.clip(lower=0).clip(upper=orders)


def spend_by_supplier(week, orders):
    return (orders * week.costs["unit_cost"]).groupby(week.supplier).sum()


def planned_fill(week, orders):
    """Return the share of expected demand covered, over all items together."""
    return filled_share(orders, week.stock, week.demand)


def limit_arguments(week, constraints):
    """Return the limits as src.optimize takes them, with any agreed overrun added."""
    over = constraints.over

    def raised(name, limit):
        return None if limit is None else limit + over.get(name, 0)

    return {
        "budget": raised("budget", constraints.budget),
        "capacity": raised("capacity", constraints.capacity),
        "supplier": week.supplier,
        "supplier_caps": {
            name: raised(name, cap) for name, cap in constraints.supplier_caps.items()
        },
        "min_fill": constraints.min_fill,
        "min_spend": constraints.min_spend,
        "min_units": constraints.min_units,
        "floor": least_orders(week, constraints),
    }


def money(amount):
    return f"${amount:,.2f}"


def limit_names(constraints):
    """Return each limit that is set: what to call it, its value and what loosens it."""
    names = {}
    if constraints.budget is not None:
        value = money(constraints.budget)
        names["budget"] = ("the total budget", value, "an extra dollar of budget")
    if constraints.capacity is not None:
        value = f"{constraints.capacity:,.0f} units"
        names["capacity"] = ("the unit limit", value, "an extra unit of capacity")
    for supplier, cap in constraints.supplier_caps.items():
        names[supplier] = (f"the {supplier} cap", money(cap), f"an extra dollar for {supplier}")
    if constraints.min_fill is not None:
        names["min_fill"] = (
            "the minimum fill",
            percent(constraints.min_fill),
            "a minimum fill one percentage point lower",
        )
    return names | minimum_names(constraints)


def minimum_names(constraints):
    """Return the stock target and each minimum order in the same way.

    These are met even if other limits have to give. The keys match limit_worth.
    """
    names = {}
    if constraints.quantile is not None:
        names["floor"] = (
            "the stock target",
            f"the {ordinal(constraints.quantile)} quantile",
            "a stock target one unit lower for every item",
        )
    for supplier, least in constraints.min_spend.items():
        names[f"min_order_spend_{supplier}"] = (
            f"the {supplier} minimum spend",
            money(least),
            f"a minimum spend one dollar lower for {supplier}",
        )
    for supplier, least in constraints.min_units.items():
        names[f"min_order_units_{supplier}"] = (
            f"the {supplier} minimum order",
            f"{least:,.0f} units",
            f"a minimum order one unit lower for {supplier}",
        )
    for group, least in constraints.min_each.items():
        names[group_key(group)] = (
            f"the per-item minimum for {group_name(group)}",
            f"{least:,.0f} units",
            f"a per-item minimum one unit lower for {group_name(group)}",
        )
    return names


def group_key(group):
    supplier, start = group
    return f"min_each_{supplier or 'all'}_{start or 'all'}"


def limit_worth(week, constraints):
    """Return how much planned cost falls if a limit is loosened a little, by the same keys.

    The stock target and the groups can ask for the same number of units of an item. Then only
    loosening all of them helps, so the second result has the keys that share some of their value.
    """
    week = with_changes(week, constraints)
    worth = limit_values(
        week.stock, week.costs, week.demand, **limit_arguments(week, constraints)
    )
    by_item = worth.pop("floor", None)
    if by_item is None:
        return worth, set()
    floors = {}
    if constraints.quantile is not None:
        floors["floor"] = target_orders(week, constraints)
    for group in constraints.min_each:
        only = replace(constraints, min_each={group: constraints.min_each[group]})
        floors[group_key(group)] = group_orders(week, only)
    table = pd.DataFrame(floors)
    decides = table.eq(table.max(axis=1), axis=0)
    several = decides.sum(axis=1) > 1
    shared = set()
    for key in table:
        worth[key] = float(by_item[decides[key]].sum())
        if round(by_item[decides[key] & several].sum(), 2) > 0:
            shared.add(key)
    return worth, shared


def minimums_text(constraints):
    """Return what to call all the minimum orders together."""
    if not constraints.min_each:
        return "supplier minimums"
    if not constraints.min_spend and not constraints.min_units:
        return "per-item minimums"
    return "supplier and per-item minimums"


def overruns(constraints, over):
    """Return each limit that `over` exceeds: its name, the limit and the overrun, as text."""
    names = limit_names(constraints)
    return [
        (names[key][0], names[key][1], f"{much:,.0f} units" if key == "capacity" else money(much))
        for key, much in over.items()
    ]


def join_names(names):
    """Return the names as one phrase, such as "a, b and c"."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def fits(week, orders, constraints):
    """Return whether the orders stay within every limit and meet every minimum."""
    spend, units = spend_by_supplier(week, orders), units_by_supplier(week, orders)
    limits = limit_arguments(week, constraints)
    used = [(spend.sum(), limits["budget"]), (orders.sum(), limits["capacity"])]
    used += [(spend[name], cap) for name, cap in limits["supplier_caps"].items()]
    wanted = constraints.min_fill
    if wanted is not None and planned_fill(week, orders) < wanted - 1e-9:
        return False
    if any(spend[name] < least - 1e-6 for name, least in constraints.min_spend.items()):
        return False
    if any(units[name] < least for name, least in constraints.min_units.items()):
        return False
    if limits["floor"] is not None and (orders < limits["floor"]).any():
        return False
    return all(limit is None or amount <= limit + 1e-6 for amount, limit in used)


def solve(week, constraints, current=None):
    """Return the cheapest orders within the limits, with their cost and status.

    Several orders can be equally cheap. Pass the `current` orders to keep them when
    nothing better exists, so that orders only change for a reason. Raises Infeasible,
    with the highest fill that is possible, if the minimum fill can't be met, and
    MinimumClash, with the overrun it takes, if a minimum order or the stock target can't.
    """
    week = with_changes(week, constraints)
    wanted = constraints.min_fill
    if wanted is not None and not 0 <= wanted <= 1:
        raise ValueError(f"min_fill must be between 0 and 1, got {wanted}")
    least = least_orders(week, constraints)
    if least is not None and not fits(week, least, only_caps(constraints)):
        # Ordering just that already breaks a limit, so nothing can meet both.
        raise MinimumClash(smallest_overrun(week, constraints))
    solution = _with_fill(week, constraints.without_minimums())
    if constraints.has_minimums:
        free = solution.orders
        if not fits(week, free, constraints):
            try:
                solution = _with_fill(week, constraints)
            except Infeasible:
                # The fill was possible without the minimums, so they are what doesn't fit.
                raise MinimumClash(smallest_overrun(week, constraints)) from None
        solution = replace(solution, without_minimums=free)
    if current is not None and fits(week, current, constraints):
        cost = planned_cost(current, week.stock, week.costs, week.demand)
        if cost <= solution.expected_cost + 1e-6:
            return replace(solution, orders=current, expected_cost=cost, gap=0.0)
    return solution


def only_caps(constraints):
    """Return the limits without anything that asks for a larger order."""
    return replace(
        constraints, min_fill=None, min_spend={}, min_units={}, min_each={}, quantile=None
    )


def _with_fill(week, constraints):
    """Return the cheapest orders. Check a minimum fill, and say why if it can't be met."""
    # A minimum fill makes the problem much slower to solve, so first see if it matters.
    solution = _cheapest(week, replace(constraints, min_fill=None))
    if fits(week, solution.orders, constraints):
        return solution
    if constraints.has_minimums:
        return _cheapest(week, constraints, FILL_GAP)
    most, wanted = most_fill(week, constraints), constraints.min_fill
    if most < wanted - 1e-9:
        others = limit_names(replace(constraints, min_fill=None)).values()
        within = " with " if others else ""
        within += join_names([f"{name} at {value}" for name, value, _ in others])
        # Rounded down, so that the figure shown can itself be met.
        raise Infeasible(
            f"these limits can't all be met. At most {math.floor(most * 1000) / 10:.1f}% "
            f"of expected demand can be filled{within}, and the minimum is "
            f"{percent(wanted)}"
        )
    return _cheapest(week, constraints, FILL_GAP)


def smallest_overrun(week, constraints):
    """Return how far each limit has to be exceeded to meet the minimums and the stock target."""
    base = replace(constraints, over={})
    limits = limit_arguments(week, base)
    gap = 0.0 if constraints.min_fill is None else FILL_GAP
    orders = closest_orders(week.stock, week.costs, week.demand, **limits, gap=gap)
    spend = spend_by_supplier(week, orders)
    used = [
        ("budget", spend.sum(), base.budget),
        ("capacity", int(orders.sum()), base.capacity),
        *((name, spend[name], cap) for name, cap in base.supplier_caps.items()),
    ]
    # Rounded up to a cent, so that the raised limit is never just too low.
    return {
        name: math.ceil(round((amount - limit) * 100, 4)) / 100
        for name, amount, limit in used
        if limit is not None and amount > limit + 1e-6
    }


def clash_report(week, constraints, over):
    """Return why the minimums or the stock target don't fit, and what it would take."""
    minimums = [f"{name} of {value}" for name, value, _ in minimum_names(constraints).values()]
    verb = "doesn't" if len(minimums) == 1 else "don't all"
    text = join_names(minimums)
    lines = [f"{text[0].upper() + text[1:]} {verb} fit in the other limits. The least it takes:"]
    lines += [
        f"  {much} over {name} of {limit}" for name, limit, much in overruns(constraints, over)
    ]
    others = [
        name for name in SUPPLIERS if name not in {*constraints.min_spend, *constraints.min_units}
    ]
    asked = constraints.min_fill is None and constraints.quantile is None
    if constraints.min_each:
        # The per-item minimums already name each item they are for.
        if asked and {"budget", "capacity"} & set(over):
            lines.append("That leaves no room to order anything beyond the minimums.")
    elif others and asked and {"budget", "capacity"} & set(over):
        lines.append(f"That leaves no room for an order from {join_names(others)}.")
    return "\n".join(lines)


def _cheapest(week, constraints, gap=0.0):
    return optimize_orders(
        week.stock, week.costs, week.demand, **limit_arguments(week, constraints), gap=gap
    )


def most_fill(week, constraints):
    """Return the highest fill that the limits other than the minimum fill allow."""
    # With these costs, the cheapest orders are the ones with the fewest units short.
    costs = week.costs.assign(short_cost=1.0, hold_cost=0.0, loss_cost=0.0)
    limits = limit_arguments(week, replace(constraints, min_fill=None))
    return planned_fill(week, optimize_orders(week.stock, costs, week.demand, **limits).orders)


def percent(share):
    """Return a share as a percentage, with all the digits it was given."""
    return f"{share * 100:.10g}%"


def _use(amount, limit, money=True):
    text = "${:,.2f}".format if money else "{:,.0f}".format
    if limit is None:
        return text(amount)
    over = amount - limit
    note = f" (OVER by {text(over)})" if over > 1e-6 and round(over, 2) > 0 else ""
    return f"{text(amount)} of {text(limit)}{note}"


def overstock_report(week, solution, constraints):
    """Return a line on the overstock from each supplier or group of items with a minimum."""
    suppliers = sorted({*constraints.min_spend, *constraints.min_units})
    chosen = {name: week.supplier == name for name in suppliers}
    chosen |= {group_name(group): in_group(week, group) for group in constraints.min_each}
    # With several, what each one adds can't be told apart.
    one = len(chosen) == 1
    lines = []
    for name, items in chosen.items():
        units, dollars, more_units, more_dollars = minimum_effect(week, solution, items)
        line = f"Overstock from {name}: {units:,.0f} units, {money(dollars)} at cost"
        if more_units > 0:
            line += f". {'Its minimum causes' if one else 'The minimums cause'} "
            line += f"{more_units:,.0f} units, {money(more_dollars)} of it"
            top = overstock(week, solution.orders)[items]
            line += f". The most is in {top.idxmax()}, {top.max():,.0f} units"
        else:
            line += f". {'Its minimum adds' if one else 'The minimums add'} nothing to it"
        lines.append(line)
    if lines:
        lines.append("  (ordered beyond expected demand, after using the stock on hand)")
    return lines


def minimum_effect(week, solution, mine):
    """Return the overstock of some items in units and dollars, then what the minimums add to it.

    `mine` says for each item whether it counts. What the minimums add is the difference with
    the best plan that has no minimum orders.
    """
    cost = week.costs["unit_cost"][mine]
    now = overstock(week, solution.orders)[mine]
    more = now - overstock(week, solution.without_minimums)[mine]
    # Rounded, so that the figures shown are zero together.
    return round(now.sum()), (now * cost).sum(), round(more.sum()), (more * cost).sum()


def minimums_cost(week, solution):
    """Return what the minimum orders add to planned cost, with the same forecast.

    That is the difference with the best plan that has none. `week` has to
    have the current forecast and prices, from with_changes.
    """
    free = planned_cost(solution.without_minimums, week.stock, week.costs, week.demand)
    return max(0.0, solution.expected_cost - free)


def plan_report(week, constraints, solution):
    """Return the printed plan: planned cost, and how much of each limit is used."""
    week = with_changes(week, constraints)
    spend = spend_by_supplier(week, solution.orders)
    units = units_by_supplier(week, solution.orders)
    cost = f"Planned cost: ${solution.expected_cost:,.2f} (an estimate)"
    if solution.gap > 5e-5:
        cost += f". The lowest possible is at most {solution.gap:.2%} lower"
    lines = [cost]
    if constraints.has_minimums:
        added = minimums_cost(week, solution)
        lines.append(f"The {minimums_text(constraints)} add {money(added)} of that")
    lines += [
        f"Total spend: {_use(spend.sum(), constraints.budget)}",
        f"Total units: {_use(solution.orders.sum(), constraints.capacity, money=False)}",
    ]
    for name, amount in spend.items():
        line = f"Order from {name}: {units[name]:,.0f} units, "
        line += _use(amount, constraints.supplier_caps.get(name))
        least = []
        if name in constraints.min_spend:
            least.append(money(constraints.min_spend[name]))
        if name in constraints.min_units:
            least.append(f"{constraints.min_units[name]:,.0f} units")
        if least:
            line += f", at least {join_names(least)} required"
        lines.append(line)
    for group, least in constraints.min_each.items():
        count = in_group(week, group).sum()
        lines.append(
            f"Minimum for {group_name(group)}: {least:,.0f} units of each ({count_items(count)})"
        )
    lines += overstock_report(week, solution, constraints)
    fill = f"Demand filled: {planned_fill(week, solution.orders):.1%} (an estimate)"
    if constraints.min_fill is not None:
        fill += f", at least {percent(constraints.min_fill)} required"
    lines.append(fill)
    if constraints.quantile is not None:
        lines.append(
            f"Stock target: the {ordinal(constraints.quantile)} quantile of demand for every item"
        )
    for item, change in constraints.forecast_changes.items():
        lines.append(f"Forecast for {item}: {change_text(change)} than the model's")
    for item in dict.fromkeys(item for item, _ in constraints.price_changes):
        lines.append(f"Prices for {item}: {price_text(week, item)}")
    return "\n".join(lines)


def count_items(count):
    return f"{count} item{'' if count == 1 else 's'}"


def price_text(week, item):
    """Return an item's two prices. `week` has to have the current ones, from with_changes."""
    cost, price = week.costs.loc[item, ["unit_cost", "price"]]
    text = f"{money(cost)} a unit from {week.supplier[item]}, sold at {money(price)}"
    if cost > price:
        text += f", so each unit sold loses {money(cost - price)}"
    return text


def change_text(change):
    return f"{abs(change):.10g}% {'lower' if change < 0 else 'higher'}"


def kept_cost(week, before, constraints):
    """Return the planned cost of the current orders with the new forecast and prices."""
    week = with_changes(week, constraints)
    return planned_cost(before.orders, week.stock, week.costs, week.demand)


def what_is_new(old, new):
    """Return which inputs differ, "forecast", "prices" or both, or "" if neither does."""
    names = [
        name
        for name, same in (
            ("forecast", old.forecast_changes == new.forecast_changes),
            ("prices", old.price_changes == new.price_changes),
        )
        if not same
    ]
    return " and ".join(names)


def change_report(week, before, after, constraints, n=10, old=None):
    """Return the printed difference between two plans, all of it computed here.

    `old` are the limits of the plan before, by default the original ones.
    """
    old = week.limits if old is None else old
    then, now = with_changes(week, old), with_changes(week, constraints)
    # Rounded first, so that the change always matches the two figures shown.
    cost = round(after.expected_cost, 2) - round(before.expected_cost, 2)
    costs = (
        f"Planned cost goes from ${before.expected_cost:,.2f} to "
        f"${after.expected_cost:,.2f} ({'+' if cost >= 0 else '-'}${abs(cost):,.2f})"
    )
    kept = kept_cost(week, before, constraints)
    if round(kept, 2) != round(before.expected_cost, 2):
        inputs = what_is_new(old, constraints)
        costs += f"\nWith the new {inputs}, the current orders would cost ${kept:,.2f}"
    if old.price_changes != constraints.price_changes:
        profit = [expected_profit(then, before.orders), expected_profit(now, after.orders)]
        costs += (
            f"\nExpected profit on the week's sales goes from {money(profit[0])} to "
            f"{money(profit[1])}\n  (after the cost of leftover stock. Compare prices by this, "
            "because planned cost only counts lost margin and leftover stock)"
        )
    change = after.orders - before.orders
    changed = change[change != 0]
    if changed.empty:
        same = "No orders change. The current plan is still the cheapest within these limits."
        return f"{plan_report(week, constraints, after)}\n\n{costs}\n\n{same}"
    table = pd.DataFrame(
        {
            "units before": units_by_supplier(week, before.orders),
            "after": units_by_supplier(week, after.orders),
            "spend before": spend_by_supplier(then, before.orders),
            "after ": spend_by_supplier(now, after.orders),
        }
    )
    table.loc["Total"] = table.sum()
    table.insert(2, "change", table["after"] - table["units before"])
    table["change "] = table["after "] - table["spend before"]
    count, dollars = "{:,.0f}".format, "{:,.2f}".format
    formats = dict(zip(table.columns, [count] * 3 + [dollars] * 3, strict=True))
    items = pd.DataFrame(
        {
            "supplier": week.supplier,
            "before": before.orders,
            "after": after.orders,
            "change": change,
        }
    ).loc[changed.abs().sort_values(ascending=False, kind="stable").index]
    title = f"{len(changed)} of {len(change)} orders change"
    if len(items) > n:
        title += f". The {n} largest changes in units:"
    else:
        title += ":"
    return "\n".join(
        [
            plan_report(week, constraints, after),
            "",
            costs,
            "",
            "Order by supplier, in units and dollars:",
            table.rename_axis(None).to_string(formatters=formats),
            "",
            title,
            items.head(n).rename_axis(None).to_string(),
        ]
    )


def add_week_options(parser):
    parser.add_argument("--data", default="data/clean.parquet")
    parser.add_argument("--forecasts", default="data/forecasts.parquet")
    parser.add_argument("--date", help="forecast date to plan, by default the last one")


def read_week(parser, args):
    """Load the week named on the command line, or exit with a clear message."""
    for path, step in {args.data: "src.data", args.forecasts: "src.forecast"}.items():
        if not Path(path).is_file():
            parser.exit(1, f"error: {path} not found, run python -m {step} first\n")
    forecasts = pd.read_parquet(args.forecasts)
    if "tail" not in forecasts:
        parser.exit(
            1, f"error: {args.forecasts} is out of date, run python -m src.forecast again\n"
        )
    try:
        return load_week(pd.read_parquet(args.data), forecasts, args.date)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")


def _for_supplier(text):
    supplier, _, amount = text.partition("=")
    if supplier not in SUPPLIERS:
        raise argparse.ArgumentTypeError(f"use one of {', '.join(SUPPLIERS)}, as in S2=300")
    return supplier, float(amount)


def _for_group(text):
    name, _, units = text.partition("=")
    supplier, colon, start = name.partition(":")
    if not colon and name not in SUPPLIERS:
        supplier, start = "", name
    if supplier and supplier not in SUPPLIERS:
        raise argparse.ArgumentTypeError(f"use one of {', '.join(SUPPLIERS)}, as in S2:FOODS=10")
    if int(units) < 0:
        raise argparse.ArgumentTypeError("the minimum can't be negative")
    return (supplier, start.upper().rstrip("_")), int(units)


def _for_item(text):
    item, _, change = text.partition("=")
    return item, float(change)


def _for_price(which):
    def read(text):
        item, _, change = text.partition("=")
        return (item, which), (float(change), DOLLARS)

    return read


def main():
    parser = argparse.ArgumentParser(description="Plan one week's order.")
    add_week_options(parser)
    parser.add_argument("--budget", type=float, help="most dollars to spend in total")
    parser.add_argument("--capacity", type=float, help="most units to order in total")
    parser.add_argument(
        "--cap",
        type=_for_supplier,
        action="append",
        default=[],
        metavar="S2=300",
        help="most dollars to spend with one supplier, can be repeated",
    )
    parser.add_argument(
        "--min-fill",
        type=float,
        metavar="0.9",
        help="smallest share of expected demand to cover, from 0 to 1",
    )
    parser.add_argument(
        "--min-spend",
        type=_for_supplier,
        action="append",
        default=[],
        metavar="S1=500",
        help="fewest dollars to spend with one supplier, can be repeated",
    )
    parser.add_argument(
        "--min-units",
        type=_for_supplier,
        action="append",
        default=[],
        metavar="S2=50",
        help="fewest units to order from one supplier, can be repeated",
    )
    parser.add_argument(
        "--min-each",
        type=_for_group,
        action="append",
        default=[],
        metavar="S2:FOODS=10",
        help="fewest units to order of each item from a supplier (S2), of each item whose name "
        "starts like this (FOODS), or both, can be repeated",
    )
    parser.add_argument(
        "--forecast",
        type=_for_item,
        action="append",
        default=[],
        metavar="FOODS_3_406=-15",
        help="change one item's forecast by a percentage, can be repeated",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        metavar="0.9",
        help="stock every item for this quantile of its demand, up to 0.99",
    )
    for option, which, who in (
        ("--unit-cost", UNIT_COST, "what the supplier charges"),
        ("--selling-price", SELLING_PRICE, "what customers pay"),
    ):
        parser.add_argument(
            option,
            type=_for_price(which),
            action="append",
            default=[],
            metavar="FOODS_3_406=2",
            help=f"change {who} for one item by some dollars, can be repeated",
        )
    parser.add_argument(
        "--go-over",
        action="store_true",
        help="if a minimum order or the quantile doesn't fit, exceed the other limits as "
        "little as possible",
    )
    args = parser.parse_args()
    week = read_week(parser, args)
    before = solve(week, week.limits)
    print(f"Order for the week from {week.date:%Y-%m-%d}\n")
    print(plan_report(week, week.limits, before))

    constraints = week.limits
    if args.budget is not None:
        constraints = replace(constraints, budget=args.budget)
    if args.capacity is not None:
        constraints = replace(constraints, capacity=args.capacity)
    if args.min_fill is not None:
        constraints = replace(constraints, min_fill=args.min_fill)
    for supplier, dollars in args.cap:
        constraints = constraints.with_cap(supplier, dollars)
    constraints = replace(
        constraints,
        min_spend=dict(args.min_spend),
        min_units=dict(args.min_units),
        min_each=dict(args.min_each),
        forecast_changes=dict(args.forecast),
        quantile=args.quantile,
        price_changes=dict(args.unit_cost + args.selling_price),
    )
    if constraints == week.limits:
        return
    try:
        try:
            after = solve(week, constraints, before.orders)
        except MinimumClash as clash:
            print(f"\n{clash_report(week, constraints, clash.over)}")
            if not args.go_over:
                parser.exit(1, "\nAdd --go-over to accept that, or leave it out.\n")
            constraints = replace(constraints, over=clash.over)
            after = solve(week, constraints, before.orders)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"\nWith the new limits\n\n{change_report(week, before, after, constraints)}")


if __name__ == "__main__":
    main()
