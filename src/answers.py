"""Answer questions about the plan: orders, risk, substitutes, lost sales, one more unit, CSV.

    python -m src.answers orders
    python -m src.answers orders S1
    python -m src.answers stockout FOODS_3_711
    python -m src.answers substitutes S1
    python -m src.answers target 0.8
    python -m src.answers gain FOODS_3_711
    python -m src.answers export S1

Everything is computed here. In the chat, the LLM only picks the question and what it is about.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.optimize import Infeasible, demand_scenarios, expected_costs, optimize_orders, planned_cost
from src.plan import (
    SUPPLIERS,
    MinimumClash,
    add_week_options,
    check_quantile,
    current_forecast,
    join_names,
    limit_arguments,
    lost_sales,
    money,
    ordinal,
    overruns,
    overstock,
    planned_fill,
    read_week,
    solve,
    spend_by_supplier,
    units_by_supplier,
    with_changes,
)

ALL = "all"
ONE_DECIMAL = "{:,.1f}".format
N_ROWS = 10  # the most items listed for a risk or substitutes

# Points read off the demand curve for a risk. The solver uses 20, which only gives steps of 5%.
RISK_POINTS = 1000

# How far a substitute's price can be from the item's, and how many to suggest.
PRICE_RANGE = 0.25
N_SUBSTITUTES = 2

# The order changes shown for one item.
STEPS = (-5, -1, 0, 1, 5, 10)

EXPORTS = Path("data/exports")

NO_NAMES = (
    "The data has no product names or descriptions. These are only items from other suppliers in "
    f"the same department, with a price within {PRICE_RANGE:.0%}. Nobody has checked that shoppers "
    "would accept them."
)


def find_name(text, names):
    """Return which of the names is meant, ignoring case and a word such as "item" before it."""
    if not isinstance(text, str):
        raise ValueError(f"Expected a name, got {text!r}")
    plain = text.strip()
    first, _, rest = plain.partition(" ")
    if rest and first.lower() in ("item", "supplier"):
        plain = rest.strip()
    for name in names:
        if name.upper() == plain.upper():
            return name
    if SUPPLIERS[0] not in names:
        raise ValueError(f'There is no item "{plain}" in this plan. IDs look like FOODS_3_406')
    raise ValueError(
        f'There is no "{plain}" in this plan. The suppliers are {", ".join(SUPPLIERS)}, and item '
        "IDs look like FOODS_3_406"
    )


def about(text, items):
    """Return the supplier, item or "all" that a question is about."""
    return find_name(text, [ALL, *SUPPLIERS, *items])


def _chosen(week, name):
    """Return which items a name covers."""
    if name == ALL:
        return pd.Series(True, index=week.stock.index)
    if name in SUPPLIERS:
        return week.supplier == name
    return pd.Series(week.stock.index == name, index=week.stock.index)


def order_answer(week, constraints, plan, name):
    """Return how much to order, by supplier for "all" and by item for one supplier."""
    week = with_changes(week, constraints)
    if name == ALL:
        table = pd.DataFrame(
            {
                "items": (plan.orders > 0).groupby(week.supplier).sum(),
                "units": units_by_supplier(week, plan.orders),
                "spend": spend_by_supplier(week, plan.orders),
            }
        )
        table.loc["Total"] = table.sum()
        table[["items", "units"]] = table[["items", "units"]].astype(int)
        title = "What to order from each supplier this week:"
    else:
        mine = _chosen(week, name) & ((plan.orders > 0) | (name not in SUPPLIERS))
        if not mine.any():
            return f"Nothing is ordered from {name} this week."
        table = pd.DataFrame(
            {
                "supplier": week.supplier,
                "in stock": week.stock,
                "order": plan.orders,
                "spend": plan.orders * week.costs["unit_cost"],
                "expected demand": week.demand.mean(axis=1).map(ONE_DECIMAL),
                "overstock": overstock(week, plan.orders).map(ONE_DECIMAL),
            }
        )[mine].sort_values("spend", ascending=False, kind="stable")
        title = f"What to order {'from' if name in SUPPLIERS else 'of'} {name} this week, in units:"
        if name in SUPPLIERS:
            spend, units = table["spend"].sum(), table["order"].sum()
            title = f"{title[:-1]} ({units:,.0f} in total, for {money(spend)}):"
    return f"{title}\n{_text(table)}"


def _text(table):
    return table.rename_axis(None).to_string(float_format="{:,.2f}".format)


def stockout_risk(week, constraints, orders):
    """Return the chance, per item, that a week's demand is above stock plus order."""
    demand = demand_scenarios(current_forecast(week, constraints), n=RISK_POINTS)
    return demand.gt(week.stock + orders, axis=0).mean(axis=1)


def _chance(share):
    if share < 0.01:
        return "under 1%"
    return "over 99%" if share > 0.99 else f"{share:.0%}"


def stockout_answer(week, constraints, plan, name):
    """Return the stockout risk of an item, or the items most at risk."""
    now = with_changes(week, constraints)
    risk = stockout_risk(week, constraints, plan.orders)[_chosen(week, name)]
    expected = now.demand.mean(axis=1)
    note = (
        "This is an estimate from the forecasts: the chance that the week's demand is higher than "
        "the stock plus the order."
    )
    if name != ALL and name not in SUPPLIERS:
        stock, order = week.stock[name], plan.orders[name]
        return (
            f"Stockout risk for {name} (from {week.supplier[name]}) this week: "
            f"{_chance(risk[name])}. It has {stock:,.0f} in stock and {order:,.0f} on order, "
            f"against an expected demand of {expected[name]:,.1f}.\n{note}"
        )
    top = risk.sort_values(ascending=False, kind="stable").index[:N_ROWS]
    table = pd.DataFrame(
        {
            "supplier": week.supplier[top],
            "in stock": week.stock[top],
            "order": plan.orders[top],
            "expected demand": expected[top].map(ONE_DECIMAL),
            "risk": risk[top].map(_chance),
        }
    )
    where = "" if name == ALL else f" from {name}"
    return f"The {len(top)} items{where} most likely to run out:\n{_text(table)}\n{note}"


def substitutes(week, item, constraints=None):
    """Return items from other suppliers in the same department, the closest price first."""
    price = with_changes(week, constraints or week.limits).costs["price"]
    # In M5, an item ID is its department and a number.
    department = week.stock.index.str.rsplit("_", n=1).str[0]
    other = (department == item.rsplit("_", 1)[0]) & (week.supplier != week.supplier[item])
    distance = (price[other] - price[item]).abs()
    close = distance[distance <= PRICE_RANGE * price[item] + 1e-9]
    return price[close.sort_values(kind="stable").index[:N_SUBSTITUTES]]


def substitute_answer(week, constraints, plan, name):
    """Return possible substitutes for an item, or for the main items of a supplier."""
    if name == ALL:
        raise ValueError("Name a supplier or an item to find substitutes for")
    week = with_changes(week, constraints)
    price = week.costs["price"]
    spend = (plan.orders * week.costs["unit_cost"])[_chosen(week, name)]
    items = spend.sort_values(ascending=False, kind="stable").index
    lines = []
    for item in items[:N_ROWS]:
        found = substitutes(week, item, constraints)
        options = [
            f"{other} ({week.supplier[other]}, {money(cost)})" for other, cost in found.items()
        ]
        lines.append(f"  {item} ({money(price[item])}): {' or '.join(options) or 'none found'}")
    title = f"Possible substitutes for {name}:"
    if len(items) > N_ROWS:
        title = (
            f"Possible substitutes for the {N_ROWS} items from {name} with the most planned spend, "
            f"of {len(items)}:"
        )
    return "\n".join([title, *lines, NO_NAMES])


def cost_answer(week, now, previous, original):
    """Return what the plan costs, next to the one before the last change and the first one.

    Each is a pair of limits and plan. `previous` is None if nothing was changed yet.
    """
    limits, plan = now
    current = with_changes(week, limits)
    spend = (plan.orders * current.costs["unit_cost"]).sum()
    _, revenue, margin = lost_sales(current, plan.orders)
    lines = [
        f"Planned cost: {money(plan.expected_cost)} (an estimate of what running short and "
        "leftover stock cost this week)",
        f"Spend on the order: {money(spend)}",
        f"Expected lost sales: {money(revenue)} of revenue, of which {money(margin)} is margin "
        "(also an estimate). Planned cost counts the margin",
    ]
    others = [("Before the last change", previous)]
    if previous and previous[0] != original[0]:
        others.append(("With the original limits", original))
    for name, pair in others:
        if pair is None:
            continue
        then, old = pair
        was = (old.orders * with_changes(week, then).costs["unit_cost"]).sum()
        line = f"{name}: planned cost {money(old.expected_cost)}"
        line += f" ({_difference(plan.expected_cost, old.expected_cost)} now)"
        line += f", spend {money(was)} ({_difference(spend, was)} now)"
        if then.forecast_changes != limits.forecast_changes:
            line += ". The forecast was different too, which is part of the difference"
        if then.price_changes != limits.price_changes:
            line += ". Prices were different too, which is part of the difference"
        lines.append(line)
    if previous is None:
        lines.append("Nothing has been changed yet, so there is no other plan to compare with.")
    return "\n".join(lines)


def _difference(now, before):
    # Rounded first, so that it always matches the two figures shown.
    change = round(now, 2) - round(before, 2)
    return f"{'+' if change >= 0 else '-'}{money(abs(change))}"


def target_answer(week, constraints, plan, quantile):
    """Compare the plan with one that stocks every item for a quantile of its demand.

    Nothing is changed. If that plan doesn't fit in the limits, they are exceeded as little as
    possible, and the answer says by how much.
    """
    wanted = replace(constraints, quantile=quantile, over={})
    try:
        other = solve(week, wanted, plan.orders)
    except MinimumClash as clash:
        wanted = replace(wanted, over=clash.over)
        other = solve(week, wanted, plan.orders)
    week = with_changes(week, constraints)
    columns = []
    for orders in (plan.orders, other.orders):
        units, revenue, margin = lost_sales(week, orders)
        _, holding = expected_costs(orders, week.stock, week.costs, week.demand)
        columns.append(
            {
                "Units to order": f"{orders.sum():,.0f}",
                "Spend on the order": (orders * week.costs["unit_cost"]).sum(),
                "Cost of leftover stock": holding,
                "Lost sales, in units": ONE_DECIMAL(units),
                "Lost revenue": revenue,
                "  of which margin": margin,
                "Planned cost": planned_cost(orders, week.stock, week.costs, week.demand),
                "Demand filled": f"{planned_fill(week, orders):.1%}",
            }
        )
    now, then = columns
    name = f"{ordinal(quantile)} quantile"
    shown = [
        {key: value if isinstance(value, str) else money(value) for key, value in column.items()}
        for column in columns
    ]
    table = pd.DataFrame({"current plan": shown[0], name: shown[1]})
    lines = [f"Stocking every item for the {name} of its demand, against the current plan:"]
    lines.append(table.to_string())

    def moves(what, key, digits=2):
        change = round(then[key], digits) - round(now[key], digits)
        return f"{what} {'rises' if change >= 0 else 'falls'} by {money(abs(change))}"

    lines.append(
        f"At the {name}, {moves('spend', 'Spend on the order')} and "
        f"{moves('the cost of leftover stock', 'Cost of leftover stock')}, while "
        f"{moves('lost revenue', 'Lost revenue')}. {moves('Planned cost', 'Planned cost')}."
    )
    if wanted.over:
        exceeded = overruns(wanted, wanted.over)
        over = [f"{much} over {what} of {limit}" for what, limit, much in exceeded]
        lines.append(f"It doesn't fit in the limits: it is {join_names(over)}.")
    else:
        lines.append("It fits in the current limits.")
    lines.append(
        "Lost sales, leftover stock and planned cost are estimates for this week. Compare the cost "
        "of leftover stock with the margin, because the rest of the lost revenue is what the units "
        "would have cost to buy. This is only a comparison, and the plan hasn't changed."
    )
    return "\n".join(lines)


def unit_gains(week, orders, extra=1):
    """Return how much planned cost falls, per item, if only its order grows by `extra` units.

    `week` has to have the current forecast and prices. Limits aren't looked at.
    """

    def cost(units):
        gap = week.demand.sub(week.stock + units, axis=0)
        return (
            week.costs["short_cost"] * gap.clip(lower=0).mean(axis=1)
            + week.costs["hold_cost"] * (-gap).clip(lower=0).mean(axis=1)
            + week.costs["loss_cost"] * units
        )

    return cost(orders) - cost(orders + extra)


def _signed(amount):
    amount = round(amount, 2)
    return f"{'-' if amount < 0 else '+'}{money(abs(amount))}"


def _forced_unit(week, constraints, plan, item):
    """Return what one more unit of an item does to the rest of the order, within the limits.

    `week` has to have the current forecast and prices.
    """
    if constraints.min_fill is not None:
        return "With a minimum fill in place, what the unit would replace isn't worked out."
    limits = limit_arguments(week, constraints)
    floor = limits["floor"]
    floor = pd.Series(0, index=week.stock.index) if floor is None else floor.copy()
    floor[item] = plan.orders[item] + 1
    try:
        other = optimize_orders(week.stock, week.costs, week.demand, **limits | {"floor": floor})
    except Infeasible:
        return "The limits leave no room for that unit, whatever else is ordered less."
    change = (other.orders - plan.orders).drop(item)
    change = change[change != 0].sort_values(kind="stable")
    cost = f"planned cost changes by {_signed(other.expected_cost - plan.expected_cost)}"
    if change.empty:
        return f"The limits have room for that unit. No other order has to change, and {cost}."
    most = [f"{name} {plan.orders[name]} to {other.orders[name]}" for name in change.index[:3]]
    more = f" and {len(change) - 3} more" if len(change) > 3 else ""
    return (
        f"The limits have no room for that unit on its own. The cheapest way to fit it in also "
        f"changes {len(change)} other order{'s' if len(change) > 1 else ''} "
        f"({', '.join(most)}{more}), and then {cost}."
    )


def gain_answer(week, constraints, plan, name):
    """Return what one more unit of an item is worth, or the items where it is worth the most."""
    week = with_changes(week, constraints)
    costs, orders = week.costs, plan.orders
    if name == ALL or name in SUPPLIERS:
        gain = unit_gains(week, orders)[_chosen(week, name)]
        top = gain.sort_values(ascending=False, kind="stable").index[:N_ROWS]
        table = pd.DataFrame(
            {
                "supplier": week.supplier[top],
                "order": orders[top],
                "unit cost": costs["unit_cost"][top].map(money),
                "gain": gain[top].map(_signed),
            }
        )
        where = "" if name == ALL else f" from {name}"
        return (
            f"The {len(top)} items{where} where one more unit is worth the most:\n{_text(table)}\n"
            "The gain is an estimate of how much planned cost falls with one more unit of that "
            "item and no other change. The limits may have no room for it. Ask about one item to "
            "see what it would replace."
        )
    unit_cost, price = costs.loc[name, ["unit_cost", "price"]]
    order = orders[name]
    rows = {}
    risk = {}
    for step in STEPS:
        if order + step < 0:
            continue
        units = orders.copy()
        units[name] += step
        risk[step] = stockout_risk(week, constraints, units)[name]
        rows["current" if step == 0 else f"{step:+d}"] = {
            "order": f"{order + step:,.0f}",
            "spend": money((order + step) * unit_cost),
            "stockout risk": _chance(risk[step]),
            "planned cost": "" if step == 0 else _signed(-unit_gains(week, orders, step)[name]),
        }
    gain = unit_gains(week, orders)[name]
    margin = price - unit_cost
    sells = week.demand.loc[name].gt(week.stock[name] + order).mean()
    lines = [
        f"One more unit of {name}, from {week.supplier[name]}, "
        + (
            f"would lower planned cost by an estimated {money(gain)}."
            if round(gain, 2) > 0
            else f"has nothing to gain. Planned cost would change by an estimated {_signed(-gain)}."
        ),
        f"It costs {money(unit_cost)} and sells for {money(price)}. The solver puts "
        f"the chance that it sells this week at {sells:.0%}. If it does, it "
        + (f"earns the margin of {money(margin)}" if margin >= 0 else f"loses {money(-margin)}")
        + f". If not, holding it costs {money(costs.loc[name, 'hold_cost'])}.",
        pd.DataFrame.from_dict(rows, orient="index").to_string(),
        _forced_unit(week, constraints, plan, name),
    ]
    return "\n".join(lines)


def order_table(week, plan):
    """Return the order as it is written to a CSV file, with one row for every item.

    `week` has to have the current prices, from with_changes.
    """
    return pd.DataFrame(
        {
            "week_from": f"{week.date:%Y-%m-%d}",
            "item_id": week.stock.index,
            "supplier": week.supplier.to_numpy(),
            "order_units": plan.orders.to_numpy(),
            "unit_cost": week.costs["unit_cost"].to_numpy(),
            "spend": (plan.orders * week.costs["unit_cost"]).round(2).to_numpy(),
        }
    )


def export_answer(week, constraints, plan, names):
    """Write the orders to a CSV file and return where it is.

    `names` are suppliers and items. With both, the file has only those items, and each has to
    come from one of those suppliers. Items without an order are left out unless they are named.
    """
    week = with_changes(week, constraints)
    suppliers = [name for name in names if name in SUPPLIERS]
    items = [name for name in names if name not in (ALL, *SUPPLIERS)]
    for item in items:
        if suppliers and week.supplier[item] not in suppliers:
            raise ValueError(
                f"{item} comes from {week.supplier[item]}, not {join_names(suppliers)}, so no file "
                "was written"
            )
    table = order_table(week, plan)
    if items:
        table = table[table["item_id"].isin(items)]
    else:
        table = table[table["order_units"] > 0]
        if suppliers:
            table = table[table["supplier"].isin(suppliers)]
    if table.empty:
        return f"Nothing is ordered from {join_names(suppliers)} this week, so no file was written."
    table = table.sort_values(["supplier", "item_id"])
    chosen = items or suppliers
    label = "_".join(chosen) if 0 < len(chosen) <= 3 else f"{len(chosen)}_items" if chosen else ALL
    # Never written over an earlier file, which may be from another plan.
    EXPORTS.mkdir(parents=True, exist_ok=True)
    stem, number = f"orders_{week.date:%Y-%m-%d}_{label}", 1
    path = EXPORTS / f"{stem}.csv"
    while path.exists():
        number += 1
        path = EXPORTS / f"{stem}_{number}.csv"
    table.to_csv(path, index=False)
    count = f"{len(table)} item{'' if len(table) == 1 else 's'}"
    return (
        f"Wrote {path}: {count}, {table['order_units'].sum():,.0f} units, "
        f"{money(table['spend'].sum())}, with the supplier of each item."
    )


def answer(question, week, constraints, plan, name):
    """Return the answer to a question. `name` is what it is about.

    That is a quantile for "target", a list of names for "export", and one name for the others.
    """
    if question == "target":
        return target_answer(week, constraints, plan, name)
    if question == "gain":
        return gain_answer(week, constraints, plan, name)
    if question == "export":
        return export_answer(week, constraints, plan, name)
    if question == "orders":
        return order_answer(week, constraints, plan, name)
    if question == "stockout":
        return stockout_answer(week, constraints, plan, name)
    return substitute_answer(week, constraints, plan, name)


def main():
    parser = argparse.ArgumentParser(description="Answer a question about the week's plan.")
    parser.add_argument(
        "question", choices=["orders", "stockout", "substitutes", "target", "gain", "export"]
    )
    parser.add_argument(
        "about",
        nargs="*",
        default=[ALL],
        help="a supplier or item, or all. A quantile such as 0.8 for target. Export takes several",
    )
    add_week_options(parser)
    args = parser.parse_args()
    week = read_week(parser, args)
    try:
        if args.question == "target":
            name = float(args.about[0])
            check_quantile(name)
        else:
            names = [about(text, week.stock.index) for text in args.about]
            name = names if args.question == "export" else names[0]
        plan = solve(week, week.limits)
        print(answer(args.question, week, week.limits, plan, name))
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
