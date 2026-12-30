"""Answer questions about the plan: orders, stockout risk and substitutes.

    python -m src.answers orders
    python -m src.answers orders S1
    python -m src.answers stockout FOODS_3_711
    python -m src.answers substitutes S1

Everything is computed here. In the chat, the LLM only picks the question and what it is about.
"""

import argparse

import pandas as pd

from src.optimize import demand_scenarios
from src.plan import (
    SUPPLIERS,
    add_week_options,
    current_forecast,
    money,
    overstock,
    read_week,
    solve,
    spend_by_supplier,
    units_by_supplier,
    with_forecast,
)

ALL = "all"
ONE_DECIMAL = "{:,.1f}".format
N_ROWS = 10  # the most items listed for a risk or substitutes

# Points read off the demand curve for a risk. The solver uses 20, which only gives steps of 5%.
RISK_POINTS = 1000

# How far a substitute's price can be from the item's, and how many to suggest.
PRICE_RANGE = 0.25
N_SUBSTITUTES = 2

NO_NAMES = (
    "M5 has no product names or descriptions. These are only items from other suppliers in the "
    f"same department, with a price within {PRICE_RANGE:.0%}. Nobody has checked that shoppers "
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
        week = with_forecast(week, constraints)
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
    now = with_forecast(week, constraints)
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


def substitutes(week, item):
    """Return items from other suppliers in the same department, the closest price first."""
    price = (week.costs["unit_cost"] + week.costs["short_cost"]).round(2)
    # In M5, an item ID is its department and a number.
    department = week.stock.index.str.rsplit("_", n=1).str[0]
    other = (department == item.rsplit("_", 1)[0]) & (week.supplier != week.supplier[item])
    distance = (price[other] - price[item]).abs()
    close = distance[distance <= PRICE_RANGE * price[item] + 1e-9]
    return price[close.sort_values(kind="stable").index[:N_SUBSTITUTES]]


def substitute_answer(week, plan, name):
    """Return possible substitutes for an item, or for the main items of a supplier."""
    if name == ALL:
        raise ValueError("Name a supplier or an item to find substitutes for")
    price = (week.costs["unit_cost"] + week.costs["short_cost"]).round(2)
    spend = (plan.orders * week.costs["unit_cost"])[_chosen(week, name)]
    items = spend.sort_values(ascending=False, kind="stable").index
    lines = []
    for item in items[:N_ROWS]:
        found = substitutes(week, item)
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
    spend = (plan.orders * week.costs["unit_cost"]).sum()
    lines = [
        f"Planned cost: {money(plan.expected_cost)} (an estimate of what running short and "
        "leftover stock cost this week)",
        f"Spend on the order: {money(spend)}",
    ]
    others = [("Before the last change", previous)]
    if previous and previous[0] != original[0]:
        others.append(("With the original limits", original))
    for name, pair in others:
        if pair is None:
            continue
        then, old = pair
        was = (old.orders * week.costs["unit_cost"]).sum()
        line = f"{name}: planned cost {money(old.expected_cost)}"
        line += f" ({_difference(plan.expected_cost, old.expected_cost)} now)"
        line += f", spend {money(was)} ({_difference(spend, was)} now)"
        if then.forecast_changes != limits.forecast_changes:
            line += ". The forecast was different too, which is part of the difference"
        lines.append(line)
    if previous is None:
        lines.append("Nothing has been changed yet, so there is no other plan to compare with.")
    return "\n".join(lines)


def _difference(now, before):
    # Rounded first, so that it always matches the two figures shown.
    change = round(now, 2) - round(before, 2)
    return f"{'+' if change >= 0 else '-'}{money(abs(change))}"


def answer(question, week, constraints, plan, name):
    """Return the answer to "orders", "stockout" or "substitutes" about a name."""
    if question == "orders":
        return order_answer(week, constraints, plan, name)
    if question == "stockout":
        return stockout_answer(week, constraints, plan, name)
    return substitute_answer(week, plan, name)


def main():
    parser = argparse.ArgumentParser(description="Answer a question about the week's plan.")
    parser.add_argument("question", choices=["orders", "stockout", "substitutes"])
    parser.add_argument("about", nargs="?", default=ALL, help="a supplier or item, or all")
    add_week_options(parser)
    args = parser.parse_args()
    week = read_week(parser, args)
    try:
        name = about(args.about, week.stock.index)
        plan = solve(week, week.limits)
        print(answer(args.question, week, week.limits, plan, name))
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
