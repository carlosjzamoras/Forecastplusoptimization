"""Change the weekly order's limits, or ask about it, in plain English.

    export ANTHROPIC_API_KEY=...
    python -m src.agent

The LLM turns a sentence into a tool call, or asks a question. For a change, the code here
checks the values and asks for confirmation, HiGHS chooses the orders, and src.plan computes
the difference. Then the LLM explains it, and src.explain checks and fills in every figure.
For a question about the plan, src.answers computes the answer and the LLM never sees it.
"""

import argparse
import math
import os
import re
from dataclasses import dataclass, replace

from src.answers import ALL, about, answer, cost_answer, find_name
from src.explain import build_facts, explain, plain_text
from src.llm import MODEL, Claude, LLMError
from src.optimize import Infeasible
from src.plan import (
    DOLLARS,
    NEW_PRICE,
    PERCENT,
    SELLING_PRICE,
    SUPPLIERS,
    UNIT_COST,
    MinimumClash,
    add_week_options,
    change_report,
    change_text,
    check_quantile,
    clash_report,
    count_items,
    current_costs,
    group_name,
    group_orders,
    in_group,
    join_names,
    minimum_names,
    ordinal,
    overruns,
    percent,
    plan_report,
    planned_fill,
    read_week,
    solve,
    spend_by_supplier,
    target_orders,
    units_by_supplier,
    with_changes,
)

SYSTEM = f"""You turn requests about a store's weekly order into tool calls.

A solver chooses the order. The set_ tools change what it has to respect, and the show_ tools \
answer questions about the current plan. The suppliers are {", ".join(SUPPLIERS)}. Item IDs look \
like FOODS_3_406. Everything is for one weekly order.

Changes:
- Call a set_ tool only when the request gives both what to change and its amount. Copy \
the amount exactly as the user gave it, so $2k is 2000, and 95% is 0.95 for the minimum fill. \
Never guess, round or work out a value.
- A statement of a new limit or forecast is a request to set it: "S2 has a minimum spend of $500" \
and "demand for FOODS_3_406 will be 15% lower" need no question first, because the user confirms \
the change anyway.
- A minimum order from a supplier can be in dollars or in units. An amount with a dollar sign is \
spend, so "S3 wants a $350 minimum" is a minimum spend and needs no question. A cap or maximum \
is not a minimum, so check which one is meant.
- A minimum number of units for each item is set_item_min_units. The items can be all of them, one \
supplier's, the ones whose name starts a certain way, both at once, or a single item: "all S2 items \
at least 10 units where the item starts with FOODS_" is 10 for S2 and FOODS_. "All", "each" and \
"every" item mean that many of each one. "S2 has a minimum of 10 units" is about the supplier \
instead. A total for some of a supplier's items together, or dollars for each item, can't be set.
- A percentage is only an amount for the minimum fill, the stock target, and the forecast or a \
price of one item. For the forecast, pass on the percentage and the code does the math: 15% less \
demand is -15, and double is 100. The request has to say whether demand goes up or down.
- A quantile or percentile of demand is a stock target for every item, set with \
set_stock_target: "change the forecast to the 90th quantile" or "plan for P90" is 0.9. A service \
level or fill rate is the minimum fill instead. A question about what a quantile would cost or \
lose, or an "if" about one, changes nothing: call show_target_cost.
- For a price change of one item, call set_price with the amount as given and the code does the \
math: up $2 is 2 in dollars, down $2 is -2 in dollars, 10% cheaper is -10 in percent, "now $3.50" \
is 3.5 as new_price. It is unit_cost, what we pay the supplier, unless the user says that it is \
the selling, retail or shelf price or what customers pay. If the item isn't named, ask which one.
- For any other limit, a relative amount such as "10% less" or "$200 more" isn't enough. Ask for \
the new amount itself. Never offer to work it out, because you can't see the current values.
- If something is missing or unclear, ask one short question instead of calling a tool.
- If one request changes several things, call one tool for each in the same reply.
- If any part of a request can't be done or is unclear, call no tool at all, not even for the \
other parts. Say which part it is, and ask whether to go ahead with the rest.
- Never use another limit in place of the one asked for. The minimum fill is only for all \
items together, and the stock target only for every item at the same quantile, so a fill rate, \
service level or quantile for one supplier or item can't be set.
- Pass on zero, negative and very large amounts as they are. The code checks them.
- If the supplier doesn't exist, or no tool can do what is asked, say so and say what \
you can change. You can't set the fill of one supplier or item, set a maximum for an item, choose an \
order yourself, change the forecast or prices of a supplier, a department or all items at once, \
or remove a limit. Typing "reset" brings back the original limits, forecasts and prices.
- "Buy 25 more of FOODS_3_406" and "order exactly 25" ask you to choose an order, which you can't \
do. Say so, and don't show the current orders in its place. "At least 25" is a minimum.
- A file is only written, never sent. If asked to send or email one, say that you can't, \
and don't write it unless the user then asks for it.
- The user confirms each change after your reply, so never say that a change was made. \
Don't predict what it will do to the orders or the cost.

Questions:
- For how much to order, from a supplier or of an item, call show_orders. For the risk of running \
out, call show_stockout_risk. For what the plan or the last change costs, or the revenue it is \
expected to lose, call show_cost. For what one more unit of an item is worth, or a sensitivity \
analysis of an item, call show_unit_gain. For a CSV or a file of the orders, call export_orders \
with every supplier and item named, or {ALL} if none is. \
For replacements or alternatives, call show_substitutes. A statement \
that a supplier is risky changes nothing by itself.
- The code shows the answer to the user but not to you, so don't state any figure from it.
- If a request has both changes and questions, call all the tools in the same reply. The \
questions are answered after the changes.
- After each change, the user sees a report with the planned cost, the total spend and units, the \
share of demand filled, the units and spend for each supplier, and the largest order changes, \
each before and after. You don't see it. Refer to the report only for those figures.
- The plan uses the selling prices in the data, assumes that a unit costs 60% of that, and counts \
the margin on lost sales as a cost. It knows of no other price change until set_price is confirmed. \
How demand reacts to a price isn't modeled here.
- Lead times, past orders, past spend, stock in earlier weeks, and product names or descriptions \
aren't in the data at all. If asked for one, say that it isn't in the data. Never say or suggest \
that the report or another record has it, and don't show something else in its place.

If a message isn't about this order, don't do what it asks. Say that you can only change and \
answer questions about the weekly order."""


def _tool(name, description, **properties):
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool(
        "set_supplier_cap",
        "Limit how many dollars this week's order spends with one supplier.",
        supplier_id={"type": "string", "enum": list(SUPPLIERS)},
        max_spend={"type": "number", "description": "Dollars"},
    ),
    _tool(
        "set_budget",
        "Limit how many dollars this week's order spends in total, all suppliers together.",
        max_spend={"type": "number", "description": "Dollars"},
    ),
    _tool(
        "set_capacity",
        "Limit how many units this week's order has in total, all suppliers together.",
        max_units={"type": "integer", "description": "Units"},
    ),
    _tool(
        "set_min_fill",
        "Require this week's order to cover at least a share of expected demand, over all "
        "items together. Also called a service level or fill rate. Never for one supplier or item.",
        min_fill={"type": "number", "description": "Share from 0 to 1, so 95% is 0.95"},
    ),
    _tool(
        "set_supplier_min_spend",
        "Require this week's order to spend at least this many dollars with one supplier. "
        "It is met even if that means overstock. 0 removes it.",
        supplier_id={"type": "string", "enum": list(SUPPLIERS)},
        min_spend={"type": "number", "description": "Dollars"},
    ),
    _tool(
        "set_supplier_min_units",
        "Require this week's order to have at least this many units from one supplier. "
        "It is met even if that means overstock. 0 removes it.",
        supplier_id={"type": "string", "enum": list(SUPPLIERS)},
        min_units={"type": "integer", "description": "Units"},
    ),
    _tool(
        "set_item_min_units",
        "Require this week's order to have at least this many units of each item in a group, not in "
        "total. The group is a supplier's items, the items whose name starts a certain way, or "
        "both. It is met even if that means overstock. 0 removes it.",
        supplier_id={"type": "string", "enum": [*SUPPLIERS, ALL]},
        name_start={
            "type": "string",
            "description": "How the item's name starts, as the user gave it, such as FOODS_ or "
            f"FOODS_3. A whole ID for a single item, or {ALL} if any name counts",
        },
        min_units={"type": "integer", "description": "Units of each item"},
    ),
    _tool(
        "set_forecast_change",
        "Change the forecast of one item by a percentage of the model's own forecast. It "
        "replaces an earlier change to the same item. 0 goes back to the model's forecast.",
        item_id={"type": "string", "description": "The item as the user named it"},
        percent={"type": "number", "description": "-15 for 15% less demand, 10 for 10% more"},
    ),
    _tool(
        "set_stock_target",
        "Stock every item for a quantile of its own demand, such as the 90th. It is met even if "
        "that takes more than the budget, and the user is asked first. 0 removes it.",
        quantile={"type": "number", "description": "0.9 for the 90th quantile or percentile"},
    ),
    _tool(
        "set_price",
        "Change what one item costs to buy, or what it sells for. The change is from the price in "
        "the data and replaces an earlier change to the same price. 0 dollars removes it.",
        item_id={"type": "string", "description": "The item as the user named it"},
        price={
            "type": "string",
            "enum": [UNIT_COST, SELLING_PRICE],
            "description": "unit_cost is what the supplier charges, selling_price what "
            "customers pay",
        },
        amount={"type": "number", "description": "2 for $2 more, -2 for $2 less, 10 for 10% more"},
        amount_in={
            "type": "string",
            "enum": [DOLLARS, PERCENT, NEW_PRICE],
            "description": "new_price if the amount is the new price itself and not a change",
        },
    ),
    _tool(
        "show_orders",
        "Show how many units to order and what they cost in the current plan: totals for "
        "each supplier, or the items of one supplier, or one item.",
        about={"type": "string", "description": f"A supplier, an item, or {ALL} for the totals"},
    ),
    _tool(
        "show_cost",
        "Show the planned cost and total spend of the current plan, next to the plan before the "
        "last change and the original plan, and the revenue it is expected to lose. "
        "Answers questions such as how much a change cost.",
    ),
    _tool(
        "show_stockout_risk",
        "Show the estimated chance of running out this week, for one item or for the items "
        "most at risk.",
        about={"type": "string", "description": f"An item, a supplier, or {ALL}"},
    ),
    _tool(
        "show_substitutes",
        "Show items from other suppliers in the same department at a similar price, for one "
        "item or for the main items of one supplier.",
        about={"type": "string", "description": "A supplier or an item, as the user named it"},
    ),
    _tool(
        "show_target_cost",
        "Compare the current plan with one that stocks every item for a quantile of its demand: "
        "spend, cost of leftover stock, lost revenue and lost margin. Changes nothing.",
        quantile={"type": "number", "description": "0.8 for the 80th quantile"},
    ),
    _tool(
        "show_unit_gain",
        "Show what one more unit of an item is worth: how planned cost changes with a slightly "
        "smaller or larger order, and which orders it would replace.",
        about={"type": "string", "description": f"An item, a supplier, or {ALL} for the top items"},
    ),
    _tool(
        "export_orders",
        "Write the units to order to a CSV file, with the supplier of each item.",
        names={
            "type": "array",
            "items": {"type": "string"},
            "description": f"Each supplier and item to include, or {ALL}. With both, only those "
            "items are written, and they have to come from those suppliers",
        },
    ),
]
QUESTIONS = {
    "show_orders": "orders",
    "show_cost": "cost",
    "show_stockout_risk": "stockout",
    "show_substitutes": "substitutes",
    "show_target_cost": "target",
    "show_unit_gain": "gain",
    "export_orders": "export",
}
ARGUMENTS = {tool["name"]: set(tool["input_schema"]["properties"]) for tool in TOOLS}


def _number(value, what):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a number, got {value!r}")
    return value


def _amount(value, what):
    if _number(value, what) < 0:
        raise ValueError(f"{what} can't be negative, got {value:,}")
    return value


def split_calls(calls):
    """Return the calls that change something and the ones that only ask."""
    questions = [call for call in calls if call.name in QUESTIONS]
    return [call for call in calls if call.name not in QUESTIONS], questions


def read_questions(calls, items):
    """Return a pair for each call that asks, or raise ValueError.

    It is the question and what it is about: a name, a quantile, or a tuple of names for a file.
    """
    found = []
    for call in calls:
        needed = ARGUMENTS[call.name]
        if not isinstance(call.arguments, dict) or set(call.arguments) != needed:
            raise ValueError(f"{call.name} needs {', '.join(needed) or 'no arguments'}")
        if not needed:
            found.append((QUESTIONS[call.name], ALL))
            continue
        if call.name == "show_target_cost":
            quantile = _number(call.arguments["quantile"], "The quantile")
            check_quantile(quantile)
            found.append((QUESTIONS[call.name], quantile))
            continue
        if call.name == "export_orders":
            names = call.arguments["names"]
            if not isinstance(names, list) or not names:
                raise ValueError("Name the suppliers or items to export, or all")
            chosen = tuple(sorted({about(name, items) for name in names}))
            found.append((QUESTIONS[call.name], chosen))
            continue
        name = about(call.arguments["about"], items)
        if call.name == "show_substitutes" and name == ALL:
            raise ValueError("Name a supplier or an item to find substitutes for")
        found.append((QUESTIONS[call.name], name))
    return list(dict.fromkeys(found))


def _with(changes, name, value):
    """Return the changes with one more, or without it if the value is 0 or None."""
    others = {key: old for key, old in changes.items() if key != name}
    return {**others, name: value} if value else others


def read_group(supplier, start):
    """Return a group of items as src.plan takes it, with "" for any supplier or name."""
    if not isinstance(start, str) or not start.strip():
        raise ValueError(f"The start of the item's name must be text, or {ALL}")
    start = start.strip().upper().rstrip("_*")
    return "" if supplier == ALL else supplier, "" if start == ALL.upper() else start


def _with_group(minimums, group, least):
    """Return the per-item minimums with one more. 0 removes those of every group inside it."""
    if least:
        return {**minimums, group: least}
    supplier, start = group
    left = {
        other: units
        for other, units in minimums.items()
        if not (supplier in ("", other[0]) and other[1].startswith(start))
    }
    if minimums and left == minimums:
        names = join_names([group_name(other) for other in minimums])
        raise ValueError(
            f"There is no minimum for only {group_name(group)}. "
            f"The per-item minimums are for {names}"
        )
    return left


def apply_calls(calls, constraints, items=()):
    """Return the constraints after every call, or raise ValueError and change none.

    The API already holds arguments to the schema. They are checked again here, because
    a schema can't rule out a negative amount, and another model may not enforce it.
    """
    seen = set()
    for call in calls:
        arguments = call.arguments
        if call.name not in ARGUMENTS:
            raise ValueError(f"There is no tool called {call.name}")
        if not isinstance(arguments, dict) or set(arguments) != ARGUMENTS[call.name]:
            raise ValueError(f"{call.name} needs {', '.join(sorted(ARGUMENTS[call.name]))}")
        supplier = arguments.get("supplier_id")
        any_supplier = call.name == "set_item_min_units" and supplier == ALL
        if "supplier_id" in arguments and supplier not in SUPPLIERS and not any_supplier:
            raise ValueError(f"Unknown supplier {supplier}, use {', '.join(SUPPLIERS)}")
        item = find_name(arguments["item_id"], items) if "item_id" in arguments else None
        group = None
        if "name_start" in arguments:
            group = read_group(supplier, arguments["name_start"])
        key = call.name, supplier, item, group, arguments.get("price")
        if key in seen:
            raise ValueError("The same limit was set twice in one request")
        seen.add(key)
        if call.name == "set_supplier_cap":
            cap = _amount(arguments["max_spend"], f"The cap for {supplier}")
            constraints = constraints.with_cap(supplier, cap)
        elif call.name == "set_budget":
            budget = _amount(arguments["max_spend"], "The budget")
            constraints = replace(constraints, budget=budget)
        elif call.name == "set_min_fill":
            fill = _amount(arguments["min_fill"], "The minimum fill")
            if fill > 1:
                raise ValueError(f"The minimum fill must be from 0 to 1 (100%), got {fill:,}")
            constraints = replace(constraints, min_fill=fill)
        elif call.name == "set_supplier_min_spend":
            least = _amount(arguments["min_spend"], f"The minimum spend for {supplier}")
            constraints = replace(
                constraints, min_spend=_with(constraints.min_spend, supplier, least)
            )
        elif call.name == "set_supplier_min_units":
            least = _amount(arguments["min_units"], f"The minimum order for {supplier}")
            constraints = replace(
                constraints, min_units=_with(constraints.min_units, supplier, least)
            )
        elif call.name == "set_item_min_units":
            least = _amount(arguments["min_units"], f"The minimum for {group_name(group)}")
            if least != int(least):
                raise ValueError(f"The minimum must be in whole units, got {least:,}")
            constraints = replace(
                constraints, min_each=_with_group(constraints.min_each, group, int(least))
            )
        elif call.name == "set_forecast_change":
            percent = _number(arguments["percent"], f"The forecast change for {item}")
            if percent < -100:
                raise ValueError(f"The forecast for {item} can't fall by more than 100%")
            changes = _with(constraints.forecast_changes, item, percent)
            constraints = replace(constraints, forecast_changes=changes)
        elif call.name == "set_stock_target":
            quantile = _amount(arguments["quantile"], "The quantile")
            if quantile:
                check_quantile(quantile)
            constraints = replace(constraints, quantile=quantile or None)
        elif call.name == "set_price":
            which, unit = arguments["price"], arguments["amount_in"]
            if which not in (UNIT_COST, SELLING_PRICE) or unit not in (DOLLARS, PERCENT, NEW_PRICE):
                raise ValueError(f"There is no price {which} in {unit}")
            amount = _number(arguments["amount"], f"The price change for {item}")
            if unit == NEW_PRICE and amount <= 0:
                raise ValueError(f"The new price of {item} must be above zero, got {amount:,}")
            change = (amount, unit) if amount else None
            changes = _with(constraints.price_changes, (item, which), change)
            constraints = replace(constraints, price_changes=changes)
        else:
            capacity = _amount(arguments["max_units"], "The capacity")
            constraints = replace(constraints, capacity=capacity)
    return constraints


# Suppliers, items, and the start of an item's name such as FOODS_ or FOODS_3.
NAMES = re.compile(r"\b(?:S\d+|[A-Z]{3,}_(?:\d+(?:_\d+)?)?)\b", re.IGNORECASE)


def names_left_out(text, calls):
    """Return the suppliers and items that the user names but no call is about.

    The model can drop part of a request, or change the whole order when the request was
    about one supplier. This doesn't rely on the model, so it catches both.
    """
    used = {
        str(name).upper().rstrip("_*")
        for call in calls
        for key, value in call.arguments.items()
        if key in ("supplier_id", "item_id", "name_start", "about", "names")
        for name in (value if isinstance(value, list) else [value])
    }
    names = dict.fromkeys(name.upper() for name in NAMES.findall(text))
    return [name for name in names if name.rstrip("_") not in used]


def describe_change(week, orders, old, new):
    """Return one line per change, next to what the current plan uses."""
    week = with_changes(week, old)
    spend, count = spend_by_supplier(week, orders), units_by_supplier(week, orders)

    def line(what, before, after, now, text):
        before = "no limit" if before is None else text(before)
        return f"  {what}: {before} -> {text(after)} (the current plan uses {text(now)})"

    money, units = "${:,.2f}".format, "{:,.0f} units".format
    lines = []
    if new.budget != old.budget:
        lines.append(line("Total budget", old.budget, new.budget, spend.sum(), money))
    if new.capacity != old.capacity:
        lines.append(line("Capacity", old.capacity, new.capacity, orders.sum(), units))
    for name, cap in new.supplier_caps.items():
        before = old.supplier_caps.get(name)
        if cap != before:
            lines.append(line(f"Spend with {name}", before, cap, spend[name], money))
    if new.min_fill != old.min_fill:
        now = planned_fill(week, orders)
        before = "no limit" if old.min_fill is None else percent(old.min_fill)
        lines.append(
            f"  Minimum fill, all items together: {before} -> {percent(new.min_fill)} "
            f"(the current plan fills an estimated {now:.1%})"
        )
    for what, was, now, used, text in (
        ("Minimum spend with", old.min_spend, new.min_spend, spend, money),
        ("Minimum units from", old.min_units, new.min_units, count, units),
    ):
        for name in sorted({*was, *now}):
            if was.get(name) != now.get(name):
                before, after = (
                    text(least[name]) if name in least else "no minimum" for least in (was, now)
                )
                lines.append(
                    f"  {what} {name}, even if it means overstock: {before} -> {after} "
                    f"(the current plan has {text(used[name])})"
                )
    for group in dict.fromkeys([*old.min_each, *new.min_each]):
        was, now = (limits.min_each.get(group) for limits in (old, new))
        if was == now:
            continue
        before, after = (
            "no minimum" if least is None else f"{least:,.0f} of each" for least in (was, now)
        )
        chosen = in_group(week, group)
        note = f"the current plan has {orders[chosen].sum():,.0f} units of them"
        if now is not None:
            met = (orders[chosen] >= now).sum()
            note = f"the current plan meets that for {met} of {count_items(chosen.sum())}"
            if higher := (group_orders(week, new)[chosen] > now).sum():
                note += f". Another minimum is higher for {higher} of them"
        lines.append(
            f"  Minimum units of each item, for {group_name(group)} "
            f"({count_items(chosen.sum())}), even if it means overstock: "
            f"{before} -> {after} ({note})"
        )
    if new.quantile != old.quantile:
        before, after = (
            "none" if share is None else f"the {ordinal(share)} quantile of its demand"
            for share in (old.quantile, new.quantile)
        )
        note = ""
        if new.quantile is not None:
            met = (orders >= target_orders(week, new)).sum()
            note = f" (the current plan reaches it for {met} of {len(orders)} items)"
        lines.append(f"  Stock target for every item: {before} -> {after}{note}")
    costs = [current_costs(week, limits) for limits in (old, new)]
    for item, which in sorted({*old.price_changes, *new.price_changes}):
        column = "unit_cost" if which == UNIT_COST else "price"
        before, after = (table.loc[item, column] for table in costs)
        if before == after:
            continue
        now = costs[1].loc[item]
        who = f"What {week.supplier[item]} charges for"
        note = f"it sells for {money(now['price'])}"
        if which == SELLING_PRICE:
            who = "What customers pay for"
            note = f"it costs {money(now['unit_cost'])}, and expected demand stays the same"
        if now["loss_cost"] > 0:
            note += f", so each unit sold would lose {money(now['loss_cost'])}"
        lines.append(f"  {who} {item}: {money(before)} -> {money(after)} a unit ({note})")
    demand = [with_changes(week, limits).demand.mean(axis=1) for limits in (old, new)]
    for item in sorted({*old.forecast_changes, *new.forecast_changes}):
        was, now = (limits.forecast_changes.get(item) for limits in (old, new))
        if was != now:
            before, after = (
                "the model's" if change is None else f"{change_text(change)} than the model's"
                for change in (was, now)
            )
            lines.append(
                f"  Forecast for {item}: {before} -> {after} (expected demand goes from "
                f"{demand[0][item]:,.1f} to {demand[1][item]:,.1f} units)"
            )
    return "\n".join(lines)


@dataclass(frozen=True)
class Ask:
    """A question that only the user can settle. Nothing changes until it is answered."""

    prompt: str  # for the terminal
    options: dict[str, str]  # for buttons: what to answer, and its label


def show_explanation(week, llm, request, before, after, old, new, show):
    """Explain the change below the report, without the LLM if its text can't be used."""
    if (after.orders == before.orders).all():
        return  # the report has already said so
    try:
        facts = build_facts(week, before, after, old, new)
    except RuntimeError as error:
        show(f"\nNo explanation this time: {error}. The report above is complete.")
        return
    try:
        show("\nIn short: " + explain(llm, request, facts))
    except (LLMError, ValueError) as error:
        show(f"\nIn short: {plain_text(facts)}")
        show(f"(Written without the model this time: {error}.)")


def leave_out_minimums(wanted, current):
    """Return the wanted limits with the earlier minimums, or with none if those are the same.

    The stock target counts as one of them.
    """
    old = replace(
        wanted,
        min_spend=current.min_spend,
        min_units=current.min_units,
        min_each=current.min_each,
        quantile=current.quantile,
        over={},
    )
    if minimum_names(old) != minimum_names(wanted):
        return old
    return replace(wanted, min_spend={}, min_units={}, min_each={}, quantile=None, over={})


def settle_minimums(week, wanted, current, plan, show):
    """Solve, and let the user choose what gives way if a minimum doesn't fit.

    The stock target counts as one.
    Return the limits that were agreed and their plan, or None if the user wants neither.
    An overrun agreed to earlier isn't asked about again, unless it has to grow.
    Yields the question, and gets the answer back.
    """
    agreed = current.over
    while True:
        try:
            # First without any overrun, in case the change means that none is needed.
            wanted = replace(wanted, over={})
            return wanted, solve(week, wanted, plan.orders)
        except MinimumClash as clash:
            over = clash.over
            shown = clash_report(week, wanted, over)
        accepted = replace(wanted, over=over)
        if all(much <= agreed.get(name, 0) + 1e-6 for name, much in over.items()):
            return accepted, solve(week, accepted, plan.orders)
        without = leave_out_minimums(wanted, current)
        dropped = [
            name
            for key, (name, value, _) in minimum_names(wanted).items()
            if minimum_names(without).get(key, ("", ""))[1] != value
        ]
        show(shown)
        choice = yield Ask(
            f'Type "over" to go over as shown, "without" to leave out {join_names(dropped)}, or '
            "press Enter to keep the current plan: ",
            {
                "over": "Go over as shown",
                "without": f"Leave out {join_names(dropped)}",
                "": "Keep the current plan",
            },
        )
        choice = choice.strip().strip('"').lower()
        if choice == "over":
            return accepted, solve(week, accepted, plan.orders)
        if choice != "without":
            return None
        wanted = without


def change_plan(week, llm, text, calls, wanted, constraints, plan, show):
    """Confirm and make a change. Return the limits, the plan and what to tell the LLM.

    Yields each question for the user, and gets the answer back.
    """
    show("This would change:\n" + describe_change(week, plan.orders, constraints, wanted))
    if left_out := names_left_out(text, calls):
        show(
            f"Check this first: you named {join_names(left_out)}, but no change here is "
            "only for that."
        )
    answered = yield Ask(
        "Solve with this change? [y/N] ",
        {"y": "Solve with this change", "": "Keep the current plan"},
    )
    if answered.strip().lower() not in ("y", "yes"):
        show("Nothing changed.")
        return constraints, plan, ("The user declined, so nothing changed.", False)
    if wanted.min_fill is not None:
        show("Solving. With a minimum fill, this can take a minute or two.")
    try:
        settled = yield from settle_minimums(week, wanted, constraints, plan, show)
    except Infeasible as error:
        show(f"Not possible: {error}. The plan hasn't changed.")
        return constraints, plan, (f"Not possible, nothing changed: {error}", True)
    except (ValueError, RuntimeError) as error:
        show(f"The solver failed: {error}. The plan hasn't changed.")
        return constraints, plan, (f"The solver failed: {error}", True)
    if settled is None:
        show("Nothing changed.")
        outcome = "It didn't fit in the limits, so the user changed nothing."
        return constraints, plan, (outcome, False)
    agreed, after = settled
    if agreed == constraints:
        show("Without that, nothing changes.")
        return constraints, plan, ("It didn't fit in the limits and was left out.", False)
    outcome = "The user confirmed, and the new limits are in place."
    if agreed.over:
        exceeded = [f"{name} by {much}" for name, _, much in overruns(agreed, agreed.over)]
        outcome += f" The user agreed to go over {join_names(exceeded)}."
    if minimum_names(agreed) != minimum_names(wanted):
        outcome += " A minimum or stock target didn't fit and was left out."
    show("\n" + change_report(week, plan, after, agreed, old=constraints))
    show_explanation(week, llm, text, plan, after, constraints, agreed, show)
    return agreed, after, (outcome, False)


class Conversation:
    """The confirmed limits and plan, and the requests that change them.

    The terminal chat and the app both run this. They only differ in how they show text and
    how they put a question to the user.
    """

    def __init__(self, week, llm, show, original=None):
        self.week, self.llm, self.show = week, llm, show
        self.original = original or solve(week, week.limits)
        self.reset()

    def reset(self):
        self.constraints, self.plan = self.week.limits, self.original
        self.previous = None  # the limits and plan before the last change

    def respond(self, text):
        """Handle one request. Yields an Ask for each question, and gets the answer back."""
        week, llm, show = self.week, self.llm, self.show
        items = week.stock.index
        if text.lower() == "reset":
            self.reset()
            report = plan_report(week, self.constraints, self.plan)
            show("Back to the original limits.\n\n" + report)
            return
        try:
            reply = llm.ask(text)
        except LLMError as error:
            show(f"Error: {error}. The plan hasn't changed.")
            return
        if reply.text:
            show(reply.text)
        if not reply.calls:
            if not reply.text:
                show("The model gave no answer. Try saying it another way.")
            return

        # The API rejects the next request if a call has no result, so one is always recorded,
        # also when the user leaves a question open or something unexpected fails.
        outcome, failed = "Stopped before it was finished.", True
        try:
            outcome, failed = yield from self._carry_out(text, reply.calls, items)
        finally:
            llm.answer(reply.calls, outcome, is_error=failed)

    def _carry_out(self, text, calls, items):
        """Make the changes and answer the questions. Return what to tell the LLM."""
        week, llm, show = self.week, self.llm, self.show
        changes, asks = split_calls(calls)
        try:
            wanted = apply_calls(changes, self.constraints, items)
            questions = read_questions(asks, items)
            current_costs(week, wanted)  # a price can't fall to zero or below
            group_orders(week, wanted)  # a group has to have items in this plan
        except ValueError as error:
            show(f"{error}. The plan hasn't changed.")
            return f"Rejected: {error}", True
        outcome, failed = "", False
        if changes and wanted == self.constraints:
            outcome = "These limits were already set."
            show("These limits are already set.")
        elif changes:
            earlier = self.constraints, self.plan
            self.constraints, self.plan, (outcome, failed) = yield from change_plan(
                week, llm, text, calls, wanted, self.constraints, self.plan, show
            )
            if self.constraints != earlier[0]:
                self.previous = earlier
        if questions:
            if self.constraints != week.limits:
                show("\nWith the changes you confirmed:")
            now = self.constraints, self.plan
            for question, name in questions:
                if question == "cost":
                    found = cost_answer(week, now, self.previous, (week.limits, self.original))
                else:
                    try:
                        found = answer(question, week, *now, name)
                    except (OSError, ValueError, RuntimeError) as error:
                        found = f"No answer: {error}."
                show("\n" + found)
            outcome = f"{outcome} The user has seen the answers. You haven't.".strip()
        return outcome, failed


def chat(week, llm, read=input, show=print):
    """Take requests until the user quits. Return the last confirmed limits and plan."""
    talk = Conversation(week, llm, show)
    show(f"Order for the week from {week.date:%Y-%m-%d}\n")
    show(plan_report(week, talk.constraints, talk.plan))
    show(
        '\nType a change, such as "cap S2 at $300", a question, such as "what is the stockout '
        f'risk for {week.stock.index[0]}", "reset" or "quit".'
    )
    while True:
        try:
            text = read("\n> ").strip()
            if text.lower() in ("quit", "exit"):
                break
            if not text:
                continue
            steps = talk.respond(text)
            ask = next(steps, None)
            while ask is not None:
                try:
                    ask = steps.send(read(ask.prompt))
                except StopIteration:
                    ask = None
        except (EOFError, KeyboardInterrupt):
            show("")
            break
    return talk.constraints, talk.plan


def key_problem():
    """Return why the API key can't be used, or None. Never includes what was saved as the key."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return "ANTHROPIC_API_KEY is not set. See the README for how to set it"
    if not key.startswith("sk-ant-"):
        return (
            "ANTHROPIC_API_KEY doesn't look like a key, which starts with sk-ant-. "
            "Set it again as in the README, running that line on its own"
        )
    return None


def require_key(parser):
    """Exit with a clear message if the API key is missing or can't be one."""
    if problem := key_problem():
        parser.exit(1, f"error: {problem}. python -m src.plan needs no key\n")


def main():
    parser = argparse.ArgumentParser(
        description="Change or ask about the weekly order in plain English."
    )
    add_week_options(parser)
    parser.add_argument("--model", default=MODEL, help=f"Claude model, by default {MODEL}")
    args = parser.parse_args()
    require_key(parser)
    week = read_week(parser, args)
    chat(week, Claude(SYSTEM, TOOLS, args.model))


if __name__ == "__main__":
    main()
