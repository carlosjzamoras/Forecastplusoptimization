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
from dataclasses import replace

from src.answers import ALL, about, answer, cost_answer, find_name
from src.explain import build_facts, explain, plain_text
from src.llm import MODEL, Claude, LLMError
from src.optimize import Infeasible
from src.plan import (
    SUPPLIERS,
    MinimumClash,
    add_week_options,
    change_report,
    change_text,
    clash_report,
    join_names,
    minimum_names,
    overruns,
    percent,
    plan_report,
    planned_fill,
    read_week,
    solve,
    spend_by_supplier,
    units_by_supplier,
    with_forecast,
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
- A minimum order from a supplier can be in dollars or in units. A cap or maximum is not a \
minimum, so check which one is meant.
- A percentage is only an amount for the minimum fill and for the forecast of one item. For the \
forecast, pass on the percentage and the code does the math: 15% less demand is -15, and double \
is 100. The request has to say whether demand goes up or down.
- For any other limit, a relative amount such as "10% less" or "$200 more" isn't enough. Ask for \
the new amount itself. Never offer to work it out, because you can't see the current values.
- If something is missing or unclear, ask one short question instead of calling a tool.
- If one request changes several things, call one tool for each in the same reply.
- If any part of a request can't be done or is unclear, call no tool at all, not even for the \
other parts. Say which part it is, and ask whether to go ahead with the rest.
- Never use another limit in place of the one asked for. The minimum fill is only for all \
items together, so a fill rate or service level for one supplier or item can't be set.
- Pass on zero, negative and very large amounts as they are. The code checks them.
- If the supplier doesn't exist, or no tool can do what is asked, say so and say what \
you can change. You can't set the fill of one supplier or item, limit a single item, choose an \
order yourself, change the forecast of a supplier, a department or all items at once, or remove \
a limit. Typing "reset" brings back the original limits and forecasts.
- The user confirms each change after your reply, so never say that a change was made. \
Don't predict what it will do to the orders or the cost.

Questions:
- For how much to order, from a supplier or of an item, call show_orders. For the risk of running \
out, call show_stockout_risk. For what the plan or the last change costs, call show_cost. \
For replacements or alternatives, call show_substitutes. A statement \
that a supplier is risky changes nothing by itself.
- The code shows the answer to the user but not to you, so don't state any figure from it.
- If a request has both changes and questions, call all the tools in the same reply. The \
questions are answered after the changes.
- After each change, the user sees a report with the planned cost, the total spend and units, the \
share of demand filled, the units and spend for each supplier, and the largest order changes, \
each before and after. You don't see it. Refer to the report only for those figures.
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
        "set_forecast_change",
        "Change the forecast of one item by a percentage of the model's own forecast. It "
        "replaces an earlier change to the same item. 0 goes back to the model's forecast.",
        item_id={"type": "string", "description": "The item as the user named it"},
        percent={"type": "number", "description": "-15 for 15% less demand, 10 for 10% more"},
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
        "last change and the original plan. Answers questions such as how much a change cost.",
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
]
QUESTIONS = {
    "show_orders": "orders",
    "show_cost": "cost",
    "show_stockout_risk": "stockout",
    "show_substitutes": "substitutes",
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
    """Return a (question, name) pair for each call that asks, or raise ValueError."""
    found = []
    for call in calls:
        needed = ARGUMENTS[call.name]
        if not isinstance(call.arguments, dict) or set(call.arguments) != needed:
            raise ValueError(f"{call.name} needs {', '.join(needed) or 'no arguments'}")
        if not needed:
            found.append((QUESTIONS[call.name], ALL))
            continue
        name = about(call.arguments["about"], items)
        if call.name == "show_substitutes" and name == ALL:
            raise ValueError("Name a supplier or an item to find substitutes for")
        found.append((QUESTIONS[call.name], name))
    return list(dict.fromkeys(found))


def _with(changes, name, value):
    """Return the changes with one more, or without it if the value is 0."""
    others = {key: old for key, old in changes.items() if key != name}
    return {**others, name: value} if value else others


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
        if "supplier_id" in arguments and supplier not in SUPPLIERS:
            raise ValueError(f"Unknown supplier {supplier}, use {', '.join(SUPPLIERS)}")
        item = find_name(arguments["item_id"], items) if "item_id" in arguments else None
        if (call.name, supplier, item) in seen:
            raise ValueError("The same limit was set twice in one request")
        seen.add((call.name, supplier, item))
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
        elif call.name == "set_forecast_change":
            percent = _number(arguments["percent"], f"The forecast change for {item}")
            if percent < -100:
                raise ValueError(f"The forecast for {item} can't fall by more than 100%")
            changes = _with(constraints.forecast_changes, item, percent)
            constraints = replace(constraints, forecast_changes=changes)
        else:
            capacity = _amount(arguments["max_units"], "The capacity")
            constraints = replace(constraints, capacity=capacity)
    return constraints


NAMES = re.compile(r"\b(?:S\d+|[A-Z]+_\d+_\d+)\b", re.IGNORECASE)


def names_left_out(text, calls):
    """Return the suppliers and items that the user names but no call is about.

    The model can drop part of a request, or change the whole order when the request was
    about one supplier. This doesn't rely on the model, so it catches both.
    """
    used = {
        str(value).upper()
        for call in calls
        for key, value in call.arguments.items()
        if key in ("supplier_id", "item_id", "about")
    }
    names = dict.fromkeys(name.upper() for name in NAMES.findall(text))
    return [name for name in names if name not in used]


def describe_change(week, orders, old, new):
    """Return one line per change, next to what the current plan uses."""
    week = with_forecast(week, old)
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
    demand = [with_forecast(week, limits).demand.mean(axis=1) for limits in (old, new)]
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
    """Return the wanted limits with the earlier minimums, or with none if those are the same."""
    old = replace(wanted, min_spend=current.min_spend, min_units=current.min_units, over={})
    same = (old.min_spend, old.min_units) == (wanted.min_spend, wanted.min_units)
    return wanted.without_minimums() if same else old


def settle_minimums(week, wanted, current, plan, read, show):
    """Solve, and let the user choose what gives way if a supplier minimum doesn't fit.

    Return the limits that were agreed and their plan, or None if the user wants neither.
    An overrun agreed to earlier isn't asked about again, unless it has to grow.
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
        choice = read(
            f'Type "over" to go over as shown, "without" to leave out {join_names(dropped)}, or '
            "press Enter to keep the current plan: "
        )
        choice = choice.strip().strip('"').lower()
        if choice == "over":
            return accepted, solve(week, accepted, plan.orders)
        if choice != "without":
            return None
        wanted = without


def change_plan(week, llm, text, calls, wanted, constraints, plan, read, show):
    """Confirm and make a change. Return the limits, the plan and what to tell the LLM."""
    show("This would change:\n" + describe_change(week, plan.orders, constraints, wanted))
    if left_out := names_left_out(text, calls):
        show(
            f"Check this first: you named {join_names(left_out)}, but no change here is "
            "only for that."
        )
    if read("Solve with this change? [y/N] ").strip().lower() not in ("y", "yes"):
        show("Nothing changed.")
        return constraints, plan, ("The user declined, so nothing changed.", False)
    if wanted.min_fill is not None:
        show("Solving. With a minimum fill, this can take a minute or two.")
    try:
        settled = settle_minimums(week, wanted, constraints, plan, read, show)
    except Infeasible as error:
        show(f"Not possible: {error}. The plan hasn't changed.")
        return constraints, plan, (f"Not possible, nothing changed: {error}", True)
    except (ValueError, RuntimeError) as error:
        show(f"The solver failed: {error}. The plan hasn't changed.")
        return constraints, plan, (f"The solver failed: {error}", True)
    if settled is None:
        show("Nothing changed.")
        return constraints, plan, ("The minimum didn't fit, so the user changed nothing.", False)
    agreed, after = settled
    if agreed == constraints:
        show("Without that minimum, nothing changes.")
        return constraints, plan, ("The minimum didn't fit and was left out.", False)
    outcome = "The user confirmed, and the new limits are in place."
    if agreed.over:
        exceeded = [f"{name} by {much}" for name, _, much in overruns(agreed, agreed.over)]
        outcome += f" The user agreed to go over {join_names(exceeded)}."
    if (agreed.min_spend, agreed.min_units) != (wanted.min_spend, wanted.min_units):
        outcome += " A supplier minimum didn't fit and was left out."
    show("\n" + change_report(week, plan, after, agreed))
    show_explanation(week, llm, text, plan, after, constraints, agreed, show)
    return agreed, after, (outcome, False)


def chat(week, llm, read=input, show=print):
    """Take requests until the user quits. Return the last confirmed limits and plan."""
    original = solve(week, week.limits)
    constraints, plan = week.limits, original
    previous = None  # the limits and plan before the last change
    items = week.stock.index
    show(f"Order for the week from {week.date:%Y-%m-%d}\n")
    show(plan_report(week, constraints, plan))
    show(
        '\nType a change, such as "cap S2 at $300", a question, such as "what is the stockout '
        f'risk for {items[0]}", "reset" or "quit".'
    )
    while True:
        try:
            text = read("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            show("")
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset":
            constraints, plan, previous = week.limits, original, None
            show("Back to the original limits.\n\n" + plan_report(week, constraints, plan))
            continue
        if not text:
            continue

        try:
            reply = llm.ask(text)
        except LLMError as error:
            show(f"Error: {error}. The plan hasn't changed.")
            continue
        if reply.text:
            show(reply.text)
        if not reply.calls:
            if not reply.text:
                show("The model gave no answer. Try saying it another way.")
            continue

        changes, asks = split_calls(reply.calls)
        try:
            wanted = apply_calls(changes, constraints, items)
            questions = read_questions(asks, items)
        except ValueError as error:
            llm.answer(reply.calls, f"Rejected: {error}", is_error=True)
            show(f"{error}. The plan hasn't changed.")
            continue
        outcome, failed = "", False
        if changes and wanted == constraints:
            outcome = "These limits were already set."
            show("These limits are already set.")
        elif changes:
            earlier = constraints, plan
            try:
                constraints, plan, (outcome, failed) = change_plan(
                    week, llm, text, reply.calls, wanted, constraints, plan, read, show
                )
            except (EOFError, KeyboardInterrupt):
                show("")
                break
            if constraints != earlier[0]:
                previous = earlier
        if questions:
            if constraints != week.limits:
                show("\nWith the limits and forecasts you confirmed:")
            for question, name in questions:
                if question == "cost":
                    first = week.limits, original
                    text = cost_answer(week, (constraints, plan), previous, first)
                else:
                    text = answer(question, week, constraints, plan, name)
                show("\n" + text)
            outcome = f"{outcome} The user has seen the answers. You haven't.".strip()
        llm.answer(reply.calls, outcome, is_error=failed)
    return constraints, plan


def require_key(parser):
    """Exit with a clear message if the API key is missing or can't be one."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        parser.exit(
            1,
            "error: ANTHROPIC_API_KEY is not set. See the README for how to set it, or use "
            "python -m src.plan, which needs no key\n",
        )
    if not key.startswith("sk-ant-"):
        parser.exit(
            1,
            "error: ANTHROPIC_API_KEY doesn't look like a key, which starts with sk-ant-. "
            "Set it again as in the README, running that line on its own\n",
        )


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
