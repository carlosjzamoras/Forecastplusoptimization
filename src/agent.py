"""Change the limits on the weekly order in plain English.

    export ANTHROPIC_API_KEY=...
    python -m src.agent

The LLM only turns a sentence into a tool call, or asks a question. The code here checks
the values and asks for confirmation, HiGHS chooses the orders, and src.plan computes
every number that is shown.
"""

import argparse
import math
import os
from dataclasses import replace

from src.llm import MODEL, Claude, LLMError
from src.plan import (
    SUPPLIERS,
    add_week_options,
    change_report,
    plan_report,
    read_week,
    solve,
    spend_by_supplier,
)

SYSTEM = f"""You turn requests about a store's weekly order into tool calls.

A solver chooses the order. The tools change the limits it has to respect. The suppliers \
are {", ".join(SUPPLIERS)}. Every limit is a maximum for one weekly order.

- Call a tool only when the request gives both the limit to change and its amount. Copy \
the amount exactly as the user gave it, so $2k is 2000. Never guess, round or work out a value.
- If something is missing or unclear, or the amount is relative, such as "10% less", ask \
one short question instead of calling a tool.
- If one request changes several limits, call one tool for each in the same reply.
- Pass on zero, negative and very large amounts as they are. The code checks them.
- If the supplier doesn't exist, or no tool can do what is asked, say so and say what \
you can change. You can't set a minimum, limit a single item, choose an order yourself or \
remove a limit. Typing "reset" brings back the original limits.
- The user confirms each change after your reply, so never say that a change was made. \
Don't predict what it will do to the orders or the cost."""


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
]
ARGUMENTS = {tool["name"]: set(tool["input_schema"]["properties"]) for tool in TOOLS}


def _amount(value, what):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if value < 0:
        raise ValueError(f"{what} can't be negative, got {value:,}")
    return value


def apply_calls(calls, constraints):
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
        if (call.name, supplier) in seen:
            raise ValueError("The same limit was set twice in one request")
        seen.add((call.name, supplier))
        if call.name == "set_supplier_cap":
            if supplier not in SUPPLIERS:
                raise ValueError(f"Unknown supplier {supplier}, use {', '.join(SUPPLIERS)}")
            cap = _amount(arguments["max_spend"], f"The cap for {supplier}")
            constraints = constraints.with_cap(supplier, cap)
        elif call.name == "set_budget":
            budget = _amount(arguments["max_spend"], "The budget")
            constraints = replace(constraints, budget=budget)
        else:
            capacity = _amount(arguments["max_units"], "The capacity")
            constraints = replace(constraints, capacity=capacity)
    return constraints


def describe_change(week, orders, old, new):
    """Return one line per changed limit, next to what the current plan uses."""
    spend = spend_by_supplier(week, orders)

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
    return "\n".join(lines)


def chat(week, llm, read=input, show=print):
    """Take requests until the user quits. Return the last confirmed limits and plan."""
    original = solve(week, week.limits)
    constraints, plan = week.limits, original
    show(f"Order for the week from {week.date:%Y-%m-%d}\n")
    show(plan_report(week, constraints, plan))
    show('\nType a change, such as "cap S2 at $300", "reset" or "quit".')
    while True:
        try:
            text = read("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            show("")
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset":
            constraints, plan = week.limits, original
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

        try:
            wanted = apply_calls(reply.calls, constraints)
        except ValueError as error:
            llm.answer(reply.calls, f"Rejected: {error}", is_error=True)
            show(f"{error}. The plan hasn't changed.")
            continue
        if wanted == constraints:
            llm.answer(reply.calls, "These limits were already set.")
            show("These limits are already set.")
            continue

        show("This would change:\n" + describe_change(week, plan.orders, constraints, wanted))
        try:
            confirmed = read("Solve with this change? [y/N] ").strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            show("")
            break
        if not confirmed:
            llm.answer(reply.calls, "The user declined, so nothing changed.")
            show("Nothing changed.")
            continue

        try:
            after = solve(week, wanted, plan.orders)
        except (ValueError, RuntimeError) as error:
            llm.answer(reply.calls, f"The solver failed: {error}", is_error=True)
            show(f"The solver failed: {error}. The plan hasn't changed.")
            continue
        llm.answer(reply.calls, "The user confirmed, and the new limits are in place.")
        show("\n" + change_report(week, plan, after, wanted))
        constraints, plan = wanted, after
    return constraints, plan


def main():
    parser = argparse.ArgumentParser(description="Change the weekly order in plain English.")
    add_week_options(parser)
    parser.add_argument("--model", default=MODEL, help=f"Claude model, by default {MODEL}")
    args = parser.parse_args()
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
    week = read_week(parser, args)
    chat(week, Claude(SYSTEM, TOOLS, args.model))


if __name__ == "__main__":
    main()
