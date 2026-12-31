"""Explain a changed plan in plain English, with every figure taken from the solver.

The code builds a list of facts from the two plans. Each is a whole clause, such as "spend
with S2 falls from $684.28 to $300.00". The LLM picks the facts that matter and joins them
into sentences by name, as in {spend_S2}. The code rejects the text if it has any other words
than joining words, such as "because", and only then fills the facts in.
"""

import re

import pandas as pd

from src.optimize import expected_costs
from src.plan import (
    UNIT_COST,
    change_text,
    expected_profit,
    group_name,
    in_group,
    join_names,
    kept_cost,
    limit_names,
    limit_worth,
    minimum_effect,
    minimums_cost,
    minimums_text,
    money,
    overruns,
    planned_fill,
    spend_by_supplier,
    what_is_new,
    with_changes,
)

N_ITEMS = 3  # the largest order changes that are listed
ASKED_FACTS = 6
MAX_FACTS = 7  # one more than asked for, because a changed minimum has more that matters
TRIES = 2

# An explanation that leaves these out doesn't explain the plan.
REQUIRED = ("planned_cost", "limits_that_matter")

# Facts with these names are added to the text that is written without the LLM.
EXTRA = ("over_", "overstock_", "expected_profit")

# The only words of its own that the LLM may use.
WORDS = "because as while so and but since whereas although though".split()

SYSTEM = f"""You explain to a store manager why this week's order changed.

A solver chose the orders. You get what the manager asked for and a list of facts from the \
solver. Each fact has a name in braces and a clause that already has its own subject, verb \
and figures. Write two or three short sentences by joining facts together.

- Write only names in braces, commas, periods and these joining words: {", ".join(WORDS)}. \
No other word is allowed, because it would be a claim that no fact backs. The clause replaces \
the name.
- If {{a}} is "sales fall from $9 to $5" and {{b}} is "the price rises from $1 to $2", then \
"{{a}} because {{b}}." is right. "Sales fall to {{a}}." and "Demand is weak, so {{a}}." are wrong.
- Use {{planned_cost}} and {{limits_that_matter}}, and at most {ASKED_FACTS} facts in all, each \
only once. Leave out what matters least.
- Planned cost is the expected cost of running short and of holding stock. It isn't what the \
order costs to buy, which is spend. Don't mix them up.
- Start with the planned cost and why it changes, then which orders or spend change, then \
which limits hold the plan back. Use because, as, so and since only for a reason that the \
facts show, and otherwise while, and or but.
- If there are facts whose names start with over_ or overstock_, use them before any others, \
because the manager has to know about them.
- If there is a fact called expected_profit, a price changed. Use it right after the planned cost, \
because planned cost can fall when a price gets worse."""


def _move(subject, before, after, text, digits=2, unit="", guess="", plural=False):
    """Return a clause about a change. The code picks the verb, so it can't be wrong."""
    before, after = round(before, digits), round(after, digits)
    end = "" if plural else "s"
    if before == after:
        return f"{subject} stay{end} at {guess}{text(after)}{unit}"
    verb = "rise" if after > before else "fall"
    return f"{subject} {verb}{end} from {guess}{text(before)} to {text(after)}{unit}"


def build_facts(week, before, after, old, new):
    """Return a clause for each fact about a change of plan. `old` and `new` are the limits."""
    facts = {}
    was, now = limit_names(old), limit_names(new)
    for key, (name, value, _) in now.items():
        if key not in was:
            facts[f"new_limit_{key}"] = f"{name} is now {value}"
        elif was[key][1] != value:
            facts[f"new_limit_{key}"] = f"{name} goes from {was[key][1]} to {value}"

    if new.over:
        # One fact however many limits it is, so that the most important ones all fit.
        exceeded = [f"{name} of {limit} by {much}" for name, limit, much in overruns(new, new.over)]
        facts["over_the_limits"] = f"the order goes over {join_names(exceeded)}"
    for supplier in sorted({*new.min_spend, *new.min_units}):
        mine = week.supplier == supplier
        _, _, units, dollars = minimum_effect(with_changes(week, new), after, mine)
        if units > 0:
            added = f"{units:,.0f} units of overstock worth {money(dollars)}"
            facts[f"overstock_{supplier}"] = f"the {supplier} minimum adds {added}"
    if new.min_each:
        # One fact for all groups, because an item can be in several.
        mine = pd.concat([in_group(week, group) for group in new.min_each], axis=1).any(axis=1)
        _, _, units, dollars = minimum_effect(with_changes(week, new), after, mine)
        if units > 0:
            name = "the per-item minimums add"
            if len(new.min_each) == 1:
                name = f"the per-item minimum for {group_name(*new.min_each)} adds"
            facts["overstock_per_item"] = (
                f"{name} {units:,.0f} units of overstock worth {money(dollars)}"
            )

    guess = "an estimated "
    if new.has_minimums:
        added = money(minimums_cost(with_changes(week, new), after))
        facts["cost_of_the_minimums"] = f"the {minimums_text(new)} add {guess}{added} to planned cost"
    for item in [*new.forecast_changes, *(set(old.forecast_changes) - set(new.forecast_changes))]:
        change = new.forecast_changes.get(item)
        if change != old.forecast_changes.get(item):
            now_is = "back to the model's" if change is None else f"now {change_text(change)}"
            facts[f"forecast_{item}"] = f"the forecast for {item} is {now_is}"
    weeks = with_changes(week, old), with_changes(week, new)
    for item, which in sorted({*old.price_changes, *new.price_changes}):
        column, name = "price", "selling price"
        if which == UNIT_COST:
            column, name = "unit_cost", "unit cost"
        prices = [then.costs.loc[item, column] for then in weeks]
        if prices[0] != prices[1]:
            facts[f"{which}_{item}"] = _move(f"the {name} of {item}", *prices, money)
    if new.price_changes != old.price_changes:
        profit = [
            expected_profit(then, plan.orders)
            for then, plan in zip(weeks, (before, after), strict=True)
        ]
        facts["expected_profit"] = _move(
            "expected profit on the week's sales", *profit, money, guess=guess
        )
    if inputs := what_is_new(old, new):
        kept = money(kept_cost(week, before, new))
        facts["cost_of_the_old_orders"] = (
            f"the old orders would cost {guess}{kept} with the new {inputs}"
        )
    facts["planned_cost"] = _move(
        "planned cost", before.expected_cost, after.expected_cost, money, guess=guess
    )
    parts = [
        expected_costs(plan.orders, then.stock, then.costs, then.demand)
        for then, plan in zip(weeks, (before, after), strict=True)
    ]
    facts["shortage_cost"] = _move(
        "the cost of running short", parts[0][0], parts[1][0], money, guess=guess
    )
    facts["holding_cost"] = _move(
        "the cost of leftover stock", parts[0][1], parts[1][1], money, guess=guess
    )
    fill = [
        100 * planned_fill(then, plan.orders)
        for then, plan in zip(weeks, (before, after), strict=True)
    ]
    facts["demand_filled"] = _move(
        "the share of demand covered", *fill, "{:.1f}%".format, 1, guess=guess
    )

    loss = [
        (then.costs["loss_cost"] * plan.orders).sum()
        for then, plan in zip(weeks, (before, after), strict=True)
    ]
    if any(round(amount, 2) for amount in loss):
        facts["loss_below_cost"] = _move(
            "the loss on units bought above their selling price", *loss, money
        )

    spend = [
        spend_by_supplier(then, plan.orders)
        for then, plan in zip(weeks, (before, after), strict=True)
    ]
    facts["total_spend"] = _move("total spend", spend[0].sum(), spend[1].sum(), money)
    for name in spend[0].index:
        facts[f"spend_{name}"] = _move(f"spend with {name}", spend[0][name], spend[1][name], money)
    count = "{:,.0f}".format
    facts["total_units"] = _move(
        "total units", before.orders.sum(), after.orders.sum(), count, 0, plural=True
    )

    change = after.orders - before.orders
    changed = change[change != 0].abs().sort_values(ascending=False, kind="stable")
    verb = "changes" if len(changed) == 1 else "change"
    facts["orders_changed"] = f"{len(changed)} of {len(change)} item orders {verb}"
    for item in changed.index[:N_ITEMS]:
        facts[f"units_{item}"] = _move(
            f"the {week.supplier[item]} order for {item}",
            before.orders[item],
            after.orders[item],
            count,
            0,
            " units",
        )

    worth, shared = limit_worth(week, new)
    matter = [key for key in now if round(worth[key], 2) > 0]
    if matter:
        verb = "holds" if len(matter) == 1 else "hold"
        names = join_names([now[key][0] for key in matter])
        facts["limits_that_matter"] = f"{names} {verb} the plan back"
    else:
        facts["limits_that_matter"] = "no limit holds the plan back"
    # Next to an agreed overrun, a limit is only just wide enough, and the value of one more
    # dollar isn't well defined.
    for key in [] if new.over else [key for key in matter if key not in shared]:
        facts[f"value_of_{key}"] = (
            f"{now[key][2]} would lower planned cost by about {money(worth[key])}"
        )
    return facts


PLACEHOLDER = re.compile(r"\{(\w+)\}")

# The only text allowed is facts with punctuation or up to two joining words between them.
JOIN = rf"(?:(?:{'|'.join(WORDS)})\s+){{0,2}}"
FACT = r"\{\w+\}"
SHAPE = re.compile(
    rf"{JOIN}{FACT}(?:(?:[.;]\s+|,\s+|\s+(?=[a-z])){JOIN}{FACT})*\.?", re.IGNORECASE
)


def check(text, facts):
    """Return what is wrong with the LLM's text, or None if it can be filled in."""
    used = PLACEHOLDER.findall(text)
    unknown = [name for name in used if name not in facts]
    if unknown:
        return f"there is no fact called {{{unknown[0]}}}"
    missing = [name for name in REQUIRED if name not in used]
    if missing:
        return f"{{{missing[0]}}} is missing"
    twice = [name for name in used if used.count(name) > 1]
    if twice:
        return f"{{{twice[0]}}} is used more than once"
    if len(used) > MAX_FACTS:
        return f"it uses {len(used)} facts, and the most is {ASKED_FACTS}"
    for word in re.findall(r"[^\s.,;]+", PLACEHOLDER.sub(" ", text)):
        if word.lower() not in WORDS:
            return f'"{word}" isn\'t a fact, a joining word, a comma or a period'
    if not SHAPE.fullmatch(text):
        return "the facts aren't joined into whole sentences"
    return None


def fill_in(text, facts):
    """Replace each name with its clause, with a capital at the start of a sentence."""

    def clause(match):
        value = facts[match[1]]
        starts = re.search(r"(?:^|[.!?]\s+|\n\s*)$", text[: match.start()])
        return value[0].upper() + value[1:] if starts else value

    return PLACEHOLDER.sub(clause, text)


def plain_text(facts):
    """Return an explanation that needs no LLM, for when its text can't be used."""
    text = "{planned_cost}, and {demand_filled}. {limits_that_matter}."
    text += "".join(f" {{{name}}}." for name in facts if name.startswith(EXTRA))
    return fill_in(text, facts)


def prompt(request, facts):
    lines = [f"{{{name}}}: {clause}" for name, clause in facts.items()]
    return "\n".join([f"The manager asked: {request}", "", "Facts:", *lines])


def explain(llm, request, facts):
    """Return the explanation with its facts filled in.

    Raises ValueError if the LLM's text still fails the check on the last try, and lets
    an LLMError through. Text that failed is never returned.
    """
    message = prompt(request, facts)
    for _ in range(TRIES):
        text = llm.write(SYSTEM, message).strip()
        problem = check(text, facts)
        if problem is None:
            return fill_in(text, facts)
        message = (
            f"{prompt(request, facts)}\n\nYour last try was rejected, because {problem}:\n"
            f"{text}\n\nWrite it again."
        )
    raise ValueError(problem)
