"""Explain a changed plan in plain English, with every figure taken from the solver.

The code builds a list of facts from the two plans. The LLM writes the sentences, but it
puts a fact's name, such as {planned_cost}, wherever a figure belongs. The code rejects the
text if it has any number of its own, and only then fills the figures in.
"""

import re
from dataclasses import dataclass

from src.optimize import expected_costs, limit_values
from src.plan import (
    SUPPLIERS,
    limit_arguments,
    percent,
    planned_fill,
    spend_by_supplier,
)

N_ITEMS = 5  # the largest order changes that are listed
TRIES = 2

# An explanation that leaves these out doesn't explain the plan.
REQUIRED = ("planned_cost", "limits_that_matter")

SYSTEM = """You explain to a store manager why this week's order changed.

A solver chose the orders. You get what the manager asked for and a list of facts from the \
solver. Each fact has a name in braces, what it measures, and its value. Write three to five \
short sentences of plain text, with no headings, lists or bold.

- Wherever a figure belongs, write the fact's name in braces, such as {planned_cost}. The \
value is filled in for you, exactly as it is listed, so make the sentence read well with it: \
"Planned cost goes {planned_cost}."
- Never write a number yourself, in digits or in words. That includes words such as one, \
two, half, double and percent. If something has no fact, leave it out.
- In the same sentence as a figure, say what it measures, using the word given with it.
- Use {planned_cost} and {limits_that_matter}, and pick the other facts that matter most.
- Planned cost is the expected cost of running short and of holding stock. It isn't what the \
order costs to buy, which is spend. Don't mix them up.
- Start with what the change does to the planned cost, then say where the orders moved and \
which limits hold the plan back. Only give a reason that the facts show."""


@dataclass(frozen=True)
class Fact:
    about: str  # what it measures, told to the LLM
    value: str  # what is filled in
    word: str = ""  # must be in the same sentence, or the figure could be about anything


def money(amount):
    return f"${amount:,.2f}"


def units(amount):
    return f"{amount:,.0f}"


def _move(before, after, text, digits, unit="", guess="", gap=None):
    """Describe a change as one value, so that before and after can't be swapped."""
    # The change is between the figures as shown, so that they always add up.
    before, after = round(before, digits), round(after, digits)
    change = after - before
    if not round(change, digits):
        return f"unchanged at {guess}{text(after)}{unit}"
    sign = "+" if change > 0 else "-"
    size = (gap or text)(abs(change))
    return f"from {guess}{text(before)} to {text(after)}{unit} ({sign}{size})"


def limit_names(constraints):
    """Return each limit that is set, with what to call it, its value and what loosens it."""
    names = {}
    if constraints.budget is not None:
        names["budget"] = ("the total budget", money(constraints.budget), "extra dollar")
    if constraints.capacity is not None:
        names["capacity"] = ("the capacity", f"{constraints.capacity:,.0f} units", "extra unit")
    for supplier, cap in constraints.supplier_caps.items():
        names[supplier] = (f"the {supplier} cap", money(cap), "extra dollar")
    if constraints.min_fill is not None:
        names["min_fill"] = (
            "the minimum fill",
            percent(constraints.min_fill),
            "percentage point less",
        )
    return names


def _join(names):
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def build_facts(week, before, after, old, new):
    """Return the facts about a change of plan, by name. `old` and `new` are the limits."""
    facts = {}
    was, now = limit_names(old), limit_names(new)
    word = {"budget": "budget", "capacity": "capacity", "min_fill": "fill"}
    for key, (name, value, _) in now.items():
        earlier = was[key][1] if key in was else "no limit"
        if value != earlier:
            facts[f"new_limit_{key}"] = Fact(
                f"{name}, which the manager changed",
                f"from {earlier} to {value}",
                word.get(key, key),
            )

    facts["planned_cost"] = Fact(
        "planned cost, which is shortage cost plus holding cost",
        _move(before.expected_cost, after.expected_cost, money, 2, guess="an estimated "),
        "planned cost",
    )
    parts = [
        expected_costs(plan.orders, week.stock, week.costs, week.demand)
        for plan in (before, after)
    ]
    for i, (name, about) in enumerate(
        [("shortage", "margin lost by running short"), ("holding", "cost of leftover stock")]
    ):
        facts[f"{name}_cost"] = Fact(
            f"{name} cost, the expected {about}",
            _move(parts[0][i], parts[1][i], money, 2, guess="an estimated "),
            name,
        )
    fill = [100 * planned_fill(week, plan.orders) for plan in (before, after)]
    facts["demand_filled"] = Fact(
        "share of expected demand that stock and orders cover",
        _move(
            *fill, "{:.1f}%".format, 1, guess="an estimated ", gap="{:.1f} points".format
        ),
        "demand",
    )

    spend = [spend_by_supplier(week, plan.orders) for plan in (before, after)]
    facts["total_spend"] = Fact(
        "total spend on the order", _move(spend[0].sum(), spend[1].sum(), money, 2), "spend"
    )
    for name in spend[0].index:
        facts[f"spend_{name}"] = Fact(
            f"spend with {name}", _move(spend[0][name], spend[1][name], money, 2), name
        )
    facts["total_units"] = Fact(
        "total units ordered",
        _move(before.orders.sum(), after.orders.sum(), units, 0, " units"),
        "units",
    )

    change = after.orders - before.orders
    for name, count, about in [
        ("orders_changed", (change != 0).sum(), "item orders that change"),
        ("orders_raised", (change > 0).sum(), "item orders that go up"),
        ("orders_cut", (change < 0).sum(), "item orders that go down"),
    ]:
        facts[name] = Fact(about, f"{count} of {len(change)}", "order")
    largest = change[change != 0].abs().sort_values(ascending=False, kind="stable")
    for item in largest.index[:N_ITEMS]:
        facts[f"units_{item}"] = Fact(
            f"units ordered of {item}, supplied by {week.supplier[item]}",
            _move(before.orders[item], after.orders[item], units, 0, " units"),
            item,
        )

    worth = limit_values(week.stock, week.costs, week.demand, **limit_arguments(week, new))
    matter = [key for key in now if round(worth[key], 2) > 0]
    facts["limits_that_matter"] = Fact(
        "the limits that hold the plan back, so loosening them would lower the planned cost",
        _join([now[key][0] for key in matter]) if matter else "none of the limits",
    )
    for key in matter:
        name, _, step = now[key]
        facts[f"value_of_{key}"] = Fact(
            f"how much loosening {name} would lower the planned cost",
            f"about {money(worth[key])} per {step}",
            word.get(key, key),
        )
    return facts


NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen"
    r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|millions?"
    r"|dozens?|half|halves|halved?|thirds?|quarters?|twice|doubl\w+|tripl\w+|percent\w*)\b",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def check(text, facts, items):
    """Return what is wrong with the LLM's text, or None if every figure is a fact."""
    used = PLACEHOLDER.findall(text)
    unknown = [name for name in used if name not in facts]
    if unknown:
        return f"there is no fact called {{{unknown[0]}}}"
    missing = [name for name in REQUIRED if name not in used]
    if missing:
        return f"{{{missing[0]}}} is missing"

    # Names such as S2 and FOODS_3_406 have digits of their own, so set real ones aside.
    names = {*items, *SUPPLIERS}
    words = PLACEHOLDER.sub(" ", text)
    rest = re.sub(r"\w+", lambda word: "" if word[0] in names else word[0], words)
    # isnumeric also catches characters such as ½.
    number = next((word for word in rest.split() if any(c.isnumeric() for c in word)), None)
    if number is None and (found := NUMBER_WORDS.search(rest) or re.search(r"[$%]", rest)):
        number = found[0]
    if number is not None:
        return f'"{number}" is a number that isn\'t a fact in braces'
    if "{" in rest or "}" in rest:
        return "a brace isn't part of a fact's name"

    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        said = PLACEHOLDER.sub(" ", sentence)
        for name in PLACEHOLDER.findall(sentence):
            word = facts[name].word
            if not re.search(rf"\b{re.escape(word)}", said, re.IGNORECASE):
                return f'the sentence with {{{name}}} must say "{word}"'
    return None


def prompt(request, facts):
    lines = [
        f"{{{name}}}: {fact.about}" + (f' (say "{fact.word}")' if fact.word else "")
        + f": {fact.value}"
        for name, fact in facts.items()
    ]
    return "\n".join([f"The manager asked: {request}", "", "Facts:", *lines])


def explain(llm, request, facts, items):
    """Return the explanation with its figures filled in.

    Raises ValueError if the LLM's text still fails the check on the last try, and lets
    an LLMError through. Text that failed is never returned.
    """
    message = prompt(request, facts)
    for _ in range(TRIES):
        text = llm.write(SYSTEM, message)
        problem = check(text, facts, items)
        if problem is None:
            return PLACEHOLDER.sub(lambda match: facts[match[1]].value, text)
        message = (
            f"{prompt(request, facts)}\n\nYour last try was rejected, because {problem}:\n"
            f"{text}\n\nWrite it again."
        )
    raise ValueError(problem)
