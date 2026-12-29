"""Explain a changed plan in plain English, with every figure taken from the solver.

The code builds a list of facts from the two plans. Each is a whole clause, such as "spend
with S2 falls from $684.28 to $300.00". The LLM picks the facts that matter and joins them
into sentences by name, as in {spend_S2}. The code rejects the text if it has any number of
its own or if a clause wouldn't fit its sentence, and only then fills the facts in.
"""

import re

from src.optimize import expected_costs, limit_values
from src.plan import (
    SUPPLIERS,
    join_names,
    limit_arguments,
    limit_names,
    money,
    planned_fill,
    spend_by_supplier,
)

N_ITEMS = 3  # the largest order changes that are listed
MAX_FACTS = 6
TRIES = 2

# An explanation that leaves these out doesn't explain the plan.
REQUIRED = ("planned_cost", "limits_that_matter")

SYSTEM = f"""You explain to a store manager why this week's order changed.

A solver chose the orders. You get what the manager asked for and a list of facts from the \
solver. Each fact has a name in braces and a clause that already has its own subject, verb \
and figures. Write two or three short sentences of plain text by joining facts together.

- Write a fact's name in braces where its clause belongs. The clause replaces the name, so \
don't put a subject, verb or preposition of your own next to it. Before a name, use only the \
start of a sentence, a comma, or a joining word: because, as, while, so, and, but, since. \
After it, use only punctuation or a joining word.
- If {{a}} is "sales fall from $9 to $5" and {{b}} is "the price rises from $1 to $2", then \
"{{a}} because {{b}}." is right. "Sales fall to {{a}}" is wrong, because it repeats the clause.
- Never write a number yourself, in digits or in words, such as one, half, double or percent.
- Use {{planned_cost}} and {{limits_that_matter}}, and at most {MAX_FACTS} facts in all, each only \
once. Leave out what matters least.
- Planned cost is the expected cost of running short and of holding stock. It isn't what the \
order costs to buy, which is spend. Don't mix them up.
- Start with the planned cost and why it changes, then where the orders move, then which \
limits hold the plan back. Only give a reason that the facts show."""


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

    guess = "an estimated "
    facts["planned_cost"] = _move(
        "planned cost", before.expected_cost, after.expected_cost, money, guess=guess
    )
    parts = [
        expected_costs(plan.orders, week.stock, week.costs, week.demand)
        for plan in (before, after)
    ]
    facts["shortage_cost"] = _move(
        "the cost of running short", parts[0][0], parts[1][0], money, guess=guess
    )
    facts["holding_cost"] = _move(
        "the cost of leftover stock", parts[0][1], parts[1][1], money, guess=guess
    )
    fill = [100 * planned_fill(week, plan.orders) for plan in (before, after)]
    facts["demand_filled"] = _move(
        "the share of demand covered", *fill, "{:.1f}%".format, 1, guess=guess
    )

    spend = [spend_by_supplier(week, plan.orders) for plan in (before, after)]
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

    worth = limit_values(week.stock, week.costs, week.demand, **limit_arguments(week, new))
    matter = [key for key in now if round(worth[key], 2) > 0]
    if matter:
        verb = "holds" if len(matter) == 1 else "hold"
        names = join_names([now[key][0] for key in matter])
        facts["limits_that_matter"] = f"{names} {verb} the plan back"
    else:
        facts["limits_that_matter"] = "no limit holds the plan back"
    for key in matter:
        facts[f"value_of_{key}"] = (
            f"{now[key][2]} would lower planned cost by about {money(worth[key])}"
        )
    return facts


NUMBER_WORDS = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen"
    r"|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|millions?"
    r"|dozens?|half|halves|halved?|thirds?|quarters?|twice|doubl\w+|tripl\w+|percent\w*)\b",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")

# A clause can only follow or precede these without breaking the sentence.
JOINING = r"(?:because|as|while|so|and|but|since|whereas|although|though)"
BEFORE = re.compile(rf"(?:^|[.!?,;:]\s+|\n\s*|\b{JOINING}\s+)$", re.IGNORECASE)
AFTER = re.compile(rf"\s*(?:$|[.!?,;:]|\n)|\s+{JOINING}\b", re.IGNORECASE)


def check(text, facts, items):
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
        return f"it uses {len(used)} facts, and the most is {MAX_FACTS}"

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

    for match in PLACEHOLDER.finditer(text):
        if not BEFORE.search(text[: match.start()]):
            return f"the words before {match[0]} don't fit, because it is a whole clause"
        if not AFTER.match(text[match.end() :]):
            return f"the words after {match[0]} don't fit, because it is a whole clause"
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
    return fill_in(text, facts)


def prompt(request, facts):
    lines = [f"{{{name}}}: {clause}" for name, clause in facts.items()]
    return "\n".join([f"The manager asked: {request}", "", "Facts:", *lines])


def explain(llm, request, facts, items):
    """Return the explanation with its facts filled in.

    Raises ValueError if the LLM's text still fails the check on the last try, and lets
    an LLMError through. Text that failed is never returned.
    """
    message = prompt(request, facts)
    for _ in range(TRIES):
        text = llm.write(SYSTEM, message).strip()
        problem = check(text, facts, items)
        if problem is None:
            return fill_in(text, facts)
        message = (
            f"{prompt(request, facts)}\n\nYour last try was rejected, because {problem}:\n"
            f"{text}\n\nWrite it again."
        )
    raise ValueError(problem)
