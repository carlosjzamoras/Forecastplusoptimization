"""The model's text is faked here. What is tested is what the code lets through."""

import re
from dataclasses import replace

import pytest

from src.explain import SYSTEM, Fact, build_facts, check, explain, prompt
from src.plan import change_report, solve, spend_by_supplier
from tests.test_plan import make_week

FACTS = {
    "planned_cost": Fact("planned cost", "from $1.00 to $2.00 (+$1.00)", "planned cost"),
    "spend_S2": Fact("spend with S2", "from $684.28 to $300.00 (-$384.28)", "S2"),
    "units_FOODS_3_406": Fact("units", "from 78 to 9 units (-69)", "FOODS_3_406"),
    "limits_that_matter": Fact("limits", "the S2 cap"),
}
ITEMS = ["FOODS_3_406"]
GOOD = "Planned cost goes {planned_cost}. What holds it back is {limits_that_matter}."


class Writer:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def write(self, system, text):
        self.prompts.append(text)
        return self.texts.pop(0)


@pytest.fixture(scope="module")
def change():
    week = make_week()
    before = solve(week, week.limits)
    cap = round(spend_by_supplier(week, before.orders)["S2"] / 2, 2)
    limits = week.limits.with_cap("S2", cap)
    return week, before, solve(week, limits, before.orders), limits


def test_every_figure_in_the_facts_comes_from_the_plans(change):
    week, before, after, limits = change
    facts = build_facts(week, before, after, week.limits, limits)
    report = change_report(week, before, after, limits, n=5)
    for name in ("planned_cost", "spend_S1", "spend_S2", "spend_S3"):
        for figure in re.findall(r"\d[\d,.]*\d", facts[name].value):
            assert figure in report, name
    totals = f"from {before.orders.sum()} to {after.orders.sum()} units"
    assert facts["total_units"].value.startswith(totals)
    changed = (after.orders != before.orders).sum()
    assert facts["orders_changed"].value == f"{changed} of 30"
    assert facts["new_limit_S2"].value == f"from no limit to ${limits.supplier_caps['S2']:,.2f}"
    assert "the S2 cap" in facts["limits_that_matter"].value
    assert "value_of_S2" in facts
    items = [name.removeprefix("units_") for name in facts if name.startswith("units_")]
    assert len(items) == 5
    for item in items:
        was, now = before.orders[item], after.orders[item]
        assert facts[f"units_{item}"].value.startswith(f"from {was} to {now} units (")


def test_the_change_always_matches_the_figures_shown(change):
    week, before, after, limits = change
    before, after = replace(before, expected_cost=1.004), replace(after, expected_cost=2.006)
    facts = build_facts(week, before, after, week.limits, limits)
    assert facts["planned_cost"].value == "from an estimated $1.00 to $2.01 (+$1.01)"
    assert "from $1.00 to $2.01 (+$1.01)" in change_report(week, before, after, limits)


def test_a_limit_that_does_not_matter_is_not_blamed(change):
    week, before, after, limits = change
    facts = build_facts(week, before, after, week.limits, replace(limits, capacity=10_000))
    assert "capacity" not in facts["limits_that_matter"].value
    assert "value_of_capacity" not in facts


def test_a_good_text_is_filled_in():
    text = GOOD + " S2 goes {spend_S2}, and FOODS_3_406 {units_FOODS_3_406}."
    assert explain(Writer(text), "cap S2", FACTS, ITEMS) == (
        "Planned cost goes from $1.00 to $2.00 (+$1.00). What holds it back is the S2 cap. "
        "S2 goes from $684.28 to $300.00 (-$384.28), and FOODS_3_406 from 78 to 9 units (-69)."
    )


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        ("It costs $300.", '"\\$300." is a number'),
        ("It costs 1.00 more.", "is a number"),  # a real figure, but tied to no fact
        ("That is a 40% rise.", "is a number"),
        ("The cost doubled.", '"doubled" is a number'),
        ("Two suppliers gain.", '"Two" is a number'),
        ("About ½ is left.", "is a number"),
        ("S9 gains.", '"S9" is a number'),
        ("FOODS_3_999 is cut.", "is a number"),
        ("S1 goes {spend_S1}.", "no fact called {spend_S1}"),
        ("S2 goes { spend_S2 }.", "brace"),
        ("S1 goes {spend_S2}.", 'must say "S2"'),
        ("S2 is capped. Spend goes {spend_S2}.", 'must say "S2"'),
    ],
)
def test_figures_that_are_not_facts_are_rejected(extra, problem):
    assert re.search(problem, check(f"{GOOD} {extra}", FACTS, ITEMS))


@pytest.mark.parametrize("text", ["", "All is well.", "Planned cost goes {planned_cost}."])
def test_a_text_without_the_main_facts_is_rejected(text):
    assert "is missing" in check(text, FACTS, ITEMS)


def test_a_rejected_text_gets_one_more_try():
    writer = Writer("Costs rise by $5.", GOOD)
    assert explain(writer, "cap S2", FACTS, ITEMS).startswith("Planned cost goes from $1.00")
    assert "was rejected, because {planned_cost} is missing" in writer.prompts[1]
    with pytest.raises(ValueError, match="is a number"):
        explain(Writer(GOOD + " 5", GOOD + " 6"), "cap S2", FACTS, ITEMS)


def test_the_model_sees_every_fact_and_the_required_names():
    text = prompt("cap S2 at $300", FACTS)
    assert all(f"{{{name}}}" in text and fact.value in text for name, fact in FACTS.items())
    assert "{planned_cost}" in SYSTEM
    assert "{limits_that_matter}" in SYSTEM
