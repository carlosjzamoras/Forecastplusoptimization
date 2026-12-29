"""The model's text is faked here. What is tested is what the code lets through."""

import re
from dataclasses import replace

import pytest

from src.explain import SYSTEM, build_facts, check, explain, plain_text, prompt
from src.plan import change_report, solve, spend_by_supplier
from tests.test_plan import make_week

FACTS = {
    "planned_cost": "planned cost rises from an estimated $362.61 to $506.58",
    "shortage_cost": "the cost of running short rises from an estimated $314.82 to $419.51",
    "demand_filled": "the share of demand covered falls from an estimated 75.4% to 66.8%",
    "spend_S1": "spend with S1 rises from $447.10 to $650.76",
    "spend_S2": "spend with S2 falls from $684.28 to $300.00",
    "total_units": "total units stay at 962",
    "units_FOODS_3_406": "the S2 order for FOODS_3_406 falls from 78 to 9 units",
    "limits_that_matter": "the total budget and the S2 cap hold the plan back",
}
ITEMS = ["FOODS_3_406"]
GOOD = "{planned_cost}. {limits_that_matter}."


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
    report = change_report(week, before, after, limits)
    for name in ("planned_cost", "spend_S1", "spend_S2", "spend_S3"):
        for figure in re.findall(r"\d[\d,.]*\d", facts[name]):
            assert figure in report, name
    was, now = before.orders.sum(), after.orders.sum()
    assert was > now
    assert facts["total_units"] == f"total units fall from {was} to {now}"
    changed = (after.orders != before.orders).sum()
    assert facts["orders_changed"] == f"{changed} of 30 item orders change"
    assert facts["new_limit_S2"] == f"the S2 cap is now ${limits.supplier_caps['S2']:,.2f}"
    assert "the S2 cap" in facts["limits_that_matter"]
    assert facts["value_of_S2"].startswith("an extra dollar for S2 would lower planned cost")
    items = [name.removeprefix("units_") for name in facts if name.startswith("units_")]
    assert len(items) == 3
    for item in items:
        was, now = before.orders[item], after.orders[item]
        verb = "rises" if now > was else "falls"
        assert facts[f"units_{item}"].endswith(f" {verb} from {was} to {now} units")


def test_the_verb_follows_the_figures_shown(change):
    week, before, after, limits = change

    def planned(was, now):
        plans = replace(before, expected_cost=was), replace(after, expected_cost=now)
        return build_facts(week, *plans, week.limits, limits)["planned_cost"]

    assert planned(1, 2.006) == "planned cost rises from an estimated $1.00 to $2.01"
    assert planned(2, 1) == "planned cost falls from an estimated $2.00 to $1.00"
    assert planned(1.001, 1.002) == "planned cost stays at an estimated $1.00"


def test_the_report_change_matches_its_figures(change):
    week, before, after, limits = change
    before, after = replace(before, expected_cost=1.004), replace(after, expected_cost=2.006)
    assert "from $1.00 to $2.01 (+$1.01)" in change_report(week, before, after, limits)


def test_a_limit_that_does_not_matter_is_not_blamed(change):
    week, before, after, limits = change
    facts = build_facts(week, before, after, week.limits, replace(limits, capacity=10_000))
    assert "unit limit" not in facts["limits_that_matter"]
    assert "value_of_capacity" not in facts


def test_a_changed_limit_shows_its_old_value(change):
    week, before, after, limits = change
    facts = build_facts(week, before, after, week.limits.with_cap("S2", 500), limits)
    assert facts["new_limit_S2"].startswith("the S2 cap goes from $500.00 to $")


def test_the_filled_in_text_reads_well():
    text = (
        "With S2 capped, {planned_cost} because {shortage_cost}. {spend_S2}, while {spend_S1}, "
        "and {units_FOODS_3_406}. For now, {limits_that_matter}."
    )
    assert explain(Writer(text), "cap S2", FACTS, ITEMS) == (
        "With S2 capped, planned cost rises from an estimated $362.61 to $506.58 because the "
        "cost of running short rises from an estimated $314.82 to $419.51. Spend with S2 falls "
        "from $684.28 to $300.00, while spend with S1 rises from $447.10 to $650.76, and the "
        "S2 order for FOODS_3_406 falls from 78 to 9 units. For now, the total budget and "
        "the S2 cap hold the plan back."
    )


# The first five are how Haiku worded its first live explanation.
@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        ("Capping S2 raises shortage to {shortage_cost}.", "words before {shortage_cost}"),
        ("S2 spend drops to {spend_S2}.", "words before {spend_S2}"),
        ("The orders move to S1 at {spend_S1}.", "words before {spend_S1}"),
        ("Total units stay at {total_units}.", "words before {total_units}"),
        ("{units_FOODS_3_406} units.", "words after {units_FOODS_3_406}"),
        ("Demand covered {demand_filled}.", "words before {demand_filled}"),
        ("{spend_S2} from before.", "words after {spend_S2}"),
        ("{spend_S2}{spend_S1}.", "words after {spend_S2}"),
        ("It costs $300.", '"$300." is a number'),
        ("It costs 506.58 now.", "is a number"),  # a real figure, but tied to no fact
        ("That is a 40% rise.", "is a number"),
        ("The cost doubled.", '"doubled" is a number'),
        ("Two suppliers gain.", '"Two" is a number'),
        ("About ½ is left.", "is a number"),
        ("S9 gains.", '"S9" is a number'),
        ("FOODS_3_999 is cut.", "is a number"),
        ("{spend_S9}.", "no fact called {spend_S9}"),
        ("{ spend_S2 }.", "brace"),
        ("{planned_cost}.", "{planned_cost} is used more than once"),
        ("{spend_S1}, {spend_S2}, {total_units}, {shortage_cost}, {demand_filled}.", "7 facts"),
    ],
)
def test_text_that_cannot_be_trusted_or_read_is_rejected(extra, problem):
    assert problem in check(f"{GOOD} {extra}", FACTS, ITEMS)


@pytest.mark.parametrize("text", ["", "All is well.", "{planned_cost}."])
def test_a_text_without_the_main_facts_is_rejected(text):
    assert "is missing" in check(text, FACTS, ITEMS)


def test_a_rejected_text_gets_one_more_try():
    writer = Writer("Costs rise by $5.", GOOD)
    assert explain(writer, "cap S2", FACTS, ITEMS).startswith("Planned cost rises from an")
    assert "was rejected, because {planned_cost} is missing" in writer.prompts[1]
    with pytest.raises(ValueError, match="is a number"):
        explain(Writer(GOOD + " 5", GOOD + " 6"), "cap S2", FACTS, ITEMS)


def test_there_is_a_text_for_when_the_model_fails():
    assert plain_text(FACTS) == (
        "Planned cost rises from an estimated $362.61 to $506.58, and the share of demand "
        "covered falls from an estimated 75.4% to 66.8%. The total budget and the S2 cap hold "
        "the plan back."
    )


def test_the_model_sees_every_fact_and_the_required_names():
    text = prompt("cap S2 at $300", FACTS)
    assert all(f"{{{name}}}: {clause}" in text for name, clause in FACTS.items())
    assert "{planned_cost}" in SYSTEM
    assert "{limits_that_matter}" in SYSTEM
    # The example in the instructions has to pass the check it describes.
    example = {"planned_cost": "x", "limits_that_matter": "y"}
    assert check("{planned_cost} because {limits_that_matter}.", example, []) is None
