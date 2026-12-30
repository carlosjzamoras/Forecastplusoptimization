"""The model's replies are faked here, so no test needs a key or the network."""

import json
from dataclasses import replace

import anthropic
import httpx2
import pytest

from src import agent
from src.agent import SYSTEM, TOOLS, apply_calls, chat, names_left_out
from src.llm import MODEL, Call, Claude, LLMError, Reply, TryLater, Unavailable
from src.optimize import Infeasible
from src.plan import SUPPLIERS, Constraints, fits, solve, spend_by_supplier
from tests.test_plan import make_week


def cap(dollars, supplier="S2"):
    return Call("1", "set_supplier_cap", {"supplier_id": supplier, "max_spend": dollars})


def fill(share):
    return Call("1", "set_min_fill", {"min_fill": share})


def forecast(item, percent):
    return Call("1", "set_forecast_change", {"item_id": item, "percent": percent})


def least(supplier, dollars):
    arguments = {"supplier_id": supplier, "min_spend": dollars}
    return Call("1", "set_supplier_min_spend", arguments)


def show(question, name):
    tool = {"orders": "show_orders", "stockout": "show_stockout_risk"}.get(
        question, "show_substitutes"
    )
    return Call("1", tool, {"about": name})


class FakeLLM:
    """Gives the prepared replies in order, and records what the chat reports back."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.asked, self.answers, self.prompts = [], [], []
        self.text = "{planned_cost}. {limits_that_matter}."

    def ask(self, text):
        self.asked.append(text)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def answer(self, calls, text, is_error=False):
        self.answers.append((text, is_error))

    def write(self, system, text):
        self.prompts.append(text)
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


def talk(week, llm, *typed):
    """Run a chat with these typed lines. Return the limits, the plan and the output."""
    lines, shown = iter(typed), []

    def read(prompt):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    constraints, plan = chat(week, llm, read, shown.append)
    return constraints, plan, "\n".join(shown)


@pytest.fixture
def week():
    return make_week()


def test_a_confirmed_cap_changes_the_orders(week):
    before = solve(week, week.limits)
    dollars = round(spend_by_supplier(week, before.orders)["S2"] / 2, 2)
    llm = FakeLLM(Reply(calls=[cap(dollars)]))
    constraints, plan, shown = talk(week, llm, f"cap S2 at ${dollars}", "y")
    assert constraints == week.limits.with_cap("S2", dollars)
    assert spend_by_supplier(week, plan.orders)["S2"] <= dollars + 1e-6
    assert plan.orders.equals(solve(week, constraints).orders)
    assert f"Spend with S2: no limit -> ${dollars:,.2f}" in shown
    assert f"to ${plan.expected_cost:,.2f}" in shown
    assert llm.answers == [("The user confirmed, and the new limits are in place.", False)]


@pytest.mark.parametrize("typed", ["n", "", "maybe"])
def test_nothing_is_solved_without_a_yes(week, monkeypatch, typed):
    llm = FakeLLM(Reply(calls=[cap(10)]))
    solved = []
    monkeypatch.setattr(agent, "solve", lambda *args: solved.append(args) or solve(*args))
    constraints, _, shown = talk(week, llm, "cap S2 at $10", typed)
    assert constraints == week.limits
    assert len(solved) == 1  # the plan before any change
    assert "Nothing changed." in shown
    assert "declined" in llm.answers[0][0]


def test_a_question_is_shown_and_the_answer_goes_back(week):
    llm = FakeLLM(Reply("What is the most you want to spend with S2?"), Reply(calls=[cap(50)]))
    constraints, _, shown = talk(week, llm, "spend less with S2", "50 dollars", "yes")
    assert "What is the most" in shown
    assert llm.asked == ["spend less with S2", "50 dollars"]
    assert constraints.supplier_caps == {"S2": 50}


def test_an_invalid_value_is_rejected_before_asking(week):
    llm = FakeLLM(Reply(calls=[cap(-5)]), Reply(calls=[cap(5)]))
    constraints, _, shown = talk(week, llm, "cap S2 at -5", "sorry, 5", "y")
    assert "can't be negative, got -5. The plan hasn't changed." in shown
    assert llm.answers[0][1] is True
    assert constraints.supplier_caps == {"S2": 5}


def test_a_failed_request_keeps_the_plan(week):
    llm = FakeLLM(LLMError("rate limit reached"), Reply(calls=[cap(5)]))
    constraints, _, shown = talk(week, llm, "cap S2 at 5", "cap S2 at 5", "y")
    assert "Error: rate limit reached" in shown
    assert constraints.supplier_caps == {"S2": 5}


def test_a_solver_failure_keeps_the_plan(week, monkeypatch):
    before = solve(week, week.limits)

    def fail_on_a_change(week, constraints, current=None):
        if current is not None:
            raise RuntimeError("HiGHS stopped without an optimal order: Time limit reached")
        return before

    monkeypatch.setattr(agent, "solve", fail_on_a_change)
    llm = FakeLLM(Reply(calls=[cap(5)]))
    constraints, plan, shown = talk(week, llm, "cap S2 at 5", "y")
    assert (constraints, plan) == (week.limits, before)
    assert "The solver failed" in shown


def test_a_fill_that_cannot_be_met_keeps_the_plan(week):
    before = solve(week, week.limits)
    llm = FakeLLM(Reply(calls=[fill(1)]))
    constraints, plan, shown = talk(week, llm, "fill all demand", "y")
    assert constraints == week.limits
    assert plan.orders.equals(before.orders)
    assert "Minimum fill, all items together: no limit -> 100%" in shown
    assert "Not possible: these limits can't all be met. At most" in shown
    assert "the minimum is 100%. The plan hasn't changed." in shown
    assert llm.answers[0][1] is True
    assert not llm.prompts
    with pytest.raises(Infeasible):
        solve(week, replace(week.limits, min_fill=1))


def test_a_change_is_explained_with_the_solver_figures(week):
    before = solve(week, week.limits)
    llm = FakeLLM(Reply(calls=[cap(40)]))
    _, plan, shown = talk(week, llm, "cap S2 at $40", "y")
    was, now = f"${before.expected_cost:,.2f}", f"${plan.expected_cost:,.2f}"
    assert f"In short: Planned cost rises from an estimated {was} to {now}. " in shown
    assert "The manager asked: cap S2 at $40" in llm.prompts[0]


@pytest.mark.parametrize(
    ("text", "message"),
    [("It costs $9 more.", "is missing"), (LLMError("rate limit"), "rate limit")],
)
def test_without_an_explanation_the_change_still_counts(week, text, message):
    llm = FakeLLM(Reply(calls=[cap(40)]))
    llm.text = text
    constraints, _, shown = talk(week, llm, "cap S2 at $40", "y")
    assert constraints.supplier_caps == {"S2": 40}
    assert "In short: Planned cost rises from" in shown
    assert "Written without the model this time" in shown
    assert message in shown
    assert "$9 more" not in shown
    assert "Order by supplier" in shown


def test_nothing_is_explained_when_no_order_changes(week):
    llm = FakeLLM(Reply(calls=[cap(200_000)]))
    _, _, shown = talk(week, llm, "cap S2 at $200k", "y")
    assert "No orders change" in shown
    assert not llm.prompts


def test_changes_add_up_until_a_reset(week):
    calls = [cap(40), Call("2", "set_capacity", {"max_units": 60})]
    llm = FakeLLM(Reply(calls=calls[:1]), Reply(calls=calls[1:]))
    constraints, plan, _ = talk(week, llm, "a", "y", "b", "y")
    assert constraints == Constraints(week.limits.budget, 60, {"S2": 40})
    assert fits(week, plan.orders, constraints)
    llm = FakeLLM(Reply(calls=calls[:1]))
    constraints, plan, _ = talk(week, llm, "a", "y", "reset")
    assert constraints == week.limits
    assert plan.orders.equals(solve(week, week.limits).orders)


def test_each_tool_sets_its_own_limit():
    calls = [
        cap(300),
        cap(200, "S1"),
        Call("2", "set_budget", {"max_spend": 1200.5}),
        Call("3", "set_capacity", {"max_units": 900}),
        fill(0.95),
    ]
    assert apply_calls(calls, Constraints()) == Constraints(
        1200.5, 900, {"S1": 200, "S2": 300}, 0.95
    )


@pytest.mark.parametrize(
    ("calls", "message"),
    [
        ([cap("300")], "must be a number"),
        ([cap(True)], "must be a number"),
        ([cap(float("nan"))], "must be a number"),
        ([fill(95)], "from 0 to 1"),
        ([fill(-0.1)], "can't be negative"),
        ([cap(10, "S9")], "Unknown supplier S9"),
        ([cap(10), cap(20)], "set twice"),
        ([least("S1", -1)], "can't be negative"),
        ([forecast("item_1", -101)], "more than 100%"),
        ([forecast("item_1", "10")], "must be a number"),
        ([forecast("B", 10)], 'no item "B"'),
        ([forecast("S1", 10)], 'no item "S1"'),
        ([forecast("item_1", 10), forecast("ITEM_1", 5)], "set twice"),
        ([Call("1", "place_order", {})], "no tool called place_order"),
        ([Call("1", "set_budget", {})], "set_budget needs max_spend"),
        ([Call("1", "set_budget", {"max_spend": 1, "max_units": 2})], "set_budget needs"),
    ],
)
def test_bad_calls_are_an_error(calls, message):
    with pytest.raises(ValueError, match=message):
        apply_calls(calls, Constraints(), ["item_1"])


def test_one_bad_call_rejects_the_whole_request(week):
    llm = FakeLLM(Reply(calls=[cap(50, "S1"), cap(-1)]))
    constraints, _, _ = talk(week, llm, "cap S1 at 50 and S2 at -1")
    assert constraints == week.limits


@pytest.mark.parametrize(
    ("text", "calls", "names"),
    [
        ("cap s2 at $300", [cap(300)], []),
        ("cap S2 at $300 and S9 at $200", [cap(300)], ["S9"]),
        ("S1 needs a 95% fill rate", [fill(0.95)], ["S1"]),
        ("S1 needs a 95% fill rate", [fill(0.95), show("orders", "all")], ["S1"]),
        ("cut FOODS_3_406 by 5%", [forecast("foods_3_406", -5)], []),
        ("cover 90% of foods_3_406", [fill(0.9)], ["FOODS_3_406"]),
        ("fill 95% of demand", [fill(0.95)], []),
    ],
)
def test_a_name_that_no_call_is_about_is_found(text, calls, names):
    assert names_left_out(text, calls) == names


def test_the_user_is_warned_before_confirming(week):
    llm = FakeLLM(Reply(calls=[fill(0.1)]))
    _, _, shown = talk(week, llm, "S1 needs a 10% fill rate", "n")
    assert "Minimum fill, all items together: no limit -> 10%" in shown
    assert "you named S1, but no change here is only for that" in shown
    _, _, shown = talk(week, FakeLLM(Reply(calls=[cap(40)])), "cap S2 at $40", "n")
    assert "Check this first" not in shown


def test_zero_removes_a_minimum_and_a_forecast_change():
    limits = apply_calls([least("S1", 500), forecast("item_1", 10)], Constraints(), ["item_1"])
    assert (limits.min_spend, limits.forecast_changes) == ({"S1": 500}, {"item_1": 10})
    # A second change replaces the first and doesn't add to it.
    again = apply_calls([forecast("item_1", -15)], limits, ["item_1"])
    assert again.forecast_changes == {"item_1": -15}
    none = apply_calls([least("S1", 0), forecast("item_1", 0)], limits, ["item_1"])
    assert none == Constraints()


def test_a_forecast_change_is_solved_with_the_new_demand(week):
    item = solve(week, week.limits).orders.idxmax()
    llm = FakeLLM(Reply(calls=[forecast(f"item {item}", 50)]))
    constraints, plan, shown = talk(week, llm, f"{item} up 50%", "y")
    assert constraints.forecast_changes == {item: 50}
    assert plan.expected_cost == solve(week, constraints).expected_cost
    assert f"Forecast for {item}: the model's -> 50% higher than the model's" in shown
    assert "With the new forecast, the current orders would cost" in shown
    assert f"{{forecast_{item}}}: the forecast for {item} is now 50% higher" in llm.prompts[0]


def test_a_question_is_answered_without_a_confirmation(week):
    llm = FakeLLM(Reply(calls=[show("orders", "all")]))
    constraints, plan, shown = talk(week, llm, "how much from each supplier?")
    assert constraints == week.limits
    assert "What to order from each supplier this week:" in shown
    assert f"{plan.orders.sum()}" in shown
    # The LLM is told that there was an answer, but not what it says.
    assert llm.answers == [("The user has seen the answers. You haven't.", False)]


def test_questions_are_answered_after_the_change(week):
    before = solve(week, week.limits)
    llm = FakeLLM(Reply(calls=[show("orders", "S2"), cap(0)]))
    _, _, shown = talk(week, llm, "drop S2 and show its orders", "y")
    assert spend_by_supplier(week, before.orders)["S2"] > 0
    assert "Nothing is ordered from S2 this week." in shown
    assert "in place. The user has seen the answers" in llm.answers[0][0]


def test_the_cost_of_the_last_change_is_answered(week):
    cost = Reply(calls=[Call("1", "show_cost", {})])
    llm = FakeLLM(cost, Reply(calls=[cap(40)]), cost, Reply(calls=[cap(30)]), cost)
    first = solve(week, week.limits).expected_cost
    second = solve(week, week.limits.with_cap("S2", 40)).expected_cost
    _, plan, shown = talk(week, llm, "cost?", "a", "y", "cost?", "b", "y", "cost?")
    one, two, three = shown.split("(an estimate of what")[1:]
    assert "Nothing has been changed yet" in one
    assert f"Before the last change: planned cost ${first:,.2f} (+$" in two
    assert "With the original limits" not in two
    more = round(plan.expected_cost, 2) - round(second, 2)
    assert f"Before the last change: planned cost ${second:,.2f} (+${more:,.2f} now)" in three
    assert f"With the original limits: planned cost ${first:,.2f}" in three


def test_a_question_about_an_unknown_name_changes_nothing(week):
    llm = FakeLLM(Reply(calls=[cap(40), show("stockout", "item B")]))
    constraints, _, shown = talk(week, llm, "cap S2 at 40, and the risk for item B?")
    assert constraints == week.limits
    assert 'There is no "B" in this plan' in shown
    assert llm.answers[0][1] is True


# A minimum above the whole budget, so that it can't fit.
@pytest.fixture
def too_much(week):
    return round(week.limits.budget + 100, 2)


def test_going_over_the_budget_needs_a_choice_and_is_stated(week, too_much):
    llm = FakeLLM(Reply(calls=[least("S1", too_much)]))
    constraints, plan, shown = talk(week, llm, "S1 minimum", "y", "over")
    spend = spend_by_supplier(week, plan.orders)
    assert spend["S1"] >= too_much
    assert constraints.budget == week.limits.budget
    assert constraints.over["budget"] == pytest.approx(100, abs=2)
    assert f"${constraints.over['budget']:,.2f} over the total budget of" in shown
    assert "That leaves no room for an order from S2 and S3." in shown
    assert "(OVER by $" in shown
    assert "agreed to go over the total budget by" in llm.answers[0][0]
    assert "{over_the_limits}" in llm.prompts[0]


@pytest.mark.parametrize("choice", ["without", "", "yes"])
def test_a_minimum_that_does_not_fit_is_never_forced(week, too_much, choice):
    before = solve(week, week.limits)
    llm = FakeLLM(Reply(calls=[least("S1", too_much)]))
    constraints, plan, _ = talk(week, llm, "S1 minimum", "y", choice)
    assert constraints == week.limits
    assert plan.orders.equals(before.orders)


def test_leaving_the_minimum_out_keeps_the_rest_of_the_request(week, too_much):
    llm = FakeLLM(Reply(calls=[least("S1", 10)]), Reply(calls=[least("S1", too_much), cap(40)]))
    constraints, plan, shown = talk(week, llm, "a", "y", "b", "y", "without")
    assert (constraints.min_spend, constraints.supplier_caps) == ({"S1": 10}, {"S2": 40})
    assert fits(week, plan.orders, constraints)
    assert "was left out" in llm.answers[1][0]


def test_an_agreed_overrun_is_only_asked_about_again_if_it_grows(week, too_much):
    llm = FakeLLM(
        Reply(calls=[least("S1", too_much)]),
        Reply(calls=[cap(5000)]),
        Reply(calls=[least("S1", too_much + 50)]),
        Reply(calls=[Call("1", "set_budget", {"max_spend": 9999})]),
    )
    typed = "a", "y", "over", "b", "y", "c", "y", "", "d", "y"
    constraints, _, shown = talk(week, llm, *typed)
    assert shown.count("fit in the other limits") == 2
    assert constraints.min_spend == {"S1": too_much}
    assert constraints.over == {}  # the new budget is enough
    assert not llm.replies


# From here on, the real Anthropic client runs against a fake API.


def claude(*responses):
    """Return a Claude whose API gives these responses, and the requests it gets."""
    queue, requests = list(responses), []

    def handle(request):
        requests.append(json.loads(request.content))
        status, body = queue.pop(0)
        return httpx2.Response(status, json=body)

    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    return Claude(SYSTEM, TOOLS, client=client), requests


def message(*content, stop_reason="tool_use"):
    return 200, {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": list(content),
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


THINKING = {"type": "thinking", "thinking": "", "signature": "abc"}
TOOL_USE = {
    "type": "tool_use",
    "id": "toolu_1",
    "name": "set_supplier_cap",
    "input": {"supplier_id": "S2", "max_spend": 300},
}
TEXT = {"type": "text", "text": "Which supplier?"}


def test_a_tool_call_is_read_and_its_result_goes_back():
    llm, requests = claude(message(THINKING, TOOL_USE), message(TEXT, stop_reason="end_turn"))
    reply = llm.ask("cap S2 at $300")
    assert reply == Reply(calls=[Call("toolu_1", "set_supplier_cap", TOOL_USE["input"])])
    llm.answer(reply.calls, "The user declined.")
    assert llm.ask("cap the other one").text == "Which supplier?"

    first, second = requests
    assert first["model"] == MODEL
    # Cached, because the instructions and tools are nearly all of the tokens.
    cached = {"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}
    assert first["system"] == [cached]
    assert all(tool["strict"] for tool in first["tools"])
    # The conversation only grows, and the thinking block goes back unchanged.
    user, assistant, follow_up = second["messages"]
    assert [user] == first["messages"]
    assert assistant["content"][0] == THINKING
    result, text = follow_up["content"]
    assert (result["tool_use_id"], result["content"]) == ("toolu_1", "The user declined.")
    assert text["text"] == "cap the other one"


def test_writing_a_text_stays_out_of_the_conversation():
    llm, requests = claude(
        message(THINKING, TEXT, stop_reason="end_turn"),
        message(TEXT, stop_reason="end_turn"),
        message(TEXT, stop_reason="max_tokens"),
    )
    assert llm.write("Explain.", "facts") == "Which supplier?"
    assert requests[0]["system"] == "Explain."
    assert "tools" not in requests[0]
    llm.ask("hello")
    assert len(requests[1]["messages"]) == 1
    with pytest.raises(LLMError, match="max_tokens"):
        llm.write("Explain.", "facts")


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_calls_from_an_unfinished_reply_are_never_used(reason):
    llm, requests = claude(message(TOOL_USE, stop_reason=reason), message(TOOL_USE))
    with pytest.raises(LLMError, match=reason):
        llm.ask("cap S2 at $300")
    llm.ask("cap S2 at $300")
    assert requests[0]["messages"] == requests[1]["messages"]


@pytest.mark.parametrize(
    ("status", "text"), [(401, "ANTHROPIC_API_KEY"), (429, "rate limit"), (500, "an error")]
)
def test_api_errors_are_explained(status, text):
    error = {"type": "error", "error": {"type": "api_error", "message": "no"}}
    llm, _ = claude((status, error))
    with pytest.raises(LLMError, match=text):
        llm.ask("cap S2 at $300")


def test_a_spend_limit_is_not_something_to_wait_for():
    error = {"type": "rate_limit_error", "message": "no"}
    llm, _ = claude((429, {"type": "error", "error": error}))
    with pytest.raises(TryLater):
        llm.ask("cap S2 at $300")
    error["details"] = {"error_code": "enforced_spend_limit_reached"}
    llm, _ = claude((429, {"type": "error", "error": error}))
    with pytest.raises(Unavailable, match="monthly spend limit") as caught:
        llm.ask("cap S2 at $300")
    assert not isinstance(caught.value, TryLater)


def test_a_missing_key_is_explained(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["agent"])
    with pytest.raises(SystemExit):
        agent.main()
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_a_command_saved_as_the_key_is_caught(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "python -m src.agent")
    monkeypatch.setattr("sys.argv", ["agent"])
    with pytest.raises(SystemExit):
        agent.main()
    error = capsys.readouterr().err
    assert "starts with sk-ant-" in error
    assert "src.agent" not in error  # what was saved could be a secret


def test_the_model_is_told_every_supplier():
    enum = TOOLS[0]["input_schema"]["properties"]["supplier_id"]["enum"]
    assert enum == list(SUPPLIERS)
    assert all(name in SYSTEM for name in SUPPLIERS)
