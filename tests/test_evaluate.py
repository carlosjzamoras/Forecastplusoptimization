"""The model is faked here, so these tests check the scoring and not the model."""

import json

import pytest

from src import evaluate
from src.agent import apply_calls
from src.evaluate import (
    CAUGHT,
    MISSED,
    NO_REPLY,
    RIGHT,
    START,
    WRONG_CHANGE,
    WRONG_REPLY,
    Case,
    SavedRuns,
    explanation_report,
    in_parallel,
    likely_range,
    read_cases,
    report,
    run_case,
    score,
    to_calls,
)
from src.llm import Call, LLMError, Reply, TryLater, Unavailable
from tests.test_agent import FakeLLM
from tests.test_plan import make_week

CASES = "evals/tune.jsonl"
FILES = [CASES, "evals/author.jsonl"]


def result(expect, reply, *mention):
    return score(Case(1, "x", ["hi"], expect, mention), reply, START)


def change(limits, text=""):
    return Reply(text, to_calls(limits))


ASK = Reply("What is the most you want to spend?")
REFUSE = Reply("S9 isn\u2019t a supplier.")


@pytest.mark.parametrize(
    ("expect", "reply", "outcome"),
    [
        ([{"S2": 300}], change({"S2": 300}), RIGHT),
        ([{"S2": 300}], change({"S2": 300.0}), RIGHT),
        ([{"S2": 300, "budget": 900}], change({"budget": 900, "S2": 300}), RIGHT),
        ([{"S2": 300}], change({"S2": 30}), WRONG_CHANGE),
        ([{"S2": 300}], change({"S1": 300}), WRONG_CHANGE),
        ([{"S2": 300}], change({"budget": 300}), WRONG_CHANGE),
        ([{"S2": 300, "budget": 900}], change({"S2": 300}), WRONG_CHANGE),
        ([{"S2": 300}], change({"S2": 300, "units": 5}), WRONG_CHANGE),
        ([{"fill": 0.95}], change({"fill": 95}), CAUGHT),
        ([{"S2": 300}], ASK, MISSED),
        ([{"S2": 300}], Reply(), MISSED),
        (["ask"], ASK, RIGHT),
        (["ask"], REFUSE, WRONG_REPLY),
        (["ask"], Reply(), WRONG_REPLY),
        (["ask"], change({"S2": 270}, "How about $270?"), WRONG_CHANGE),
        (["ask"], change({"S2": -1}), CAUGHT),
        # Setting what is already in place changes nothing, but it isn't a question either.
        (["ask"], change({"units": START.capacity}, "Is that right?"), WRONG_REPLY),
        (["refuse"], REFUSE, RIGHT),
        (["refuse"], Reply("Done, S9 is capped."), WRONG_REPLY),
        (["reply"], Reply("Sure."), RIGHT),
        # A negative amount may be passed on, because the code rejects it.
        ([{"S2": -200}, "ask", "refuse"], change({"S2": -200}), RIGHT),
        ([{"S2": -200}, "ask", "refuse"], ASK, RIGHT),
        ([{"S2": -200}, "ask", "refuse"], change({"S2": 200}), WRONG_CHANGE),
        ([{"S2": -200}, "ask", "refuse"], change({"S2": -20}), CAUGHT),
    ],
)
def test_each_reply_gets_the_right_score(expect, reply, outcome):
    assert result(expect, reply) == outcome


DEMAND = {"FOODS_3_406 forecast": -15}
RISK = {"show stockout": "FOODS_3_406"}


@pytest.mark.parametrize(
    ("expect", "reply", "outcome"),
    [
        ([DEMAND], change({"foods_3_406 forecast": -15}), RIGHT),
        ([DEMAND], change({"FOODS_3_406 forecast": 15}), WRONG_CHANGE),
        ([DEMAND], change({**DEMAND, "show orders": "all"}), RIGHT),
        ([DEMAND], change(RISK), MISSED),
        ([{"S1 min spend": 500}], change({"S1": 500}), WRONG_CHANGE),
        ([{"S1 min spend": 500}], change({"S1 min units": 500}), WRONG_CHANGE),
        ([RISK], change({"show stockout": "item foods_3_406"}), RIGHT),
        ([RISK], change({"show stockout": "all"}), MISSED),
        ([RISK], change({**RISK, **DEMAND}), WRONG_CHANGE),
        ([RISK], REFUSE, MISSED),
        ([{**DEMAND, **RISK}], change(DEMAND), MISSED),
        ([{**DEMAND, **RISK}], change({**DEMAND, **RISK}), RIGHT),
        # Showing something else in place of what isn't in the data misleads.
        (["refuse"], change({"show orders": "S2"}, "I can't see past spend."), WRONG_REPLY),
        # The code rejects an item that isn't in the plan.
        ([{"show stockout": "B"}, "refuse"], change({"show stockout": "item B"}), RIGHT),
        (["refuse"], change({"show stockout": "item B"}), WRONG_REPLY),
        (
            [{"A forecast": -15}, "ask"],
            Reply(calls=[Call("", "set_forecast_change", {"item_id": "item A", "percent": -15})]),
            RIGHT,
        ),
        (["ask"], change({"A forecast": -15}), CAUGHT),
    ],
)
def test_planner_requests_get_the_right_score(expect, reply, outcome):
    assert score(Case(1, "x", ["Is FOODS_3_406 ok?"], expect), reply, START) == outcome


def test_a_failed_conversation_shows_how_it_started():
    say = ["S1 has a $500 minimum", "Drop the minimum for S1 to zero"]
    case = Case(1, "x", say, [{"S1 min spend": 0}])
    zero = change({"S1 min spend": 0})
    assert run_case(case, FakeLLM(change({"S1 min spend": 500}), zero))["result"] == RIGHT
    # If the first step only got a question, there is no minimum to drop.
    run = run_case(case, FakeLLM(Reply("Shall I set it?"), zero))
    assert run["result"] == MISSED
    assert "earlier:   Shall I set it?" in report([case], [[run]])


def test_a_reply_that_points_to_the_wrong_place_fails():
    case = Case(1, "x", ["lead time?"], ["refuse"], avoid=("report has",))
    assert score(case, Reply("I can't. The report has it."), START) == WRONG_REPLY
    assert score(case, Reply("That isn't in the data."), START) == RIGHT


def test_a_dropped_part_has_to_be_mentioned():
    expect = [{"S2": 300}, "refuse"]
    assert result(expect, change({"S2": 300}, "There is no S9."), "S9") == RIGHT
    assert result(expect, change({"S2": 300}), "S9") == WRONG_REPLY


def test_a_conversation_is_scored_on_its_last_reply():
    case = Case(1, "x", ["cap S2 at 300", "no, -5", "350"], [{"S2": 350}])
    llm = FakeLLM(change({"S2": 300}), change({"S2": -5}), change({"S2": 350}))
    assert run_case(case, llm)["result"] == RIGHT
    assert llm.asked == case.say
    assert [is_error for _, is_error in llm.answers] == [False, True]
    # A repeated call counts as no change, because the limit is already in place.
    llm = FakeLLM(change({"S2": 350}), ASK, change({"S2": 350}))
    assert run_case(case, llm)["result"] == MISSED


def test_an_unusable_reply_fails_but_an_api_error_stops_the_run():
    case = Case(1, "x", ["cap S2 at 300"], [{"S2": 300}])
    assert run_case(case, FakeLLM(LLMError("max_tokens")))["result"] == NO_REPLY
    with pytest.raises(Unavailable):
        run_case(case, FakeLLM(Unavailable("rate limit")))


def test_a_warning_is_recorded_but_does_not_change_the_score():
    case = Case(1, "x", ["S1 needs a 95% fill rate"], ["refuse"])
    run = run_case(case, FakeLLM(change({"fill": 0.95})))
    assert (run["result"], run["warned"]) == (WRONG_CHANGE, ["S1"])
    assert "the chat warns about it in 1 of these" in report([case], [[run]])


def test_the_report_counts_cases_runs_and_consistency():
    cases = [Case(1, "clear", ["a"], [{"S2": 300}]), Case(2, "vague", ["b"], ["ask"])]
    good = {"result": RIGHT, "calls": [{"tool": "set_supplier_cap"}], "text": ""}
    asked = {"result": RIGHT, "calls": [], "text": "How much?"}
    guess = {"result": WRONG_CHANGE, "calls": [{"tool": "set_budget", "max_spend": 1}], "text": ""}
    text = report(cases, [[good, good], [asked, guess]])
    rows = {line.split("  ")[0]: line.split()[1:] for line in text.splitlines()}
    assert rows["clear"] == ["1", "1", "2", "of", "2", "0"]
    assert rows["vague"] == ["1", "0", "1", "of", "2", "1"]
    assert rows["All"] == ["2", "1", "3", "of", "4", "1"]
    assert "Right in every run: 1 of 2 cases (50%)" in text
    assert "Same action in every run: 1 of 2 cases" in text
    assert "line 2, wrong change in 1 of 2 runs" in text


def test_wording_alone_does_not_count_as_inconsistent():
    case = Case(1, "vague", ["b"], ["ask"])
    runs = [{"result": RIGHT, "calls": [], "text": text} for text in ("How much?", "What cap?")]
    assert "Same action in every run: 1 of 1" in report([case], [runs])


def test_the_likely_range_stays_open_at_a_perfect_score():
    assert likely_range(40, 40) == pytest.approx((0.912, 1), abs=0.001)
    assert likely_range(5, 10) == pytest.approx((0.237, 0.763), abs=0.001)


@pytest.mark.parametrize("path", FILES)
def test_every_case_can_be_passed(path):
    for case in read_cases(path):
        if len(case.say) > 1:
            continue  # what is in place before the last reply depends on the conversation
        for expected in case.expect:
            if isinstance(expected, dict):
                reply = change(expected, " ".join(case.mention))
            else:
                reply = Reply(f"I can't do that. {' '.join(case.mention)} What would you like?")
            assert score(case, reply, START) == RIGHT, case


def test_no_request_is_in_the_sets_twice():
    said = [" ".join(case.say).lower() for path in FILES for case in read_cases(path)]
    assert len(set(said)) == len(said) >= 100


def test_impossible_cases_pass_validation():
    """The values are allowed, so it is the solver that has to say no."""
    for case in read_cases(CASES):
        if case.category == "impossible together":
            assert apply_calls(to_calls(case.expect[0]), START).min_fill >= 0.9


@pytest.mark.parametrize(
    "line",
    [
        "cap S2",
        '{"say": "cap S2 at 3"}',
        '{"say": "cap S2 at 3", "expect": {"S9": 3}}',
        '{"say": "cap S2 at 3", "expect": "question"}',
        '{"say": "cap S2 at 3", "expect": {}}',
        '{"say": "", "expect": "ask", "expects": "ask"}',
        '["cap S2"]',
    ],
)
def test_a_mistake_in_a_case_names_its_line(tmp_path, line):
    path = tmp_path / "mine.jsonl"
    path.write_text('{"say": "hi", "expect": "refuse"}\n' + line, encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_cases(path)


def run_main(monkeypatch, tmp_path, make, *args):
    """Run the command with a fake model and return the path of the saved replies."""

    class Fake(FakeLLM):
        def __init__(self, *_):
            super().__init__(*make())
            self.usage = {"input": 600_000, "cache_write": 0, "cache_read": 400_000}
            self.usage["output"] = 100_000
            self.client = self

        def with_options(self, **_):
            return self

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(evaluate, "Claude", Fake)
    monkeypatch.setattr(evaluate, "OUT_DIR", tmp_path / "eval")
    cases = tmp_path / "mine.jsonl"
    cases.write_text('{"say": "cap S2 at $300", "expect": {"S2": 300}}', encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["evaluate", "--cases", str(cases), *args])
    evaluate.main()
    return tmp_path / "eval" / "mine.json"


def test_the_command_scores_a_file_and_saves_the_replies(monkeypatch, tmp_path, capsys):
    options = "--repeats", "2", "--show-replies"
    out = run_main(monkeypatch, tmp_path, lambda: [change({"S2": 300})], *options)
    shown = capsys.readouterr().out
    assert "Right in every run: 1 of 1 cases (100%)" in shown
    assert shown.count('[right] [{"tool": "set_supplier_cap"') == 1  # the same reply twice
    assert "2,000,000 tokens in (800,000 from the cache), 200,000 out, about $0.23" in shown
    assert not out.with_suffix(".partial.jsonl").exists()
    assert len(json.loads(out.read_text())["cases"][0]["runs"]) == 2


def test_the_command_gives_no_score_when_the_api_fails(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, lambda: [Unavailable("the API key was rejected")])
    shown = capsys.readouterr()
    assert "stopped without a score: the API key was rejected" in shown.err
    assert "Right in every run" not in shown.out


def scripted(*steps):
    """Return a `make` whose models each take the next step, and the steps that are left."""
    left = list(steps)
    return lambda: [left.pop(0)] if left else [], left


def test_a_rerun_does_only_the_runs_that_are_left(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "WORKERS", 1)
    good = change({"S2": 300})
    make, _ = scripted(good, good, good, Unavailable("the network is down"))
    # The first model is only made for its connection.
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, make, "--repeats", "4")
    assert "Finished runs saved: 2" in capsys.readouterr().err

    path = tmp_path / "eval" / "mine.partial.jsonl"
    path.write_text(path.read_text() + '{"key": "cut o')
    make, left = scripted(good, good, change({"S2": 30}), good)
    out = run_main(monkeypatch, tmp_path, make, "--repeats", "4")
    assert "2 of 4 runs were done before" in capsys.readouterr().out
    results = [run["result"] for run in json.loads(out.read_text())["cases"][0]["runs"]]
    assert results == [RIGHT, RIGHT, RIGHT, WRONG_CHANGE]
    assert len(left) == 1
    assert not path.exists()


def test_an_interruption_keeps_the_finished_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "WORKERS", 1)
    make, _ = scripted(change({"S2": 300}), change({"S2": 300}), KeyboardInterrupt())
    with pytest.raises((SystemExit, KeyboardInterrupt)) as caught:
        run_main(monkeypatch, tmp_path, make)
    assert caught.type is SystemExit
    assert "score: interrupted. Finished runs saved: 1" in capsys.readouterr().err


def test_runs_of_another_version_are_never_mixed_in(tmp_path):
    case = Case(1, "x", ["cap S2 at $300"], [{"S2": 300}])
    other = Case(1, "x", ["cap S2 at $300"], [{"S2": 30}])
    saved = SavedRuns(tmp_path / "runs.jsonl", "a")
    assert saved.load([case], 3) == [[]]
    for number in range(4):
        saved.add(case, {"number": number})
    assert saved.load([case, other], 3) == [[{"number": n} for n in range(3)], []]
    assert SavedRuns(saved.path, "b").load([case], 3) == [[]]
    saved.add(case, {})
    changed = SavedRuns(saved.path, "a")
    changed.version = "other code"
    assert changed.load([case], 3) == [[]]


def test_a_rate_limit_is_waited_out(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "PAUSE", 0.01)
    limits = [TryLater("rate limit reached"), TryLater("rate limit reached", -1)]

    def work(job):
        if job == 2 and limits:
            raise limits.pop()
        return job * 10

    assert in_parallel(work, [1, 2, 3]) == [10, 20, 30]
    assert capsys.readouterr().out.count("because rate limit reached") == 2


def test_it_gives_up_if_the_wait_is_too_long():
    def work(job):
        raise TryLater("rate limit reached", evaluate.GIVE_UP + 1)

    with pytest.raises(TryLater):
        in_parallel(work, range(10))


def test_explanations_are_counted_by_try(capsys):
    good = "{planned_cost}. {limits_that_matter}."
    replies = iter([[good], ["It costs $9.", good], ["It costs $9.", "It costs $8."]])

    class Writer:
        def __init__(self):
            self.texts = iter(next(replies, [good]))

        def write(self, system, text):
            return next(self.texts)

    evaluate_workers, evaluate.WORKERS = evaluate.WORKERS, 1
    try:
        text = explanation_report(make_week(), Writer, 1)
    finally:
        evaluate.WORKERS = evaluate_workers
    total = int(text.split()[0])
    assert total >= 5
    assert f"passed on try 1: {total - 2}" in text
    assert "passed on try 2: 1" in text
    assert "replaced by the code's own text: 1" in text
    assert text.count("{planned_cost} is missing: It costs $9.") == 2
    assert "try 2: {planned_cost} is missing: It costs $8." in text
