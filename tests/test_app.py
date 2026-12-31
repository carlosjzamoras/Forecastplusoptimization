"""Runs the page without a browser. The model's replies are faked, as in test_agent."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.llm
from src import answers, baseline
from src.agent import Conversation
from src.backtest import daily_units, score
from src.llm import Call, Reply
from src.plan import load_week, solve, spend_by_supplier
from src.tracking import BASELINE, MODEL, error_by_week, item_history
from tests.test_agent import FakeLLM, cap, forecast, least
from tests.test_simulate import clean, forecasts  # noqa: F401, fixtures

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def options(clean, forecasts, tmp_path, monkeypatch):  # noqa: F811
    """Write the files and point the page at them. The key is not set."""
    clean.to_parquet(tmp_path / "clean.parquet")
    forecasts.to_parquet(tmp_path / "forecasts.parquet")
    argv = ["app.py", "--data", str(tmp_path / "clean.parquet")]
    argv += ["--forecasts", str(tmp_path / "forecasts.parquet")]
    argv += ["--past-forecasts", str(tmp_path / "none.parquet")]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return argv


def open_page():
    page = AppTest.from_file(APP, default_timeout=60).run()
    assert not page.exception
    return page


def open_chat(monkeypatch, *replies):
    llm = FakeLLM(*replies)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(src.llm, "Claude", lambda *args: llm)
    return open_page(), llm


def click(page, label):
    next(button for button in page.button if button.label == label).click()
    page.run()
    assert not page.exception


def figures(page):
    return {metric.label.split(" (")[0]: metric.value for metric in page.metric}


def shown(page):
    return "\n".join(part.value for part in [*page.markdown, *page.code])


def talk_of(page):
    return page.session_state["panel"].talk


def test_the_plan_is_shown_without_a_key(options, clean, forecasts):  # noqa: F811
    page = open_page()
    week = load_week(clean, forecasts)
    plan = solve(week, week.limits)
    assert figures(page)["Planned cost"] == f"${plan.expected_cost:,.2f}"
    assert figures(page)["Units"] == f"{plan.orders.sum():,.0f}"
    table = page.dataframe[1].value.set_index("Item")
    assert table["Order"].to_dict() == plan.orders.to_dict()
    assert table["Spend"].sum() == pytest.approx(spend_by_supplier(week, plan.orders).sum())
    assert "ANTHROPIC_API_KEY is not set" in page.info[0].value
    assert not page.chat_input


def test_a_change_waits_for_the_button(options, monkeypatch):
    page, llm = open_chat(monkeypatch, Reply(calls=[cap(1)]))
    before = figures(page)
    page.chat_input[0].set_value("cap S2 at $1").run()
    assert "Spend with S2: no limit -> \\$1.00" in shown(page)
    assert page.chat_input[0].disabled
    assert figures(page) == before and not llm.answers
    click(page, "Solve with this change")
    talk = talk_of(page)
    assert talk.constraints.supplier_caps == {"S2": 1}
    assert spend_by_supplier(talk.week, talk.plan.orders)["S2"] <= 1
    assert figures(page)["Planned cost"] == f"${talk.plan.expected_cost:,.2f}"
    assert "The S2 cap is \\$1.00" in shown(page)
    assert "Full report" in [box.label for box in page.expander]
    assert not page.chat_input[0].disabled
    assert llm.answers == [("The user confirmed, and the new limits are in place.", False)]


def test_a_declined_change_leaves_the_page_as_it_was(options, monkeypatch):
    page, llm = open_chat(monkeypatch, Reply(calls=[cap(1)]))
    before = figures(page)
    page.chat_input[0].set_value("cap S2 at $1").run()
    click(page, "Keep the current plan")
    assert figures(page) == before
    assert talk_of(page).constraints == talk_of(page).week.limits
    assert "declined" in llm.answers[0][0]


@pytest.mark.parametrize("choice", ["Go over as shown", "Keep the current plan"])
def test_the_page_asks_before_it_goes_over_a_limit(options, monkeypatch, choice):
    page, _ = open_chat(monkeypatch, Reply(calls=[least("S1", 5000)]))
    page.chat_input[0].set_value("S1 has a $5000 minimum").run()
    click(page, "Solve with this change")
    talk = talk_of(page)
    assert talk.constraints == talk.week.limits
    assert "over the total budget" in shown(page)
    click(page, choice)
    if choice == "Go over as shown":
        assert spend_by_supplier(talk.week, talk.plan.orders)["S1"] >= 5000
        assert "You agreed to go over the total budget" in shown(page)
    else:
        assert talk.constraints == talk.week.limits


def test_reset_brings_the_original_order_back(options, monkeypatch):
    page, _ = open_chat(monkeypatch, Reply(calls=[forecast("item_3", 50)]))
    before = figures(page)
    page.chat_input[0].set_value("50% more demand for item_3").run()
    click(page, "Solve with this change")
    assert "The forecast for item_3 is 50% higher" in shown(page)
    page.chat_input[0].set_value("reset").run()
    assert figures(page) == before


def test_missing_files_and_unknown_dates_say_what_to_do(options, monkeypatch):
    monkeypatch.setattr(sys, "argv", [*options, "--date", "1999-01-01"])
    assert "No forecasts for 1999-01-01" in open_page().error[0].value
    monkeypatch.setattr(sys, "argv", ["app.py", "--data", "none.parquet"])
    assert "run python -m src.data first" in open_page().error[0].value


def test_an_unfinished_request_still_gets_a_result(clean, forecasts):  # noqa: F811
    # The API rejects every later message if a tool call has none.
    llm = FakeLLM(Reply(calls=[cap(1)]))
    talk = Conversation(load_week(clean, forecasts), llm, lambda text: None)
    steps = talk.respond("cap S2 at $1")
    next(steps)
    steps.close()
    assert llm.answers == [("Stopped before it was finished.", True)]
    assert talk.constraints == talk.week.limits


def test_a_file_from_the_chat_can_be_downloaded(options, tmp_path, monkeypatch):
    monkeypatch.setattr(answers, "EXPORTS", tmp_path / "exports")
    secret = tmp_path / "secret.csv"
    secret.write_text("not for the chat")
    calls = [Call("1", "export_orders", {"names": ["S2"]})]
    page, _ = open_chat(monkeypatch, Reply(calls=calls), Reply(f"Wrote {secret}: 1 item"))
    page.chat_input[0].set_value("send me a CSV for S2").run()
    assert not page.exception
    (path,) = (tmp_path / "exports").iterdir()
    assert f"Download {path.name}" in [b.label for b in page.get("download_button")]
    # The model can write any sentence, but not offer a file from another folder.
    page.chat_input[0].set_value("and the other one").run()
    assert not page.exception
    assert "secret.csv" in shown(page)
    assert "Download secret.csv" not in [b.label for b in page.get("download_button")]


def test_error_is_only_shown_for_weeks_that_had_ended(clean, forecasts):  # noqa: F811
    units = daily_units(clean)
    dates = sorted(forecasts["forecast_date"].unique())
    scores = error_by_week(units, forecasts, dates[-1])
    assert list(scores["forecast_date"].unique()) == dates[:-1]
    assert set(scores["model"]) == {MODEL, BASELINE}
    assert list(item_history(forecasts, "item_2", dates[-1])["forecast_date"]) == dates[:-1]
    # Later sales must not move an earlier score.
    later = units.copy()
    later.loc[later.index > dates[-1]] = 999
    assert error_by_week(later, forecasts, dates[-1]).equals(scores)


def test_the_baseline_error_matches_the_backtest(clean, forecasts):  # noqa: F811
    end = clean["date"].max()
    ours = error_by_week(daily_units(clean), forecasts, end)
    ours = ours[ours["model"] == BASELINE].set_index("forecast_date")["loss_mean"]
    table = baseline.run(clean.assign(dept_id="one"))
    theirs = score(table[table["model"] == baseline.WITH_ERRORS], ["forecast_date"])["loss_mean"]
    assert ours.to_dict() == pytest.approx(theirs.to_dict())
