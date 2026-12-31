"""The public demo page, with the model's replies faked as in test_app."""

import re
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from demo import limits, make_data
from src.llm import Reply
from tests.test_agent import FakeLLM, cap
from tests.test_app import click, figures, shown, talk_of

ROOT = Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def fresh_count(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(limits, "EVERYONE", limits.DailyCount())


def open_demo(monkeypatch=None, *replies):
    if replies:
        llm = FakeLLM(*replies)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.setattr(app, "Claude", lambda *args: llm)
    page = AppTest.from_file(str(ROOT / "demo" / "streamlit_app.py"), default_timeout=60).run()
    assert not page.exception
    return page


def send(page, text):
    page.chat_input[0].set_value(text).run()
    assert not page.exception


def test_the_sales_in_git_are_the_made_up_ones(tmp_path):
    """Any other data in demo/data, such as the real M5 sales, fails here."""
    made = make_data.make_clean(tmp_path / "clean.parquet")
    saved = pd.read_parquet(make_data.FOLDER / "clean.parquet")
    pd.testing.assert_frame_equal(
        saved, pd.read_parquet(tmp_path / "clean.parquet"), check_exact=False
    )
    items = set(made["item_id"])
    for name in ("forecasts.parquet", "past_forecasts.parquet"):
        table = pd.read_parquet(make_data.FOLDER / name)
        assert set(table["item_id"]) == items
        sold = made.pivot(index="date", columns="item_id", values="units").rolling(7).sum()
        for row in table.sample(50, random_state=0).itertuples():
            week_end = row.forecast_date + pd.Timedelta(days=7)
            assert row.actual == sold.loc[week_end, row.item_id]


def test_the_demo_works_without_a_key_and_says_the_data_is_made_up():
    page = open_demo()
    assert "made-up data" in shown(page) and figures(page)["Planned cost"]
    assert "chat is off right now" in page.info[0].value
    assert "ANTHROPIC_API_KEY" not in page.info[0].value


def test_the_results_are_the_ones_in_the_readme():
    page, readme = shown(open_demo()), (ROOT / "README.md").read_text()
    for figure in ("6.1%", "1.508", "1.606", "3.6% to 10.6%", "23 of 24"):
        assert figure in page and figure in readme


def test_an_example_is_sent_with_one_click(monkeypatch):
    page = open_demo(monkeypatch, Reply(calls=[cap(300)]))
    click(page, "Cap a supplier")
    assert "Spend with S2: no limit -> \\$300.00" in shown(page)
    assert next(b for b in page.button if b.label == "Cap a supplier").disabled
    click(page, "Solve with this change")
    assert talk_of(page).constraints.supplier_caps == {"S2": 300}
    assert "9 of 10 messages left" in "".join(caption.value for caption in page.caption)


def test_a_visit_has_a_limit_that_another_week_does_not_reset(monkeypatch):
    monkeypatch.setattr(limits, "MAX_PER_VISIT", 1)
    page = open_demo(monkeypatch, Reply(text="First."), Reply(text="Second."))
    send(page, "hello")
    assert "First." in shown(page)
    page.selectbox[0].select_index(1).run()
    send(page, "hello again")
    assert "all messages of this visit" in page.warning[0].value
    assert "Second." not in shown(page)
    send(page, "reset")
    assert not page.warning and "Back to the original limits" in shown(page)


def test_all_visitors_share_a_daily_limit(monkeypatch):
    monkeypatch.setattr(limits, "EVERYONE", limits.DailyCount(limit=1))
    page = open_demo(monkeypatch, Reply(text="First."))
    send(page, "hello")
    assert "First." in shown(page)
    page = open_demo(monkeypatch, Reply(text="Second."))
    send(page, "hello")
    assert "for today" in page.warning[0].value and "Second." not in shown(page)


def test_the_daily_limit_starts_over_the_next_day():
    day = [date(2026, 12, 31)]
    count = limits.DailyCount(limit=2, today=lambda: day[0])
    assert [count.take() for _ in range(3)] == [True, True, False]
    day[0] = date(2027, 1, 1)
    assert count.take()


def test_a_message_has_a_maximum_length(monkeypatch):
    page = open_demo(monkeypatch, Reply(text="First."))
    assert page.chat_input[0].proto.max_chars == limits.MAX_CHARS


def test_the_demo_installs_what_the_app_needs():
    def packages(name):
        lines = (ROOT / name).read_text().splitlines()
        names = [re.match(r"[a-z]+", line) for line in lines]
        return {found[0] for found in names if found}

    assert packages("demo/requirements.txt") == packages("requirements-app.txt")
