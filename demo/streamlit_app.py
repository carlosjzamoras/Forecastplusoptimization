"""The public demo: the same page as app.py, on made-up data and with limits on the chat.

    streamlit run demo/streamlit_app.py

It has its own data in demo/data and never reads data/, so the M5 data can't be shown here.
"""

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # Streamlit only adds this script's folder
    sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from demo import limits  # noqa: E402

DATA = ROOT / "demo" / "data"
OPTIONS = ["--data", str(DATA / "clean.parquet")]
OPTIONS += ["--forecasts", str(DATA / "forecasts.parquet")]
OPTIONS += ["--past-forecasts", str(DATA / "past_forecasts.parquet")]
KEY = "ANTHROPIC_API_KEY"
SENT = "messages_sent"  # in the session, and not in the panel, which another week replaces

INTRO = """
#### Weekly order planner: forecast, optimize, and change it in plain English

This is a live demo of a portfolio project. It forecasts a week of demand for 100 store items and
solves for the cheapest order within a budget. You can then change that order in plain English.
The language model only translates your request. A solver chooses the order, and code writes every
figure.
"""
RESULTS = """
**Everything below this box is made-up data**, because the real data can't be republished. On the
real data, M5 sales of 100 items in one Walmart store, the project got:

- **Forecast:** 6.1% less error than the baseline over 8 test weeks (mean pinball loss of 1.508
  against 1.606 units).
- **Orders:** 3.6% to 10.6% lower cost than a standard reorder rule over the same weeks. Costs,
  stock and suppliers are assumed, because M5 has none.
- **Chat:** 23 of 24 test requests read correctly in all three tries, and no wrong changes. The
  prompt's author also wrote those requests, and the prompt has grown a little since, so expect it
  to do somewhat worse on yours.

Built with LightGBM, HiGHS, Claude Haiku 5.5 and Streamlit.
"""


class Demo:
    """What the public page adds to app.py."""

    max_chars = limits.MAX_CHARS

    def show_intro(self):
        st.markdown(INTRO)
        with st.container(border=True):
            st.markdown(RESULTS)

    def show_examples(self, week, disabled):
        """Show what is left and requests to click on. Return the one that was clicked."""
        item = week.stock.index[0]
        examples = {
            "Cap a supplier": "cap S2 at $300",
            "Raise a forecast": f"demand for {item} will be 50% higher",
            "Ask about a risk": f"what is the stockout risk for {item}?",
        }
        clicked = None
        for column, (label, text) in zip(st.columns(len(examples)), examples.items()):
            if column.button(label, help=text, disabled=disabled, width="stretch"):
                clicked = text
        left = limits.MAX_PER_VISIT - st.session_state.get(SENT, 0)
        st.caption(
            f"{left} of {limits.MAX_PER_VISIT} messages left in this visit. They go to Claude, "
            "Anthropic's AI model, so don't type anything private."
        )
        return clicked

    def refuse(self, text):
        """Count a message, or return why it can't be sent."""
        if text.lower() == "reset":
            return None  # this one doesn't reach the model
        if st.session_state.get(SENT, 0) >= limits.MAX_PER_VISIT:
            return "You have used all messages of this visit. The rest of the page still works."
        if not limits.EVERYONE.take():
            return "The demo has reached its messages for today. The chat is back tomorrow."
        st.session_state[SENT] = st.session_state.get(SENT, 0) + 1
        return None


def use_saved_key():
    """Pass on the key from Streamlit's secrets, where the hosted demo keeps it."""
    try:
        os.environ[KEY] = st.secrets[KEY]
    except (FileNotFoundError, KeyError):
        pass  # no secrets, so the environment decides, and without a key only the chat is off


use_saved_key()
app.main(OPTIONS, Demo())
