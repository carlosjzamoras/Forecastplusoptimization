"""The weekly order in the browser: the plan, a chat to change it, and forecast error.

    streamlit run app.py
    streamlit run app.py -- --date 2016-05-08

The chat is the same code as python -m src.agent, so nothing changes without a confirmation.
Without an API key, everything but the chat works. demo/streamlit_app.py shows the same page to
the public, with made-up data and limits on the chat.
"""

import argparse
import logging
import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.agent import SYSTEM, TOOLS, Conversation, key_problem
from src import answers
from src.answers import order_table, stockout_risk
from src.backtest import QUANTILES, daily_units
from src.llm import MODEL, Claude
from src.plan import (
    SUPPLIERS,
    add_week_options,
    change_text,
    current_forecast,
    limit_names,
    money,
    overruns,
    planned_fill,
    price_text,
    read_week,
    solve,
    spend_by_supplier,
    units_by_supplier,
    with_changes,
)
from src.tracking import BASELINE, error_by_week, item_history
from src.tracking import MODEL as OUR_MODEL

BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#9c9c9c"
CHAT_HEIGHT = 560


class Parser(argparse.ArgumentParser):
    """Raises instead of ending the process, so that the page can show the message."""

    def exit(self, status=0, message=None):
        raise ValueError((message or "").strip().removeprefix("error: "))


def read_options(argv=None):
    parser = Parser(description="Show the weekly order in the browser.")
    add_week_options(parser)
    parser.add_argument("--past-forecasts", default="data/past_forecasts.parquet")
    parser.add_argument("--model", default=MODEL, help=f"Claude model, by default {MODEL}")
    return parser, parser.parse_args(argv)


def stamp(path):
    """Return when a file last changed, so that a new version isn't mixed with cached results."""
    path = Path(path)
    return path.stat().st_mtime_ns if path.is_file() else None


@st.cache_data(show_spinner="Working out the order...")
def load_plan(data, forecasts, date, stamps):
    """Return the week and its plan before any change."""
    args = argparse.Namespace(data=data, forecasts=forecasts, date=date)
    week = read_week(Parser(), args)
    return week, solve(week, week.limits)


@st.cache_data(show_spinner="Reading the forecasts...")
def load_history(data, forecasts, past_forecasts, stamps):
    """Return daily sales by item, and every forecast there is."""
    tables = [pd.read_parquet(path) for path in (past_forecasts, forecasts) if stamp(path)]
    return daily_units(pd.read_parquet(data)), pd.concat(tables, ignore_index=True)


@st.cache_data(show_spinner=False)
def load_error(units, forecasts, date):
    return error_by_week(units, forecasts, date)


def markdown(text):
    """Return text for st.markdown, which would read two dollar signs as a formula."""
    return text.strip("\n").replace("$", "\\$").replace("\n", "  \n")


def split_tables(text):
    """Split printed text into pairs: whether it is a table, and its lines.

    The reports are written for a terminal. Their tables have columns two or more spaces apart
    and need a fixed-width font, while the sentences around them need to wrap.
    """
    parts = []
    for line in text.strip("\n").split("\n"):
        table = bool(re.search(r"\S {2,}\S", line)) or bool(re.match(r" {3,}\S", line))
        if parts and parts[-1][0] == table:
            parts[-1][1].append(line)
        else:
            parts.append((table, [line]))
    return [(table, "\n".join(lines)) for table, lines in parts if any(map(str.strip, lines))]


def show_text(text):
    for table, part in split_tables(text):
        if table:
            st.code(part, language=None)
        else:
            st.markdown(markdown(part))


def exported_files(text):
    """Return the CSV files that a message says were written, if they are still there.

    Only names in the exports folder count, because the model writes some of the messages.
    """
    names = re.findall(r"^Wrote (\S+\.csv): ", text, re.MULTILINE)
    paths = [Path(name) for name in names]
    return [path for path in paths if path.parent == answers.EXPORTS and path.is_file()]


class Panel:
    """What the browser page has to remember between clicks.

    It is an ordinary object, and not separate values in the session state, because Streamlit
    can stop the script at any access to those. A finished solve would then be half saved.
    """

    def __init__(self, week, original, model):
        self.messages = []  # who said it and the text
        self.steps = self.ask = None  # a request that waits for the user
        self.problem = key_problem()
        llm = None if self.problem else Claude(SYSTEM, TOOLS, model)
        self.talk = Conversation(week, llm, self.show, original)

    def show(self, text):
        self.messages.append(("assistant", text))

    def send(self, text):
        """Start on a request, and go on until it is finished or needs an answer."""
        self.messages.append(("user", text))
        self.steps = self.talk.respond(text)
        self._go_on(None)

    def answer(self, value):
        """Answer the open question."""
        self.messages.append(("user", self.ask.options[value]))
        self._go_on(value)

    def _go_on(self, value):
        self.ask = None
        try:
            self.ask = self.steps.send(value)
        except StopIteration:
            pass
        except Exception as error:
            logging.exception("The request failed")
            self.show(f"Something went wrong: {error}. The order on this page is up to date.")


def changes_in_force(week, constraints):
    """Return a line for everything that differs from the week's original limits."""
    was, now = limit_names(week.limits), limit_names(constraints)
    lines = [
        f"{name[0].upper() + name[1:]} is {value}"
        for key, (name, value, _) in now.items()
        if key not in was or was[key][1] != value
    ]
    lines += [
        f"You agreed to go over {name} of {limit} by {much}"
        for name, limit, much in overruns(constraints, constraints.over)
    ]
    lines += [
        f"The forecast for {item} is {change_text(change)} than the model's"
        for item, change in constraints.forecast_changes.items()
    ]
    current = with_changes(week, constraints)
    lines += [
        f"{item} costs {price_text(current, item)}"
        for item in dict.fromkeys(item for item, _ in constraints.price_changes)
    ]
    return lines


def show_summary(week, talk):
    limits, plan, first = talk.constraints, talk.plan, talk.original
    now, then = with_changes(week, limits), week
    spend, was = spend_by_supplier(now, plan.orders).sum(), spend_by_supplier(then, first.orders)
    fill, fill_was = planned_fill(now, plan.orders), planned_fill(then, first.orders)
    changed = limits != week.limits

    def delta(change, text):
        if not changed:
            return None
        return f"{'-' if change < 0 else '+'}{text(abs(change))}"

    units = "{:,.0f}".format
    cost = round(plan.expected_cost, 2) - round(first.expected_cost, 2)
    boxes = st.columns(4)
    boxes[0].metric(
        "Planned cost",
        money(plan.expected_cost),
        delta(cost, money),
        delta_color="inverse",
        help="An estimate of what running short and leftover stock will cost this week. It isn't "
        "what the order costs to buy.",
    )
    boxes[1].metric(
        "Spend" if limits.budget is None else f"Spend (budget \\{money(limits.budget)})",
        money(spend),
        delta(round(spend, 2) - round(was.sum(), 2), money),
        delta_color="off",
    )
    boxes[2].metric(
        "Units" if limits.capacity is None else f"Units (limit {units(limits.capacity)})",
        units(plan.orders.sum()),
        delta(plan.orders.sum() - first.orders.sum(), units),
        delta_color="off",
    )
    boxes[3].metric(
        "Demand filled",
        f"{fill:.1%}",
        delta(round(100 * fill, 1) - round(100 * fill_was, 1), "{:.1f} points".format),
        help="The estimated share of expected demand that stock and order cover.",
    )
    if changed:
        lines = ["**In force now, with the figures above against the original order:**"]
        lines += [f"- {line}" for line in changes_in_force(week, limits)]
        st.markdown("\n".join(lines).replace("$", "\\$"))


def show_orders(week, talk):
    limits, plan = talk.constraints, talk.plan
    now = with_changes(week, limits)
    spend, units = spend_by_supplier(now, plan.orders), units_by_supplier(now, plan.orders)
    suppliers = pd.DataFrame(
        {
            "Supplier": spend.index,
            "Items": (plan.orders > 0).groupby(now.supplier).sum().to_numpy(),
            "Units": units.to_numpy(),
            "Spend": spend.to_numpy(),
        }
    )
    dollars = st.column_config.NumberColumn(format="$%,.2f")
    st.dataframe(suppliers, hide_index=True, column_config={"Spend": dollars})

    chosen = st.segmented_control(
        "Supplier", ["All", *SUPPLIERS], default="All", label_visibility="collapsed"
    )
    items = pd.DataFrame(
        {
            "Item": now.stock.index,
            "Supplier": now.supplier.to_numpy(),
            "Order": plan.orders.to_numpy(),
            "Change": (plan.orders - talk.original.orders).to_numpy(),
            "In stock": now.stock.to_numpy(),
            "Expected demand": now.demand.mean(axis=1).to_numpy(),
            "Stockout risk": 100 * stockout_risk(week, limits, plan.orders).to_numpy(),
            "Spend": (plan.orders * now.costs["unit_cost"]).to_numpy(),
        }
    )
    if limits == week.limits:
        items = items.drop(columns="Change")
    if chosen in SUPPLIERS:
        items = items[items["Supplier"] == chosen]
    st.dataframe(
        items.sort_values("Spend", ascending=False, kind="stable"),
        hide_index=True,
        height=420,
        column_config={
            "Spend": dollars,
            "Expected demand": st.column_config.NumberColumn(format="%.1f"),
            "Stockout risk": st.column_config.NumberColumn(
                format="%.0f%%",
                help="The estimated chance that the week's demand is above stock plus order.",
            ),
            "Change": st.column_config.NumberColumn(
                format="%+d", help="Units, against the original order"
            ),
        },
    )
    table = order_table(now, plan)
    st.download_button(
        "Download the whole order as CSV",
        table[table["order_units"] > 0].to_csv(index=False),
        f"orders_{week.date:%Y-%m-%d}.csv",
        "text/csv",
        on_click="ignore",
    )


def show_item(week, talk, forecasts):
    limits, plan = talk.constraints, talk.plan
    by_spend = (plan.orders * week.costs["unit_cost"]).sort_values(ascending=False, kind="stable")
    item = st.selectbox("Item", sorted(week.stock.index), index=None, placeholder=by_spend.index[0])
    item = item or by_spend.index[0]
    past = item_history(forecasts, item, week.date)
    coming = current_forecast(week, limits).loc[[item], list(QUANTILES)]
    table = pd.concat([past, coming.assign(forecast_date=week.date)], ignore_index=True)
    covered = week.stock[item] + plan.orders[item]

    x = alt.X("forecast_date:T", title="Week from", axis=alt.Axis(grid=False, format="%b %d"))
    tips = [alt.Tooltip("forecast_date:T", title="Week from", format="%Y-%m-%d")]
    tips += [
        alt.Tooltip(f"{name}:Q", title=f"{share:.0%} of weeks below", format=".1f")
        for name, share in QUANTILES.items()
    ]
    tips.append(alt.Tooltip("actual:Q", title="Sold", format=",.0f"))
    names = ["Forecast, middle to 95%", "Sold", "Stock plus order"]
    color = alt.Color(
        "what:N",
        scale=alt.Scale(domain=names, range=[BLUE, INK, ORANGE]),
        legend=alt.Legend(title=None, orient="top", symbolOpacity=1),
    )
    base = alt.Chart(table)
    band = base.transform_calculate(what=f"'{names[0]}'")
    sold = base.transform_filter("isValid(datum.actual)").transform_calculate(what=f"'{names[1]}'")
    order = alt.Chart(
        pd.DataFrame({"forecast_date": [week.date], "covered": [covered], "what": [names[2]]})
    ).mark_point(size=110, filled=True, shape="diamond", opacity=1)
    chart = alt.layer(
        band.mark_area(opacity=0.18).encode(
            x, alt.Y("q50:Q", title="Units a week"), alt.Y2("q95:Q"), color
        ),
        band.mark_line(strokeWidth=2).encode(x, alt.Y("q50:Q"), color),
        sold.mark_circle(size=60, opacity=1).encode(x, alt.Y("actual:Q"), color),
        order.encode(
            x, alt.Y("covered:Q"), color, tooltip=[alt.Tooltip("covered:Q", title=names[2])]
        ),
        # Wide and invisible, so that the pointer only has to be near the week.
        base.mark_rule(strokeWidth=16, opacity=0).encode(x, tooltip=tips),
    )
    st.altair_chart(chart.properties(height=320), width="stretch")
    st.caption(
        f"The last week is the one being planned: {week.stock[item]:,.0f} in stock and "
        f"{plan.orders[item]:,.0f} on order. Half of all weeks should sell less than the line, and "
        "95% less than the top of the band."
    )


def line_chart(table, column, title, percent=False, target=None):
    """Return the model and the baseline over time, with the same colors in every chart."""
    form = ".0%" if percent else ".2f"
    names = [OUR_MODEL, BASELINE]
    x = alt.X("forecast_date:T", title="Week from", axis=alt.Axis(grid=False, format="%b %Y"))
    y = alt.Y(
        f"{column}:Q",
        title=title,
        axis=alt.Axis(format=form),
        scale=alt.Scale(zero=not percent),
    )
    color = alt.Color(
        "model:N",
        scale=alt.Scale(domain=names, range=[BLUE, ORANGE]),
        legend=alt.Legend(title=None, orient="top", symbolOpacity=1),
    )
    lines = alt.Chart(table).mark_line(strokeWidth=2).encode(x, y, color)
    wide = table.pivot(index="forecast_date", columns="model", values=column).reset_index()
    tips = [alt.Tooltip("forecast_date:T", title="Week from", format="%Y-%m-%d")]
    tips += [alt.Tooltip(f"{name}:Q", format=form) for name in names]
    hover = alt.Chart(wide).mark_rule(strokeWidth=12, opacity=0).encode(x, tooltip=tips)
    layers = [lines, hover]
    if target is not None:
        layers.insert(0, alt.Chart().mark_rule(color=GRAY).encode(y=alt.datum(target)))
    return alt.layer(*layers, data=table).properties(height=240)


def show_error(week, units, forecasts):
    scores = load_error(units, forecasts, week.date)
    if scores.empty:
        st.info("No forecast week had ended by this date, so there is no error to show yet.")
        return
    dates = scores["forecast_date"]
    mean = scores.groupby("model")[["loss_mean", "cover_q95"]].mean()
    loss = scores.pivot(index="forecast_date", columns="model", values="loss_mean")
    better = (loss[OUR_MODEL] < loss[BASELINE]).sum()
    change = mean.loc[OUR_MODEL, "loss_mean"] / mean.loc[BASELINE, "loss_mean"] - 1
    boxes = st.columns(3)
    boxes[0].metric(
        "Average error",
        f"{mean.loc[OUR_MODEL, 'loss_mean']:.2f} units",
        f"{change:+.1%} against the baseline",
        delta_color="inverse",
    )
    boxes[1].metric("Weeks better than the baseline", f"{better} of {len(loss)}")
    boxes[2].metric(
        "Weeks below the 95% forecast",
        f"{mean.loc[OUR_MODEL, 'cover_q95']:.1%}",
        help="Over all items and weeks. It should be close to 95%.",
    )
    st.markdown("**Forecast error each week** (mean pinball loss, lower is better)")
    st.altair_chart(line_chart(scores, "loss_mean", "Units per item"), width="stretch")
    st.markdown("**Share of items that sold no more than their 95% forecast** (gray line: 95%)")
    st.altair_chart(
        line_chart(scores, "cover_q95", "Share of items", percent=True, target=0.95),
        width="stretch",
    )
    st.caption(
        f"Weeks from {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}, each forecast by a model "
        "trained only on earlier weeks. The model's settings were chosen on 16 of these weeks, so "
        "only the last 8 forecast dates test it fairly. The baseline is a four-week average with "
        "its own past errors. An item too new for the baseline is left out of both."
    )
    with st.expander("Show the figures"):
        wide = scores.pivot(
            index="forecast_date", columns="model", values=["loss_mean", "cover_q95"]
        )
        labels = {"loss_mean": "error", "cover_q95": "below 95% forecast"}
        wide.columns = [f"{model}, {labels[name]}" for name, model in wide.columns]
        wide.index = wide.index.strftime("%Y-%m-%d").rename("Week from")
        st.dataframe(wide.iloc[::-1].round(3))


def show_chat(week, panel, demo=None):
    st.subheader("Change it or ask about it")
    if panel.problem and demo:
        st.info("The chat is off right now. Everything else on this page works.")
        return
    if panel.problem:
        st.info(
            f"The chat is off: {panel.problem}, then start the app again in the same terminal. "
            "Everything else on this page works without a key."
        )
        return
    item = week.stock.index[0]
    with st.container(height=CHAT_HEIGHT):
        if not panel.messages:
            st.markdown(
                markdown(
                    "Try one of these:\n"
                    "- cap S2 at $300\n"
                    f"- what is the stockout risk for {item}?\n"
                    "- if we meet demand at the 80th quantile, what does it cost against the "
                    "revenue we lose?\n\n"
                    "You confirm every change before anything is solved. Type reset to go back to "
                    "the original order."
                )
            )
        for number, (who, text) in enumerate(panel.messages):
            with st.chat_message(who):
                headline = re.search(r"^Planned cost goes from .*$", text, re.MULTILINE)
                if headline:
                    st.markdown(markdown(headline[0]))
                    with st.expander("Full report"):
                        show_text(text)
                else:
                    show_text(text)
                # On AWS the file is in the container, where the user can't open it.
                for path in exported_files(text) if who == "assistant" else []:
                    st.download_button(
                        f"Download {path.name}",
                        path.read_bytes(),
                        path.name,
                        "text/csv",
                        key=f"export_{number}_{path.name}",
                        on_click="ignore",
                    )
        working = st.empty()
        if panel.ask:
            for value, label in panel.ask.options.items():
                # A new key for each question, so that an old click can't answer a new one.
                key = f"answer_{len(panel.messages)}_{value}"
                if st.button(label, key=key, type="primary" if value == "y" else "secondary"):
                    with working, st.spinner("Solving. A minimum fill can take a minute or two..."):
                        panel.answer(value)
                    st.rerun()
    waiting = panel.ask is not None
    clicked = demo.show_examples(week, disabled=waiting) if demo else None
    text = st.chat_input(
        "Answer the question above first" if waiting else "Type a change or a question",
        disabled=waiting,
        max_chars=demo.max_chars if demo else None,
    )
    text = text or clicked
    # A message sent while the last request was still running must not replace its question.
    if text and text.strip() and not waiting:
        if demo and (refusal := demo.refuse(text.strip())):
            st.warning(refusal)
            return
        with working, st.spinner("Reading your request..."):
            panel.send(text.strip())
        st.rerun()


def main(argv=None, demo=None):
    """Show the page. A `demo` adds an introduction, and decides who may still use the chat."""
    st.set_page_config("Weekly order", layout="wide")
    if demo:
        demo.show_intro()
    try:
        parser, args = read_options(argv)
        for path, step in {args.data: "src.data", args.forecasts: "src.forecast"}.items():
            if stamp(path) is None:
                raise ValueError(f"{path} not found, run python -m {step} first")
        files = args.data, args.forecasts, args.past_forecasts
        stamps = tuple(stamp(path) for path in files)
        units, forecasts = load_history(*files, stamps)
        dates = pd.read_parquet(args.forecasts, columns=["forecast_date"])["forecast_date"]
        dates = [f"{date:%Y-%m-%d}" for date in sorted(dates.unique(), reverse=True)]
        if args.date is not None and args.date not in dates:
            raise ValueError(f"No forecasts for {args.date}. Choose from {', '.join(dates[::-1])}")
        title, picker = st.columns([4, 1], vertical_alignment="bottom")
        date = picker.selectbox(
            "Week from",
            dates,
            index=dates.index(args.date) if args.date else 0,
            help="Choosing another week starts over, without the changes made here.",
        )
        week, original = load_plan(args.data, args.forecasts, date, stamps)
    except (ValueError, RuntimeError) as error:
        st.error(markdown(str(error)))
        st.stop()
    title.title(f"Order for the week from {date}")

    version = date, stamps, args.model
    if st.session_state.get("version") != version:
        st.session_state["panel"] = Panel(week, original, args.model)
        st.session_state["version"] = version
    panel = st.session_state["panel"]

    left, right = st.columns([5, 4], gap="large")
    with left:
        show_summary(week, panel.talk)
        orders, item, error = st.tabs(["Orders", "Forecast by item", "Forecast error"])
        with orders:
            show_orders(week, panel.talk)
        with item:
            show_item(week, panel.talk, forecasts)
        with error:
            show_error(week, units, forecasts)
    with right:
        show_chat(week, panel, demo)


if __name__ == "__main__":
    main()
