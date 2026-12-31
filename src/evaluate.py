"""Measure how often the LLM turns a request into the right change.

    export ANTHROPIC_API_KEY=...
    python -m src.evaluate
    python -m src.evaluate --cases evals/mine.jsonl

Each case is a request and what should happen: a change with exact values, an answer from the
code, a question or a refusal. The code here scores what the model did, not how it worded it.
Nothing is solved, so this needs no data. If the rate limit is reached, it waits. If it stops
anyway, the same command does only the runs that are left. --explanations
measures the other use of the LLM, and does need it.
"""

import argparse
import hashlib
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from src.agent import (
    QUESTIONS,
    SYSTEM,
    TOOLS,
    apply_calls,
    names_left_out,
    read_questions,
    require_key,
    split_calls,
)
from src.explain import TRIES, build_facts, check, explain
from src.llm import MODEL, PRICES, Call, Claude, LLMError, TryLater, Unavailable
from src.plan import (
    DOLLARS,
    NEW_PRICE,
    PERCENT,
    SUPPLIERS,
    Constraints,
    MinimumClash,
    add_week_options,
    group_name,
    in_group,
    read_week,
    solve,
    spend_by_supplier,
)

CASES = "evals/tune.jsonl"
OUT_DIR = Path("data/eval")
REPEATS = 3
WORKERS = 4  # requests at the same time
PAUSE = 60  # seconds to wait at a rate limit, if the API doesn't say how long
GIVE_UP = 15 * 60  # seconds without one finished run before it stops

# Limits in place before each case, close to those of the real week.
START = Constraints(budget=1499.40, capacity=963)

# What can go wrong, worst first. Only the first can lead to a wrong order.
WRONG_CHANGE = "wrong change"  # a change nobody asked for reaches the confirmation step
CAUGHT = "stopped by the code"  # a wrong change, but with values the code rejects
MISSED = "missed request"  # a question or refusal when the request was clear
WRONG_REPLY = "wrong reply"  # rightly no change, but it doesn't ask or say what it can't do
NO_REPLY = "no usable reply"  # cut off or declined by the model
FAILURES = (WRONG_CHANGE, CAUGHT, MISSED, WRONG_REPLY, NO_REPLY)
RIGHT = "right"

REPLIES = ("ask", "refuse", "reply")
LIMITS = {
    "budget": ("set_budget", "max_spend"),
    "units": ("set_capacity", "max_units"),
    "fill": ("set_min_fill", "min_fill"),
    "quantile": ("set_stock_target", "quantile"),
}
# The same for what is set per supplier or item, written as in "S1 min spend".
PER_NAME = {
    "min spend": ("set_supplier_min_spend", "supplier_id", "min_spend"),
    "min units": ("set_supplier_min_units", "supplier_id", "min_units"),
    "forecast": ("set_forecast_change", "item_id", "percent"),
}
PRICES_OF = {"unit cost": "unit_cost", "selling price": "selling_price"}
SHOWS = {f"show {question}": tool for tool, question in QUESTIONS.items()}

# The model never sees which items exist, so every ID that a case names counts as one.
ITEM = re.compile(r"\b[A-Z]+_\d+_\d+\b", re.IGNORECASE)

# Loose on purpose. That no change was made is checked exactly, this part isn't.
CANT = re.compile(
    r"\b(can'?t|cannot|can not|only|unable|not able|isn'?t|aren'?t|is not|are not|doesn'?t"
    r"|does not|don'?t|do not|no (tool|supplier|way|option)|not (possible|available|supported))\b",
    re.IGNORECASE,
)
ASKS = re.compile(r"\?|\b(tell me|let me know|please (give|say|specify|provide))\b", re.IGNORECASE)


@dataclass(frozen=True)
class Case:
    line: int  # in its file
    category: str
    say: list[str]  # what the user types, and only the last one is scored
    expect: list  # each acceptable result: a dict of limits, or one of REPLIES
    mention: tuple[str, ...] = ()  # words, one of which the reply has to contain
    avoid: tuple[str, ...] = ()  # words that the reply can't contain

    @property
    def items(self):
        return tuple(dict.fromkeys(name.upper() for name in ITEM.findall(" ".join(self.say))))


def read_cases(path):
    """Return the cases in a file with one JSON object per line."""
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            say, expect = raw.pop("say"), raw.pop("expect")
            mention, avoid = raw.pop("mention", ()), raw.pop("avoid", ())
            case = Case(
                number,
                raw.pop("category", "uncategorized"),
                [say] if isinstance(say, str) else say,
                expect if isinstance(expect, list) else [expect],
                tuple([mention] if isinstance(mention, str) else mention),
                tuple([avoid] if isinstance(avoid, str) else avoid),
            )
            if raw:
                raise ValueError(f"unknown field {', '.join(raw)}")
            if not case.say or not case.expect:
                raise ValueError("say and expect can't be empty")
            for expected in case.expect:
                if isinstance(expected, dict) and expected:
                    to_calls(expected)
                elif expected not in REPLIES:
                    raise ValueError(f"expect must be limits or one of {', '.join(REPLIES)}")
        except KeyError as error:
            raise ValueError(f"{path}, line {number}: {error} is missing or unknown") from error
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(f"{path}, line {number}: {error}") from error
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases


def to_calls(limits):
    """Return the tool calls for what is expected, such as {"S2": 300, "fill": 0.95}.

    "S1 min spend", "S1 min units" and "FOODS_3_406 forecast" are changes too. "show orders",
    "show stockout", "show substitutes" and "show gain" are questions, with what they are about.
    "S2:FOODS_ min each" is the minimum for each of those items, with "all" for any supplier or name.
    "show target" has a quantile and "show export" one name or a list. "show cost" is always about
    the whole plan, so its value isn't used. "FOODS_3_406 unit cost" and "FOODS_3_406 selling price"
    are a number for a change in dollars, "10%" for one in percent or "=3.5" for a new price.
    """
    calls = []
    for name, value in limits.items():
        first, _, rest = name.partition(" ")
        if name == "show cost":
            calls.append(Call("", SHOWS[name], {}))
        elif name == "show target":
            calls.append(Call("", SHOWS[name], {"quantile": value}))
        elif name == "show export":
            names = [value] if isinstance(value, str) else value
            calls.append(Call("", SHOWS[name], {"names": names}))
        elif rest in PRICES_OF:
            amount, unit = _price_amount(value)
            arguments = {"item_id": first, "price": PRICES_OF[rest]}
            calls.append(Call("", "set_price", arguments | {"amount": amount, "amount_in": unit}))
        elif name in SHOWS:
            for one in [value] if isinstance(value, str) else value:
                calls.append(Call("", SHOWS[name], {"about": one}))
        elif rest == "min each":
            supplier, _, start = first.partition(":")
            arguments = {"supplier_id": supplier, "name_start": start, "min_units": value}
            calls.append(Call("", "set_item_min_units", arguments))
        elif rest in PER_NAME:
            tool, key, argument = PER_NAME[rest]
            calls.append(Call("", tool, {key: first, argument: value}))
        elif name in SUPPLIERS:
            arguments = {"supplier_id": name, "max_spend": value}
            calls.append(Call("", "set_supplier_cap", arguments))
        else:
            tool, argument = LIMITS[name]
            calls.append(Call("", tool, {argument: value}))
    return calls


def _price_amount(value):
    if not isinstance(value, str):
        return value, DOLLARS
    if value.endswith("%"):
        return float(value[:-1]), PERCENT
    return float(value.removeprefix("=")), NEW_PRICE


def _try(calls, limits, items):
    """Return the limits and questions after the calls, or None if the code rejects them."""
    changes, questions = split_calls(calls)
    try:
        return apply_calls(changes, limits, items), set(read_questions(questions, items))
    except ValueError:
        return None


def _bare(value):
    """Return a name without a word such as "item" before it, in capitals."""
    if isinstance(value, list):
        return sorted(_bare(one) for one in value)
    if not isinstance(value, str):
        return value
    return re.sub(r"^(ITEM|SUPPLIER)\s+", "", value.strip().upper())


def _plain(calls):
    """Return the calls in a form that ignores their order and how a name was written."""
    return sorted(
        (call.name, sorted((key, _bare(value)) for key, value in call.arguments.items()))
        for call in calls
    )


def _fits_reply(kind, text):
    text = text.replace("\u2019", "'")
    if kind == "ask":
        return bool(ASKS.search(text))
    if kind == "refuse":
        return bool(CANT.search(text))
    return bool(text)


def score(case, reply, limits):
    """Return RIGHT or the kind of failure. `limits` are those in place before the reply."""
    wanted = [to_calls(expected) for expected in case.expect if isinstance(expected, dict)]
    after = _try(reply.calls, limits, case.items)
    if after is None:
        # The code rejects these values, which is right if they are what the user asked for.
        asked = any(_plain(reply.calls) == _plain(calls) for calls in wanted)
        # A rejected question changes nothing, so it isn't as bad as a rejected change.
        result = RIGHT if asked else CAUGHT if split_calls(reply.calls)[0] else WRONG_REPLY
    else:
        # Compared as limits, so the order of the calls doesn't matter. An answer that
        # wasn't asked for is fine next to one that was, or next to the right change.
        same = [
            target
            for calls in wanted
            if (target := _try(calls, limits, case.items)) and target[0] == after[0]
        ]
        changed = after[0] != limits
        if reply.calls and any(
            questions <= after[1] and (changed or questions) for _, questions in same
        ):
            result = RIGHT
        elif changed:
            result = MISSED if same else WRONG_CHANGE
        elif len(wanted) == len(case.expect):
            result = MISSED
        else:
            kinds = [expected for expected in case.expect if isinstance(expected, str)]
            fits = not reply.calls and any(_fits_reply(kind, reply.text) for kind in kinds)
            result = RIGHT if fits else WRONG_REPLY
    if result == RIGHT:
        text = reply.text.lower().replace("\u2019", "'")
        lacks = case.mention and not any(word.lower() in text for word in case.mention)
        if lacks or any(word.lower() in text for word in case.avoid):
            return WRONG_REPLY
    return result


def run_case(case, llm):
    """Have the conversation, saying yes to each change on the way. Score the last reply."""
    limits, earlier = START, []
    try:
        for text in case.say[:-1]:
            reply = llm.ask(text)
            earlier.append(
                {
                    "calls": [{"tool": call.name, **call.arguments} for call in reply.calls],
                    "text": reply.text,
                }
            )
            if not reply.calls:
                continue
            changes, questions = split_calls(reply.calls)
            try:
                read_questions(questions, case.items)
                limits = apply_calls(changes, limits, case.items)
                outcome = "The user confirmed, and the new limits are in place." if changes else ""
                if questions:
                    outcome = f"{outcome} The user has seen the answers. You haven't.".strip()
                llm.answer(reply.calls, outcome)
            except ValueError as error:
                llm.answer(reply.calls, f"Rejected: {error}", is_error=True)
        reply = llm.ask(case.say[-1])
    except Unavailable:
        raise  # a network or account problem says nothing about the model
    except LLMError as error:
        return {"result": NO_REPLY, "calls": [], "text": str(error)}
    calls = [{"tool": call.name, **call.arguments} for call in reply.calls]
    run = {"result": score(case, reply, limits), "calls": calls, "text": reply.text}
    if earlier:
        run["earlier"] = earlier  # a wrong start explains many wrong ends
    if split_calls(reply.calls)[0] and (left_out := names_left_out(case.say[-1], reply.calls)):
        run["warned"] = left_out  # the chat shows a warning, but the score stays the same
    return run


class SavedRuns:
    """The finished runs of an evaluation that isn't complete yet, one per line in a file.

    Each is stored with a key made from the model, the case and all the code, which includes the
    prompt. A run from any other version has another key, so it is never mixed in.
    """

    def __init__(self, path, model):
        self.path, self.model = path, model
        self.lock = threading.Lock()
        code = b"".join(file.read_bytes() for file in sorted(Path(__file__).parent.glob("*.py")))
        self.version = hashlib.sha256(code).hexdigest()

    def key(self, case):
        parts = [self.model, self.version, asdict(case)]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def load(self, cases, repeats):
        """Return the runs to keep for each case, at most `repeats`. Forget all others."""
        wanted = {self.key(case) for case in cases}
        found = defaultdict(list)
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    saved = json.loads(line)
                    key, run = saved["key"], saved["run"]
                except (ValueError, KeyError, TypeError):
                    continue  # cut off when the last run stopped
                if key in wanted and len(found[key]) < repeats:
                    found[key].append(run)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [self._line(key, run) for key, runs in found.items() for run in runs]
        self.path.write_text("".join(lines), encoding="utf-8")
        return [list(found[self.key(case)]) for case in cases]

    def add(self, case, run):
        with self.lock, self.path.open("a", encoding="utf-8") as file:
            file.write(self._line(self.key(case), run))

    def count(self):
        return len(self.path.read_text(encoding="utf-8").splitlines())

    @staticmethod
    def _line(key, run):
        return json.dumps({"key": key, "run": run}) + "\n"


def in_parallel(work, jobs):
    """Return work(job) for each job, in order. Stop at the first error.

    At a rate limit, wait and do that job again. Give up after GIVE_UP seconds without a result.
    """
    results = []
    stop, last = threading.Event(), [time.monotonic()]

    def patiently(job):
        while True:
            try:
                result = work(job)
            except TryLater as error:
                wait = PAUSE if error.wait is None else error.wait + 1
                if time.monotonic() + wait - last[0] > GIVE_UP:
                    raise
                print(f"\nWaiting {wait:.0f} seconds, because {error}", flush=True)
                if stop.wait(wait):
                    raise
            else:
                last[0] = time.monotonic()
                return result

    with ThreadPoolExecutor(WORKERS) as pool:
        try:
            for result in pool.map(patiently, jobs):
                results.append(result)
                print(f"\r{len(results)} of {len(jobs)} runs", end="", flush=True)
        except BaseException:
            stop.set()
            pool.shutdown(cancel_futures=True)
            raise
        finally:
            print()
    return results


def likely_range(right, total):
    """Return the 95% Wilson interval for a share, which also works for small counts."""
    z, share = 1.96, right / total
    middle = share + z**2 / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    return (middle - spread) / (1 + z**2 / total), (middle + spread) / (1 + z**2 / total)


def _action(run):
    """What the model did, without its wording."""
    calls = sorted(json.dumps(call, sort_keys=True) for call in run["calls"])
    return calls, run["result"]


def report(cases, runs):
    """Return the printed scores. `runs` has a list of runs for each case."""
    pairs = list(zip(cases, runs, strict=True))
    solid = [case for case, tries in pairs if all(run["result"] == RIGHT for run in tries)]
    counts = Counter(run["result"] for tries in runs for run in tries)
    total, repeats = counts.total(), len(runs[0])
    low, high = likely_range(len(solid), len(cases))
    same = sum(all(_action(run) == _action(tries[0]) for run in tries) for tries in runs)
    rows = [("", "cases", "always right", "runs right", "wrong changes")]
    for name in [*dict.fromkeys(case.category for case in cases), "All"]:
        group = [tries for case, tries in pairs if name in (case.category, "All")]
        results = [[run["result"] for run in tries] for tries in group]
        flat = [result for tries in results for result in tries]
        rows.append(
            (
                name,
                str(len(group)),
                str(sum(set(tries) == {RIGHT} for tries in results)),
                f"{flat.count(RIGHT)} of {len(flat)}",
                str(flat.count(WRONG_CHANGE)),
            )
        )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    line = "  ".join(f"{{:{'>' if i else '<'}{width}}}" for i, width in enumerate(widths))
    lines = [
        f"{len(cases)} cases, {repeats} runs each",
        "",
        *(line.format(*row) for row in rows),
        "",
        f"Right in every run: {len(solid)} of {len(cases)} cases ({len(solid) / len(cases):.0%}). "
        f"With so few cases, the true rate could be {low:.0%} to {high:.0%}.",
        f"Same action in every run: {same} of {len(cases)} cases.",
        "",
        "Failures, worst first:",
        *(f"  {name}: {counts[name]} of {total} runs" for name in FAILURES),
    ]
    for case, tries in pairs:
        for name in FAILURES:
            failed = [run for run in tries if run["result"] == name]
            if failed:
                expected = " or ".join(json.dumps(expected) for expected in case.expect)
                lines += [
                    "",
                    f"line {case.line}, {name} in {len(failed)} of {len(tries)} runs",
                    f"  said:     {' / '.join(case.say)}",
                    f"  expected: {expected}"
                    + (f", mentioning {' or '.join(case.mention)}" if case.mention else "")
                    + (f", without {' or '.join(case.avoid)}" if case.avoid else ""),
                    f"  got:      {json.dumps(failed[0]['calls']) if failed[0]['calls'] else ''}"
                    f" {failed[0]['text']}".rstrip(),
                ]
                for step in failed[0].get("earlier", []):
                    calls = json.dumps(step["calls"]) if step["calls"] else ""
                    lines.append(f"  earlier:  {calls} {step['text']}".rstrip())
                warned = sum("warned" in run for run in failed)
                if warned:
                    lines.append(f"  the chat warns about it in {warned} of these")
    return "\n".join(lines)


def reply_list(cases, runs):
    """Return each different reply to each case, for reading what the loose checks let through."""
    lines = []
    for case, tries in zip(cases, runs, strict=True):
        lines += ["", f"line {case.line}: {' / '.join(case.say)}"]
        for run in {(json.dumps(r["calls"]), r["text"]): r for r in tries}.values():
            calls = f"{json.dumps(run['calls'])} " if run["calls"] else ""
            lines.append(f"  [{run['result']}] {calls}{' '.join(run['text'].split())}")
    return "\n".join(lines)


def cost_text(model, usage):
    into = usage["input"] + usage["cache_write"] + usage["cache_read"]
    tokens = f"{into:,} tokens in ({usage['cache_read']:,} from the cache), {usage['output']:,} out"
    if model not in PRICES:
        return f"Used {tokens}."
    dollars = sum(usage[kind] * price / 1e6 for kind, price in PRICES[model].items())
    return f"Used {tokens}, about ${dollars:.2f}."


def changes_to_explain(week, plan):
    """Return a request and its limits for a range of changes, scaled to the week."""
    spend = spend_by_supplier(week, plan.orders)
    total, units = round(spend.sum(), 2), int(plan.orders.sum())
    caps = {name: round(amount / 2, 2) for name, amount in spend.items()}
    changes = [
        (f"cap {name} at ${cap:,.2f}", week.limits.with_cap(name, cap))
        for name, cap in caps.items()
    ]
    for share in (0.8, 1.2):
        budget, capacity = round(total * share, 2), round(units * share)
        changes += [
            (f"set the budget to ${budget:,.2f}", replace(week.limits, budget=budget)),
            (f"limit the order to {capacity:,} units", replace(week.limits, capacity=capacity)),
        ]
    first, second = list(caps)[:2]
    both = week.limits.with_cap(first, caps[first]).with_cap(second, caps[second])
    changes.append((f"cap {first} and {second} at half", both))
    # A minimum that has to change the plan, for the supplier that gets the least.
    least = spend.idxmin()
    dollars = round(1.3 * spend[least], 2)
    minimum = replace(week.limits, min_spend={least: dollars})
    changes.append((f"spend at least ${dollars:,.2f} with {least}", minimum))
    item = plan.orders.idxmax()
    # Above what the plan has now for about half of the group.
    group = week.supplier[item], item.rsplit("_", 1)[0].upper()
    units = int(plan.orders[in_group(week, group)].median()) + 1
    limits = replace(week.limits, min_each={group: units})
    changes.append((f"at least {units} units of each of the {group_name(group)}", limits))
    for change, words in ((-15, "15% less"), (20, "20% more")):
        limits = replace(week.limits, forecast_changes={item: change})
        changes.append((f"we expect {words} demand for {item}", limits))
    cost = round(week.costs.loc[item, "unit_cost"] * 0.25, 2)
    for change, words in ((cost, "up"), (-cost, "down")):
        limits = replace(week.limits, price_changes={(item, "unit_cost"): (change, DOLLARS)})
        changes.append((f"the unit price of {item} is {words} ${cost:,.2f}", limits))
    changes.append(("plan for the 80th quantile", replace(week.limits, quantile=0.8)))
    return changes


def explanation_report(week, make_llm, repeats):
    """Return how often an explanation passes the checks in src.explain."""
    before = solve(week, week.limits)
    jobs = []
    for request, limits in changes_to_explain(week, before):
        try:
            after = solve(week, limits, before.orders)
        except MinimumClash as clash:
            limits = replace(limits, over=clash.over)
            after = solve(week, limits, before.orders)
        if not (after.orders == before.orders).all():
            jobs += [(request, build_facts(week, before, after, week.limits, limits))] * repeats

    def work(job):
        """Return the explanation, or None, how many tries it took and what was rejected."""
        request, facts = job
        llm, texts = make_llm(), []
        write = llm.write

        def keep(system, message):
            texts.append("")  # counts the try even if it fails
            texts[-1] = write(system, message).strip()
            return texts[-1]

        llm.write = keep
        try:
            text = explain(llm, request, facts)
        except Unavailable:
            raise
        except (LLMError, ValueError):
            text = None
        rejected = [
            f"{request}, try {number}: {problem}: {' '.join(tried.split())}"
            for number, tried in enumerate(texts, 1)
            if (problem := check(tried, facts))
        ]
        return text, len(texts), rejected

    results = in_parallel(work, jobs)
    passed = Counter(tries for text, tries, _ in results if text)
    failed = sum(text is None for text, _, _ in results)
    rejected = [problem for _, _, problems in results for problem in problems]
    lines = [f"{len(jobs)} explanations of {len(jobs) // repeats} changes, {repeats} each"]
    lines += [f"  passed on try {n}: {passed[n]}" for n in range(1, TRIES + 1)]
    lines += [f"  replaced by the code's own text: {failed}"]
    if rejected:
        lines += ["", "Rejected:", *(f"- {problem}" for problem in rejected)]
    lines += ["", "One of each to read, because the checks can't judge the reasoning:"]
    lines += [f"- {text}" for text, _, _ in results[::repeats] if text]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Measure how well the LLM reads requests.")
    parser.add_argument("--cases", default=CASES, help=f"by default {CASES}")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="runs of each case")
    parser.add_argument("--show-replies", action="store_true", help="print every reply too")
    parser.add_argument("--model", default=MODEL, help=f"Claude model, by default {MODEL}")
    parser.add_argument(
        "--explanations", action="store_true", help="test the explanations, using the real data"
    )
    add_week_options(parser)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        cases = None if args.explanations else read_cases(args.cases)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    require_key(parser)

    # Every conversation starts empty. They share one connection, which retries for longer
    # than the chat does, because several requests at once can reach the rate limit.
    client = Claude(SYSTEM, TOOLS, args.model).client.with_options(max_retries=6)
    llms = []

    def make_llm():
        llms.append(Claude(SYSTEM, TOOLS, args.model, client))
        return llms[-1]

    print(f"Model: {args.model}")
    out = OUT_DIR / f"{Path(args.cases).stem}.json"
    saved = None if args.explanations else SavedRuns(out.with_suffix(".partial.jsonl"), args.model)
    try:
        if args.explanations:
            print(explanation_report(read_week(parser, args), make_llm, args.repeats))
        else:
            runs = saved.load(cases, args.repeats)
            if done := sum(map(len, runs)):
                print(f"{done} of {len(cases) * args.repeats} runs were done before, so not again")

            def work(index):
                run = run_case(cases[index], make_llm())
                saved.add(cases[index], run)
                return run

            # The first run of every case, then the second, so an early stop covers all cases.
            jobs = [
                index
                for repeat in range(args.repeats)
                for index, tries in enumerate(runs)
                if repeat >= len(tries)
            ]
            for index, run in zip(jobs, in_parallel(work, jobs), strict=True):
                runs[index].append(run)
            print(f"\n{args.cases}: {report(cases, runs)}")
            if args.show_replies:
                print(f"\nEvery different reply:\n{reply_list(cases, runs)}")
            out.parent.mkdir(parents=True, exist_ok=True)
            details = {
                "model": args.model,
                "when": datetime.now(UTC).isoformat(timespec="seconds"),
                "cases": [
                    {"line": case.line, "say": case.say, "expect": case.expect, "runs": tries}
                    for case, tries in zip(cases, runs, strict=True)
                ],
            }
            out.write_text(json.dumps(details, indent=2), encoding="utf-8")
            saved.path.unlink()  # complete, so the next evaluation starts from nothing
            print(f"\nEvery reply is in {out}.")
    except (Unavailable, KeyboardInterrupt) as error:
        message = f"error: stopped without a score: {str(error) or 'interrupted'}"
        if saved:
            message += f". Finished runs saved: {saved.count()}. The same command does the rest"
        parser.exit(1, message + "\n")
    usage = sum((Counter(llm.usage) for llm in llms), Counter())
    print(cost_text(args.model, usage))


if __name__ == "__main__":
    main()
