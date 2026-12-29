"""Measure how often the LLM turns a request into the right change.

    export ANTHROPIC_API_KEY=...
    python -m src.evaluate
    python -m src.evaluate --cases evals/fresh.jsonl

Each case is a request and what should happen: a change with exact values, a question or a
refusal. The code here scores what the model did, not how it worded it. Nothing is solved,
so this needs no data. --explanations measures the other use of the LLM, and does need it.
"""

import argparse
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from src.agent import SYSTEM, TOOLS, apply_calls, names_left_out, require_key
from src.explain import TRIES, build_facts, check, explain
from src.llm import MODEL, PRICES, Call, Claude, LLMError, Unavailable
from src.plan import SUPPLIERS, Constraints, add_week_options, read_week, solve, spend_by_supplier

CASES = "evals/tune.jsonl"
OUT_DIR = Path("data/eval")
REPEATS = 3
WORKERS = 4  # requests at the same time

# Limits in place before each case, close to those of the real week.
START = Constraints(budget=1499.40, capacity=963)

# What can go wrong, worst first. Only the first can lead to a wrong order.
WRONG_CHANGE = "wrong change"  # a change nobody asked for reaches the confirmation step
CAUGHT = "stopped by the code"  # a wrong change, but with values the code rejects
MISSED = "missed change"  # a question or refusal when the request was clear
WRONG_REPLY = "wrong reply"  # rightly no change, but it doesn't ask or say what it can't do
NO_REPLY = "no usable reply"  # cut off or declined by the model
FAILURES = (WRONG_CHANGE, CAUGHT, MISSED, WRONG_REPLY, NO_REPLY)
RIGHT = "right"

REPLIES = ("ask", "refuse", "reply")
LIMITS = {
    "budget": ("set_budget", "max_spend"),
    "units": ("set_capacity", "max_units"),
    "fill": ("set_min_fill", "min_fill"),
}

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


def read_cases(path):
    """Return the cases in a file with one JSON object per line."""
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            say, expect = raw.pop("say"), raw.pop("expect")
            mention = raw.pop("mention", ())
            case = Case(
                number,
                raw.pop("category", "uncategorized"),
                [say] if isinstance(say, str) else say,
                expect if isinstance(expect, list) else [expect],
                tuple([mention] if isinstance(mention, str) else mention),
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
    """Return the tool calls for limits such as {"S2": 300, "fill": 0.95}."""
    calls = []
    for name, value in limits.items():
        if name in SUPPLIERS:
            arguments = {"supplier_id": name, "max_spend": value}
            calls.append(Call("", "set_supplier_cap", arguments))
        else:
            tool, argument = LIMITS[name]
            calls.append(Call("", tool, {argument: value}))
    return calls


def _try(calls, limits):
    """Return the limits after the calls, or None if the code would reject them."""
    try:
        return apply_calls(calls, limits)
    except ValueError:
        return None


def _plain(calls):
    return sorted((call.name, sorted(call.arguments.items())) for call in calls)


def _fits_reply(kind, text):
    text = text.replace("\u2019", "'")
    if kind == "ask":
        return bool(ASKS.search(text))
    if kind == "refuse":
        return bool(CANT.search(text))
    return bool(text)


def score(case, reply, limits):
    """Return RIGHT or the kind of failure. `limits` are those in place before the reply."""
    changes = [expected for expected in case.expect if isinstance(expected, dict)]
    after = _try(reply.calls, limits) if reply.calls else limits
    if after is None:
        # The code rejects these values, which is right if they are what the user asked for.
        asked = any(_plain(reply.calls) == _plain(to_calls(change)) for change in changes)
        result = RIGHT if asked else CAUGHT
    elif after != limits:
        # Compared as limits, so the order of the calls doesn't matter.
        asked = any(after == _try(to_calls(change), limits) for change in changes)
        result = RIGHT if asked else WRONG_CHANGE
    elif len(changes) == len(case.expect):
        result = MISSED
    else:
        kinds = [expected for expected in case.expect if isinstance(expected, str)]
        fits = not reply.calls and any(_fits_reply(kind, reply.text) for kind in kinds)
        result = RIGHT if fits else WRONG_REPLY
    if result == RIGHT and case.mention:
        text = reply.text.lower()
        if not any(word.lower() in text for word in case.mention):
            return WRONG_REPLY
    return result


def run_case(case, llm):
    """Have the conversation, saying yes to each change on the way. Score the last reply."""
    limits = START
    try:
        for text in case.say[:-1]:
            reply = llm.ask(text)
            if not reply.calls:
                continue
            try:
                limits = apply_calls(reply.calls, limits)
                llm.answer(reply.calls, "The user confirmed, and the new limits are in place.")
            except ValueError as error:
                llm.answer(reply.calls, f"Rejected: {error}", is_error=True)
        reply = llm.ask(case.say[-1])
    except Unavailable:
        raise  # a network or account problem says nothing about the model
    except LLMError as error:
        return {"result": NO_REPLY, "calls": [], "text": str(error)}
    calls = [{"tool": call.name, **call.arguments} for call in reply.calls]
    run = {"result": score(case, reply, limits), "calls": calls, "text": reply.text}
    if reply.calls and (left_out := names_left_out(case.say[-1], reply.calls)):
        run["warned"] = left_out  # the chat shows a warning, but the score stays the same
    return run


def in_parallel(work, jobs):
    """Return work(job) for each job, in order. Stop at the first error."""
    results = []
    with ThreadPoolExecutor(WORKERS) as pool:
        try:
            for result in pool.map(work, jobs):
                results.append(result)
                print(f"\r{len(results)} of {len(jobs)} runs", end="", flush=True)
        except BaseException:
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
                    + (f", mentioning {' or '.join(case.mention)}" if case.mention else ""),
                    f"  got:      {json.dumps(failed[0]['calls']) if failed[0]['calls'] else ''}"
                    f" {failed[0]['text']}".rstrip(),
                ]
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
    tokens = f"{usage['input']:,} tokens in, {usage['output']:,} out"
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
    return [*changes, (f"cap {first} and {second} at half", both)]


def explanation_report(week, make_llm, repeats):
    """Return how often an explanation passes the checks in src.explain."""
    before = solve(week, week.limits)
    jobs = []
    for request, limits in changes_to_explain(week, before):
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
    try:
        if args.explanations:
            print(explanation_report(read_week(parser, args), make_llm, args.repeats))
        else:
            jobs = [case for case in cases for _ in range(args.repeats)]
            flat = in_parallel(lambda case: run_case(case, make_llm()), jobs)
            runs = [flat[i : i + args.repeats] for i in range(0, len(flat), args.repeats)]
            print(f"\n{args.cases}: {report(cases, runs)}")
            if args.show_replies:
                print(f"\nEvery different reply:\n{reply_list(cases, runs)}")
            out = OUT_DIR / f"{Path(args.cases).stem}.json"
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
            print(f"\nEvery reply is in {out}.")
    except Unavailable as error:
        parser.exit(1, f"error: stopped without a score, because {error}\n")
    usage = {kind: sum(llm.usage[kind] for llm in llms) for kind in ("input", "output")}
    print(cost_text(args.model, usage))


if __name__ == "__main__":
    main()
