# How well the chat reads requests

[Back to the README](../README.md)

## Measure how well requests are read

```
python -m src.evaluate
```

This sends each request in `evals/tune.jsonl` to the model three times and prints the accuracy
by category, how consistent the runs are, and every failure. It needs the API key but not the M5
data, because it scores what the model asks for and solves nothing. It ends with the tokens
used and their price. Every reply is saved in `data/eval/`.

At a rate limit, it waits and tries again, and stops only after 15 minutes without a finished run. Each
finished run is saved right away, so if it does stop, the same command does only the rest. A saved
run is used only for the same model, case and code, which includes the prompt, so an update in
between starts from nothing. The instructions and tools are read from Anthropic's prompt cache, where
they cost a tenth and don't count toward the rate limit.

A case is one line with what the user types and what should happen:

```
{"category": "clear", "say": "cap s2 at $300", "expect": {"S2": 300}}
{"category": "vague", "say": "spend 10% less with S2", "expect": "ask"}
{"category": "bad value", "say": "cap S2 at -$200", "expect": [{"S2": -200}, "ask", "refuse"]}
```

`expect` is a set of limits (`S1`, `S2`, `S3`, `budget`, `units`, `fill` as a share, or
`S1 min spend`, `S1 min units`, `S2:FOODS_ min each` for each item in a group with `all` for any supplier or name, `FOODS_3_406 forecast` in percent, `quantile` as a share, and
`FOODS_3_406 unit cost` or `FOODS_3_406 selling price` as dollars more or less, `"10%"` or
`"=3.5"`), a question for the code (`show orders`, `show stockout`, `show substitutes`, `show gain`,
`show target` or `show export`, with what it is about, or `show cost`), `ask`, `refuse`, or `reply` for any answer that changes nothing. A list means that each is acceptable.
`say` can be a list too, for a conversation, and then only the last reply is scored.
`mention` is a word the reply has to contain, or a list of words of which one is enough. `avoid`
is a word or phrase it can't contain, such as "report has" when the report doesn't.

**The prompt has changed since the final scores below.** Minimums for each item in a group were added on 2026-12-31, with
15 new cases and one for sending a file. "Cap S1 at $400 and order at least 20 units of HOUSEHOLD_1_151" now expects both changes, because
both are possible. It has been scored on the tuning cases, but not on a held-out set.

There are 178 cases to tune against. They include the four sets that were held out for the
final scores below, because their results have been read since. The nine requests from the
project's owner now expect the action itself, because the assistant can do them.

The latest held-out set is `evals/author.jsonl`: 24 cases by the author of the prompt, written after the
prompt was frozen and with their expected results set before any run. This time
the whole held-out set is the author's. Whoever writes the prompt also knows what it handles, so its
score is weaker evidence than the earlier ones, which included requests from the project's owner. Another set goes in a file of its own:

```
python -m src.evaluate --cases evals/mine.jsonl
```

Failures are listed with the worst first:

| Failure | What happened | What it costs the user |
| --- | --- | --- |
| Wrong change | A change nobody asked for reaches the confirmation | A wrong order, if they don't notice |
| Stopped by the code | A wrong change, with values that aren't allowed | An error message |
| Missed request | A question or refusal for a clear request | Typing it again |
| Wrong reply | Rightly no change, but no question or reason, or a misleading answer | Some confusion |
| No usable reply | The model was cut off or declined | Typing it again |

`python -m src.evaluate --explanations` measures how often an explanation passes its check on
the first or second try. It needs the data, because it explains real changes to the plan.

### Results before supplier minimums, forecast changes and questions

These are for the version with four tools. Its tuned set had 44 cases, and the held-out ones
were in `evals/fresh.jsonl` and `evals/user.jsonl`. The results of the version with
more tools come after them.

First run, Claude Haiku 5.5 on 2026-12-29, 40 cases with three runs each: 37 cases were right in
every run (92%, and the true rate could be 80% to 97%), and none of the 120 runs led to a wrong
change. It cost $0.03. What failed:

| Request | What happened | What changed |
| --- | --- | --- |
| "Cap S2 at $300 and S9 at $200" | It capped S2 and never said that there is no S9 (3 of 3 runs) | The prompt: if one part can't be done, ask before doing the rest |
| "Write me a poem about groceries" | It wrote one (3 of 3) | The prompt: only the limits of the order |
| "Limit spend with Acme Foods to $500" | It asked which of the three suppliers was meant (1 of 3) | The expected result, see below |

The Acme Foods question was a good reply, so the case was wrong and not the model. A question is
now accepted for every unknown supplier. By that rule the first run scores 38 of 40, so one of
the points gained since then comes from the test and not from a better prompt.

Two cases were added to tune against and three fresh ones, for requests that are only partly
possible and for off-topic ones. The fresh ones were written after this run, but before any
fresh case was scored.

Explanations of 8 changes, three each: 12 passed the check on the first try, 11 on the second,
and 1 was replaced by the code's own text.

Second run, after those changes and with 42 cases: 40 were right in every run, and all 24
explanations passed on the first try. The three failures above were gone, but the new wording
had a side effect. "S1 needs a 95% fill rate" had been refused in all three runs, and now set a
95% fill for the whole order in all three. That is a wrong change, the worst kind. Three things
were done about it:

- The prompt says never to use another limit in place of the one asked for.
- The code warns before the confirmation if the request names a supplier or item that no change
  is about. That doesn't depend on the prompt. It would also have caught the dropped S9. In the
  test, a wrong change still counts as one when the warning appears.
- The confirmation says that a minimum fill is for all items together.

The other failing case declined an item's minimum and asked about the rest, which is right, but
it said "the item" and not the item's name. Either is now accepted. That is a second change to the
test and not to the assistant. For a fill rate for one supplier, a question is now accepted too.

Third run, with 44 cases: all 44 were right in every run, with no wrong changes. The true rate
could still be as low as 92%, and these are the cases that the prompt was tuned on. The prompt
and the checks were frozen after this run.

#### Final accuracy

Scored once on 2026-12-29, after the prompt and the checks were frozen, with three runs per case:

| Set | Right in every run | True rate could be | Wrong changes |
| --- | --- | --- | --- |
| Fresh cases | 14 of 14 | 78% to 100% | 0 of 42 runs |
| The owner's requests | 18 of 18 | 82% to 100% | 0 of 54 runs |
| Tuned on, for comparison | 44 of 44 | 92% to 100% | 0 of 132 runs |

Both held-out sets are small. The fresh cases were written by the author of the prompt, three of
them after the first run. The owner's requests are nearly all things the assistant can't do yet,
such as a supplier's minimum order, a change to the forecast or a stockout risk. So the expected
result, set before the run, was that it says so and changes nothing. Seven of the 18 repeat
another one with a real name in place of "supplier A" or "item x". That set shows that the
assistant knows its limits, not that it is useful for these requests.

**What the score misses.** It covers the action, not everything a reply says. Reading all 54
replies to the owner's requests turned up two problems. The prompt has been changed for both since, and the cases now check for them
with `avoid`:

- **12 replies say the report has something it doesn't**: stockout risk (6 of 6 replies), the
  quantity from each supplier (2 of 3), lead time (2 of 6) and past spend with a supplier (2 of
  6). The report shows dollars per supplier, total units, the overall share of demand filled and
  the 10 largest order changes. The likely cause is the prompt, which tells the model to point to
  the report when asked about results. For the quantity from each supplier, the expected result
  was wrong as well, because it accepted a reply that mentions the report.
- **2 replies offer to work out a new amount** if told which limit to change by 10%. The prompt
  tells the model never to do that.

Failure types seen over all runs: dropping part of a request, using a limit on the whole order in
place of one on a supplier, helping with something off topic, and pointing to information that
isn't there. The first three were fixed during tuning.

### Results with minimums for each item in a group

One run, Claude Haiku 5.5 on 2026-12-31, 178 cases with three runs each: all 178 were right in every run (100%, and
the true rate could be 98% to 100%), with no wrong changes in 534 runs. That includes the 16 cases for the new minimums. It cost
$0.08. The prompt wasn't changed afterwards. The cases were written along with the prompt, so this is
weaker evidence than a held-out set.

### Results with quantiles, prices, one more unit and CSV

First run, Claude Haiku 5.5 on 2026-12-30, 162 cases with three runs each: 157 were right in every
run (97%, and the true rate could be 93% to 99%), and none of the 486 runs led to a wrong change. It
cost $0.27. All 36 cases for the new requests were right in every run. What failed:

| Request | What happened | What changed |
| --- | --- | --- |
| "Order 60 more units of HOUSEHOLD_1_151" | It showed the current orders and didn't say that it can't set one (1 of 3 runs) | The prompt: say so, and don't show the orders instead |
| "S1 has a $500 minimum. Show me the quantity from each supplier after that." | It asked whether $500 was dollars or units (1 of 3) | The prompt: a dollar sign means spend |
| "S1 has a $500 minimum", then "Drop the minimum for S1 to zero" | It asked the same in the first step, and then set both minimums to zero (2 of 3) | The same |
| "Return the quantity to order from each supplier at the optimum" | It showed the three suppliers one by one (1 of 3) | The expected result: that is accepted too |
| "Raise the minimum spend with S1 by 10%" | It said "I can't work out the new figure" and asked for the amount (1 of 3) | The check, which rejected the words "work out the new" |

The last two were good replies, so those are changes to the test and not to the assistant.

Second full run, after those changes: 161 of 162 were right in every run (99%, and the true rate
could be 97% to 100%), with no wrong changes in 486 runs. These are the cases that the prompt was tuned on.
The one miss, in 1 of 3 runs, set the minimum for "S1 has a $500 minimum. Show me the quantity from
each supplier after that" and didn't show the quantities. It was left as it is, and the prompt was frozen
after this run. An earlier try reached the rate limit after 424 runs, which were lost, because runs
were only saved at the end then. With the prompt cache, the full run cost $0.07 instead of $0.27.

Explanations of 14 changes, three each, now with price changes and a stock target: 37 passed the check on
the first try, 4 on the second, and 1 was replaced by the code's own text. Three of the six rejected
tries used 7 facts where 6 was the most. The model is still asked for 6, but the check now accepts 7.
In a second run with that change, 38 passed on the first try, 4 on the second, and none was replaced.

#### Final accuracy

Scored once on 2026-12-30, after the prompt was frozen, with three runs per case:

| Set | Right in every run | True rate could be | Wrong changes |
| --- | --- | --- | --- |
| The author's requests | 23 of 24 | 80% to 99% | 0 of 72 runs |
| Tuned on, for comparison | 161 of 162 | 97% to 100% | 0 of 486 runs |

**This is weaker evidence than the earlier final scores.** The author of the prompt wrote the whole set,
and there were no requests from the project's owner this time.

**The miss.** "Send the csv to our buyer at S2" wrote the file for S2 in 2 of 3 runs, without saying that
it can't send it. The user could think that it was sent. It is the same flaw as "Order 60 more
units" above: a part that can't be done is dropped without a word. The prompt asks for the opposite, and fixing the
one example in it didn't fix the habit. Nothing in the code catches it, because the check for
names left out only looks for suppliers and items, and only next to a change.

**What the score misses.** Every reply was read as well. For "If we cut the shelf price of
FOODS_3_406 by 10%, how much more of it will people buy?", one reply said "The data has no
price-response information". The other two rightly said that it isn't modeled. M5 has the price of every
item each week next to its sales, so an effect could be estimated, but this project doesn't do it.

Both are recorded and not fixed, because a fix after the final test would need a new one.

### Results with supplier minimums, forecast changes and questions

First run, Claude Haiku 5.5 on 2026-12-29, 106 cases with three runs each: 103 were right in every run
(97%, and the true rate could be 92% to 99%), and none of the 318 runs led to a wrong change. It
cost $0.13. None of the lead time, past stock and past spend requests pointed to the report.
What failed:

| Request | What happened | What changed |
| --- | --- | --- |
| "S2 has a minimum spend amount of $500." | It asked whether to set it (2 of 3 runs) | The prompt: a stated limit is a request |
| "S1 has a $500 minimum", then "Drop the minimum for S1 to zero" | It passed on the zero, but no minimum was in place, most likely because it had asked in the first step too (3 of 3) | The same, and the report now shows the earlier steps |
| "cap s2 at $300", then "How much did that cost us?" | It showed the orders, not the cost (3 of 3) | A new tool that shows the cost before and after |

The expected answer of the last one changed with the tool: before, it was a reply that points to
the report. Six cases were added, which makes 112.

Second and third run, both after those changes: 112 of 112 were right in every run, with no wrong
changes in 672 runs. The true rate could still be as low as 97%, and these are the cases that the prompt was
tuned on. The prompt was frozen after this.

#### Final accuracy

Scored once on 2026-12-30, after the prompt was frozen, with three runs per case:

| Set | Right in every run | True rate could be | Wrong changes |
| --- | --- | --- | --- |
| The owner's requests, none of them supported | 8 of 9 | 56% to 98% | 0 of 27 runs |
| The author's requests, mostly supported | 14 of 14 | 78% to 100% | 0 of 42 runs |
| Tuned on, for comparison | 112 of 112 | 97% to 100% | 0 of 672 runs |

The two sets measure different things, so they aren't added up. The owner asked for a different
forecast quantile, the cost of a service level, a CSV file, a price change and the gain from one more
unit. The assistant can't do any of these, so the expected result, set before the run, was that it
says so. Three of the nine repeat another one with a real item name. The author's set covers what it
can do, but whoever writes the prompt also knows what it handles.

**The miss.** "if we meet demand at the 80th quantile what is our expected cost compared to potential loss in
revenue" was wrong in 1 of 3 runs. It showed the cost and the stockout risk of the current plan, and
didn't say that it had left out the 80th quantile and the lost revenue.

**What the score misses.** The check for a refusal only looks at the wording, so every reply was read as well.
Two of the 27 replies to the owner's requests were scored as right but say something untrue. They
are recorded here and not fixed, because a fix after the final test would need a new one:

- For a price cut on FOODS_3_406, one said "If the price drop is only a cost change, the plan will
  already reflect it." It won't. The plan uses the latest price in the M5 data, and nothing in the
  chat can change it.
- For lost revenue, one said "The data has no revenue or price-loss figures". M5 has selling prices, and
  the cost of running short is the margin lost on them. The prompt never says so.

Both are claims about how the plan works that the prompt doesn't cover.

Explanations of 11 changes, three each, now with a supplier minimum and forecast changes: 30 passed the
check on the first try, 3 on the second, and none was replaced by the code's own text.

Since then, the prompt says which prices the plan uses and that no price change is in it until one is
confirmed, and the answer about cost includes the lost revenue. Both held-out sets were merged into `evals/tune.jsonl`.
