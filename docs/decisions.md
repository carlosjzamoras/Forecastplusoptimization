# All design decisions

[Back to the README](../README.md)

The [README](../README.md) has the ones that matter most.

- **Items are chosen without looking at the last 8 weeks**, which are kept for the
  backtest. An item qualifies if it has been on sale for at least a year and sold
  in the last four training weeks.
- **The 100 items are a random sample by department, not the top sellers.** Slow
  sellers are the hard part of inventory planning, and choosing only fast ones
  would make the results look better than they are.
- **Days before an item's first price are dropped.** The item wasn't on sale yet,
  so those zeros aren't demand.
- **The backtest copies real use.** Each forecast uses only sales up to its date,
  including the past errors, and the 8 target weeks don't overlap. Eight weeks is a
  short test, so small differences in score may be noise.
- **The baseline has a range, not just an average.** Ordering needs to know how high
  sales could go. Comparing the model with a bare average would make it look better
  than it is.
- **Pinball loss is in units, so fast sellers dominate the average.** Scores are also
  shown by department for that reason.
- **Coverage runs high for slow sellers.** When an item often sells nothing, a forecast
  of zero already covers most weeks, so coverage above the target isn't always an error.
- **One model covers all items.** Each item has only about 270 weeks of history, so
  LightGBM learns from all of them together, with the item and department as features.
- **The model is retrained for each forecast date**, using only weeks that had finished by
  then. Tests change all later sales and prices and check that nothing moves.
- **Calendar features do look ahead.** The month, events and SNAP days of the target week
  are known in advance, so using them isn't a leak. The price is the latest known one.
- **Settings are chosen before the holdout is scored.** Picking the best of six on the
  holdout itself would make the model look better than it is.
- **Three of the six candidates predict sales relative to the item's recent average.**
  This lets fast and slow sellers share patterns. Rows are weighted so that the loss is
  still counted in units.
- **The quantiles are sorted after prediction.** Each is a separate model, so without this
  the 0.8 forecast could come out above the 0.95 one.
- **The cost assumptions set the service level.** Stocking one more unit pays off until the
  chance of not running short reaches `short_cost / (short_cost + hold_cost)`. With the
  default costs that is 73%. A holding cost of 5% a week instead of 25% makes it 93%.
- **Demand has 20 scenarios, not just the three forecasts.** With only q50, q80 and q95 as
  scenarios, the best order at the default costs is exactly q80 for every item, and weeks
  with sales below the median are never considered. A curve through the quantiles fixes both.
- **The curve assumes the square root of demand is normally distributed.** That gives the long
  upper end that sales counts have, with no extra settings to tune. The spread below the
  median mirrors the one above it, also in square roots. Above q95, the largest scenario is
  the measured tail. The curve can only be as good as the forecasts it passes through: if they
  are too low, so is the planned cost.
- **The two corrections do different jobs.** With no limits, the order depends on one scenario.
  At 25% holding that is the 15th of 20, below q80, so neither correction changes the orders.
  At 5% it is the 19th, just below q95, so the calibrated forecast does change them. The tail
  is the 20th, so it only makes the expected shortage more realistic. With limits, the tail
  can only swap one order for another that the plan rates as equally good.
- **Calibration assumes the coming weeks resemble the past year.** The 95% holds on average
  over all items and weeks, not for each item or department, so coverage is also printed by
  department.
- **The holdout is no longer untouched.** Calibration was added because of what the holdout
  showed. Its settings come only from earlier weeks, but the same 8 weeks can't be a fully
  independent test of it. The 16 weeks used to choose the unit are not one either.
- **Purchase cost is in the budget, not in the objective.** A leftover unit can still be sold
  the week after, so buying it isn't a loss. Holding it is.
- **Each week is optimized on its own.** The model doesn't plan ahead for a week when limits
  will be tight, so it may miss savings from ordering early.
- **Limits are a share of average sales, not of the unlimited order.** The roadmap set them at
  80% of what an unlimited solve uses. In the first week that order is small, because there is
  stock to use up, so 80% of it would fall well short of a normal week of sales.
- **With one cost share for all items, a budget alone doesn't favor any item.** Each item
  earns the same margin per dollar spent. The capacity limit does, because an expensive item
  earns more per unit.
- **The reorder rule gets a fair chance.** It uses the same costs to set its safety stock, and
  when a limit cuts its orders, the room lost to rounding is handed back.
- **Shortages are understated.** M5 records sales, not demand, so sales missed because the
  shelf was empty are invisible.
- **The solver decides and the LLM only translates.** HiGHS proves that its order is the
  cheapest one within the limits. An LLM can't, and might break a limit without noticing. So
  the model never picks a quantity or writes a number in the results. The worst it can do is misread a
  request, and the confirmation step is there to catch that.
- **The model names a fact and the code writes it.** Checking the model's own numbers against
  a list would accept a real number in the wrong place, such as S1's spend given as S2's. A
  fact is a clause with its subject, verb and figures, so none of them can be mixed up.
- **Facts are whole clauses because the first version read badly.** They used to be only the
  figures, "from $684.28 to $300.00 (-$384.28)", and the model wrote the words around them. Its
  first live text said "S2 spend drops to from $684.28 to $300.00". Every number was right, so
  the check passed, and the tests used made-up replies that happened to fit. Those live phrases
  are now test cases.
- **The model can't add a claim of its own.** A later explanation passed the check with "Orders
  move to S3 while spend with S3 falls from $368.02 to $364.87". The figures were right, but the
  first half was the model's own and contradicted the second. So the only words it may now write
  are joining words. What the code still can't check is whether "because" really holds between
  two facts.
- **What holds the plan back comes from shadow prices.** A shadow price is how much the planned
  cost falls when a limit is loosened a little, and zero means the limit doesn't matter.
  Comparing what is used with the limit would need a cutoff for "nearly used up". Plans in whole
  units have no shadow prices, so they come from the same model with fractions of a unit allowed.
  They are approximate, and tests compare them with solving again under a looser limit.
- **A minimum fill gives up a little precision.** Finding the exact lowest cost with one can take
  minutes, so when it changes the plan, HiGHS stops within 0.5% of the lowest cost and the report
  says how close it got. Without one, the plan is still the exact lowest cost.
- **The minimum fill covers all items together, not each one.** The solver can still let one item
  run short if others make up for it.
- **A supplier minimum is a hard floor, not a choice.** Many real contracts let a buyer skip an
  order or pay a penalty for a small one. Here the owner of the project asked for the simple case: the
  minimum is met and the overstock is reported. A penalty would add one yes-or-no variable per
  supplier: order at least the minimum, or pay. That is the natural next step.
- **The code asks before it goes over a limit.** A minimum can clash with the budget. Refusing
  hides how close it was, and relaxing the budget silently spends money nobody approved. So a
  second model, with the caps allowed to stretch, finds the least overrun, and the user decides.
- **The least overrun isn't the best plan.** It answers "what does it take", so it ignores
  shortages. Accepting it can leave other suppliers with nothing, and the question says so.
- **A forecast change is the planner's, not the model's.** It is kept apart from the forecast,
  so it can be replaced or undone, and the report always lists it.
- **Answers about the plan skip the LLM.** It picks the question and the item, and the code
  writes the answer. That rules out a wrong figure, but the LLM can't discuss the result either.
- **Values are checked in code, not in the prompt.** The API holds arguments to the schema,
  so an unknown supplier can't come back. A schema can't rule out a negative amount, so the
  code checks everything again. If one part of a request is invalid, none of it is applied.
- **The model may suggest a figure, but can't act on it.** For "10% less with S2" it has to ask
  before it calls a tool. In the first live try, with a $300 cap in place, it asked whether to
  use $270. That arithmetic is the model's own and isn't checked, but it takes a yes to the
  question and another to the confirmation, which shows the old and new limits.
- **A wrong change counts as worse than a needless question.** A question costs a few seconds. A
  change that looks right but isn't can be confirmed by mistake, so those are counted on their
  own and not hidden in one accuracy figure.
- **The score comes from code, not from another model.** Changes are compared as exact limits.
  Whether a reply asks a question or refuses is a loose check on its words, so that part can be
  fooled. The replies that fail are printed and all of them are saved, so they can be read.
- **Each case runs three times.** The same request can get a different reply, so a case only
  counts as passed if every run is right. The runs of one case aren't independent, so the range
  given for the true rate is based on the number of cases.
- **The set is small, and its author also wrote the prompt.** Three cases (`2k`, `95%` and
  `10% less`) repeat examples from the prompt, so they only show that it is followed.
- **Impossible requests are only scored on the change.** The model can't know that a fill of 99%
  won't fit the budget. The solver finds that out, and other tests cover it.
- **A limit that doesn't matter changes nothing.** Several orders can be equally cheap, and the
  solver could return a different one each time. The current orders are kept unless a new one
  is cheaper or they break the new limit.
- **Planned costs are shown as estimates**, because they ran 5% to 10% above the real ones on
  the holdout.
- **The public demo is the same app with made-up data.** A separate, simpler demo would show something
  other than the project. The page says that the data is invented and gives the real results as text.
- **The demo's daily limit is only in memory.** Keeping the count would take a database. Each restart
  gives visitors at most another day's worth of messages, and the spend limit on the key still holds.
