# The chat: changes, questions and explanations

[Back to the README](../README.md)

## Change the limits in plain English

```
python -m src.agent
```

Type a change such as `cap S2 at $300`. The steps are always the same:

1. Claude turns the sentence into a tool call, or asks a question if something is missing.
2. The code checks the values and shows the change next to what the current plan uses.
3. Nothing is solved until you type `y`.
4. HiGHS solves again with the new limit, and the code prints what changed.
5. Claude explains the change in a few sentences, and the code fills in every figure.

Confirmed changes add up. `reset` goes back to the original limits and `quit` ends the chat.
What it can change:

| | For example |
| --- | --- |
| The most to spend with one supplier | `cap S2 at $300` |
| The total budget or total units | `keep the order under 900 units` |
| The share of demand to cover | `fill at least 80% of demand` |
| The least to order from one supplier, in dollars or units | `S1 has a minimum spend of $500` |
| The least to order of each item, for a supplier, the start of a name, or both | `at least 10 units of each S2 item that starts with FOODS_` |
| The forecast of one item, by a percentage | `we expect 15% less demand for FOODS_3_406` |
| The quantile of demand to stock every item for | `change the forecast to the 90th quantile` |
| What one item costs to buy or sells for | `the unit price of FOODS_3_406 has increased by $2` |

What it can answer about the current plan, without a confirmation because nothing changes:

| | For example |
| --- | --- |
| Units and dollars to order | `how much do we order from each supplier?` |
| Stockout risk | `what is the stockout risk for FOODS_3_711?` |
| Planned cost and spend, before and after | `how much did that cost us?` |
| Possible substitutes | `S1 is a supply risk, suggest substitutes` |
| Cost against lost revenue at a quantile | `if we meet demand at the 80th quantile, what does it cost against the revenue we lose?` |
| What one more unit is worth | `how much is there to gain from one more unit of FOODS_3_406?` |
| A CSV file of the orders | `export the order for S1 to a csv` |

`src/answers.py` computes these answers and Claude never sees them. One message can hold changes
and questions, and the questions are then answered for the new plan. Lead times, past stock,
past orders and product names aren't in M5, so the chat says that it doesn't have them. The before-and-after report is computed
by the code, not written by the model.

### How the explanation is checked

`src/explain.py` turns the two plans into a list of named facts: the change in planned cost, in
demand filled and in spend with each supplier, the largest order changes, and the limits that
hold the plan back. Each fact is a whole clause, such as "spend with S2 falls from $684.28 to
$300.00". Claude picks the ones that matter and joins them by name:

```
{planned_cost} because {shortage_cost}. {spend_S2}, while {spend_S1}. {limits_that_matter}.
```

The model may only write names, commas, periods and joining words such as "because" and "while".
The code rejects anything else, a name that isn't on the list, or more than seven facts. Claude then gets one more try. If that fails too, the code shows a short explanation of
its own, built from the same facts, and says so.

### Supplier minimums

A minimum is always met, even when it is more than anyone is expected to buy. The report then
gives the overstock from that supplier in units and in dollars at cost:

- **Overstock** is what is ordered beyond expected demand. Stock on hand covers demand first, and
  what is left of it isn't counted, so the overstock is never more than the order.
- **What the minimum causes** is the difference with the best plan that has no supplier
  minimums. A plan without one has some overstock too, because it allows for weeks when demand is
  above average.

The report also says how much the minimums add to planned cost, against that same plan and with
the same forecast. The change from the previous plan would mix that with any forecast change.

A minimum may not fit in the budget, the unit limit or that supplier's own cap. The code then
works out the smallest overrun that makes it fit and shows it, such as "$200.60 over the total
budget". Nothing changes until you choose: `over` accepts the overrun, `without` leaves the
minimum out, and Enter keeps the current plan. If you accept, every later report says by how much the
order is over. An overrun that has to grow is asked about again.

The plan doesn't spread overstock over items. Holding cost is the same share of unit cost for
every item, so once an item is stocked for the highest demand scenario, a dollar more of it costs
the same as a dollar more of any other. Where the overstock beyond that point lands is therefore an
arbitrary choice between equally cheap plans. In one run, an item with no order got 126 units. A limit per item, or a holding cost that rises
with the amount, would spread it.

The smallest overrun leaves no money for the suppliers without a minimum. To keep ordering from them,
raise the budget by more. If several limits are exceeded, the model minimizes the sum of
the overruns, each as a share of its limit, because dollars and units can't be added.

Real M5 data, the week from 2016-05-15, budget $1,499.40:

| S1 minimum | Planned cost | Added by the minimum | Overstock from S1 | Demand filled |
| --- | --- | --- | --- | --- |
| none | $362.61 | | not shown | 75.4% |
| $1,200 | $815.70 | $453.09 | 345 units, $645.95 | 48.4% |
| $1,700, $200.60 over budget | $1,128.70 | $766.09 | 632 units, $1,145.95 | 32.2% |

Both minimums take money from S2 and S3, so the plan has too much of S1's items and runs short of the rest.

### Minimums for each item in a group

`Minimum of all S2 items to 10 units where the item starts with FOODS_` means at least 10 units of each
matching item, not 10 in total. The group can be a supplier's items, the items whose name starts a
certain way, both, or a single item by its whole ID. The confirmation names the group and how many items
are in it, so a group that is too wide shows before anything is solved.

- It is a minimum on the order. Stock on hand doesn't count toward it.
- It is handled like a supplier minimum: always met, with the overstock and the added cost in the report. If
  it doesn't fit, the chat shows the smallest overrun and asks.
- An item in several groups gets the highest of their minimums. A new minimum for the same group replaces
  the old one.
- 0 removes the minimum of that group and of any narrower one inside it.

Real M5 data, the week from 2016-05-15, with at least 10 units of each S2 item starting with FOODS (17 items):

| | Before | After |
| --- | --- | --- |
| Planned cost | $362.61 | $405.03 |
| Units from S2 | 449 | 495 |
| Spend with S2 | $684.28 | $755.61 |
| Demand filled | 75.4% | 73.3% |

It fits in the budget, which was already used up, so S1 and S3 get less. The minimum causes 47 units of overstock, worth
$86.41 at cost.

There is no maximum for an item, no total for part of a supplier's items, and no minimum in dollars for each item.

### Forecast changes

A change is a percentage of the model's own forecast for one item, and moves its whole range. A
second change to the same item replaces the first. The confirmation shows expected demand before and
after. The report also gives what the current orders would cost under the new forecast, because
the planned cost changes for two reasons: demand is different, and so are the orders.

### Stock for a quantile

`change the forecast to the 90th quantile` sets a stock target: for every item, the stock plus the
order has to cover the 90th quantile of its own demand. The model forecasts the 80th and 95th, and
the 90th is read off the demand curve between them. The highest target allowed is the 99th. Above
the 95th, the curve depends on one measured number, the average of the weeks beyond it.

The target is handled like a supplier minimum. It is always met, so if it doesn't fit in the budget, the
unit limit or a cap, the chat shows the smallest overrun and asks. It is a floor: where a larger order is
worth it anyway, the plan keeps it. It isn't the same as a minimum fill, which is the share of
demand covered over all items together and lets some items run short.

Asking what a quantile would cost changes nothing. The answer puts the current plan next to one that
meets the target, with the spend, the cost of leftover stock, lost sales in units, the revenue lost
and the margin in it. The margin is the part to compare with the cost of leftover stock. The rest of the lost
revenue is what the missing units would have cost to buy.

Real M5 data, the week from 2016-05-15, budget $1,499.40 and 963 units:

| | Current plan | 80th quantile | 90th quantile |
| --- | --- | --- | --- |
| Units | 962 | 1,512 | 1,838 |
| Spend | $1,499.40 | $2,321.28 | $2,830.14 |
| Over the budget by | | $821.88 | $1,330.74 |
| Planned cost | $362.61 | $281.89 | $341.83 |
| Demand filled | 75.4% | 92.6% | 96.2% |

At the 80th quantile, lost revenue falls from $787.13 to $266.74. The margin in it falls by $208.13,
and leftover stock costs $127.41 more, so planned cost falls by $80.72. The 90th costs more
than the 80th, because the extra stock costs more to hold than the margin it saves.

### Price changes

A change is in dollars, in percent or a new price, and starts from the price in the data. A second
change to the same price replaces the first. "Unit price" is read as what the supplier charges,
unless the request says that it is the selling price. The confirmation shows which one it is.

- **The two prices are independent.** A higher unit cost lowers the margin and raises the holding
  cost, which is a share of it. The selling price stays. Expected demand doesn't react to a new
  selling price, because the solver has no estimate of how much it would.
- **An item can cost more than it sells for.** Every unit then adds its loss to planned cost, so it
  is only ordered if a minimum or a stock target requires it.
- **Compare prices by expected profit, not planned cost.** Planned cost can fall when a supplier
  raises a price, because the margin lost on a missed sale is smaller. The report therefore adds the
  expected profit before and after: the margin on expected sales, minus the cost of leftover stock.

On the real data, a $2 higher unit cost for FOODS_3_406 takes it from $0.48 to $2.48 while it sells
for $0.80, so its order goes from 78 to 0. Planned cost falls from $362.61 to $346.76 and expected
profit falls from $949.78 to $938.38. A $2 cut is refused, because the item costs less than that.
With a $0.20 cut, its order goes from 78 to 90 and expected profit rises to $970.53.

### One more unit

For one item, the answer shows how planned cost changes with a slightly smaller or larger order. If
the budget is used up, one more unit has to replace something else, so the problem is solved
again with that unit forced in, and the answer says which orders it changes. In the best plan, that never
lowers planned cost. A shadow price would be quicker, but it is for fractions of a unit.

On the real data, one more unit of FOODS_3_406 is worth $0.17 on its own. Fitting it into the
limits changes 12 other orders, and planned cost then rises by $0.01.

Without an item, it lists where one more unit is worth the most if there were room for it. With a
minimum fill in place, what the unit would replace isn't worked out, because that can take minutes.

### Export to CSV

The file goes to `data/exports/`, with one row per item: the week, item, supplier, units, unit cost
and spend. Items without an order are left out unless they are named. An earlier file is never
replaced; the new one gets a number.

### Stockout risk and substitutes

The risk is the chance that the week's demand is higher than the stock plus the order. It is read
off the same demand curve that the solver uses. The backtest checks that curve at 50%, 80% and
95%, not at every point, and the risk of a single item is less certain than the average.

Substitutes are items from another supplier in the same department with a price within 25%. M5
has no product names, so nobody has checked that shoppers would accept them, and every answer says so.

### When a request can't be met

Apart from a minimum order or a stock target, only a minimum fill can be impossible, because ordering nothing
meets every cap. The code then says
so, gives the highest fill that the other limits allow, names them, and keeps the current plan. With a
minimum fill in place, a new cap can be impossible too.

This needs an Anthropic API key. Create one at https://platform.claude.com/settings/keys, and
set a monthly spend limit there too. Then, in the terminal you will use (zsh, the default on
a Mac), run this line on its own:

```
read -s "ANTHROPIC_API_KEY?Key: " && export ANTHROPIC_API_KEY
```

At `Key:`, paste the key and press Enter. It isn't shown, saved to a file or added to the
command history. Don't paste another command along with that line, because the terminal would
take it as the key. The key lasts until you close the terminal.

The default model is Claude Haiku 5.5. `--model claude-sonnet-5-6` tries a larger one. Only
`src/llm.py` knows about Anthropic, so another provider means replacing that one file.

### Without a key

`src.plan` runs the same solver with the limits given as options:

```
python -m src.plan
python -m src.plan --cap S2=300 --budget 1200
python -m src.plan --min-fill 0.8
python -m src.plan --min-spend S1=500 --min-units S2=50 --forecast FOODS_3_406=-15
python -m src.plan --min-each S2:FOODS=10 --min-each HOBBIES=5
python -m src.answers orders S1
python -m src.answers stockout FOODS_3_711
python -m src.answers substitutes S1
python -m src.plan --quantile 0.9
python -m src.plan --unit-cost FOODS_3_406=0.5
python -m src.answers target 0.8
python -m src.answers gain FOODS_3_406
python -m src.answers export S1
```

If a minimum or the quantile doesn't fit, `src.plan` shows the smallest overrun and stops. `--go-over` accepts it.

The first command shows the current plan, including the spend with each supplier. Look there
for a cap that makes a difference: the budget for the whole order is about $1,500.

### Results

Real M5 data, the order for the week from 2016-05-15, with spend at S2 capped at $300:

| | Before | After | Change |
| --- | --- | --- | --- |
| Spend with S1 | $447.10 | $650.76 | +$203.66 |
| Spend with S2 | $684.28 | $300.00 | -$384.28 |
| Spend with S3 | $368.02 | $548.59 | +$180.57 |
| Total spend, limit $1,499.40 | $1,499.40 | $1,499.35 | -$0.05 |
| Total units, limit 963 | 962 | 962 | 0 |
| Planned cost (an estimate) | $362.61 | $506.58 | +$143.97 |

The budget was already used up, so the money taken from S2 moves to S1 and S3, and 91 of
100 orders change. Planned cost is the expected shortage and holding cost, not the spend. It
rises by 40% because S2's items run short more often, and the extra units from the other
suppliers are worth less. This run used the cap as an option, without the LLM.

For the same change made in the chat, Claude Haiku 5.5 joined six facts into this explanation:

> Planned cost rises from an estimated $362.61 to $506.58 as the cost of running short rises
> from an estimated $314.82 to $419.51. The S2 order for FOODS_3_406 falls from 78 to 9 units,
> and the S3 order for FOODS_3_711 rises from 22 to 56 units. The total budget and the S2 cap
> hold the plan back, since an extra dollar for S2 would lower planned cost by about $0.64.

Every clause with a figure comes from the solver. The joining words are Claude's, and the last
"since" explains only the S2 half of its sentence, which is the kind of slip the code can't catch.

## The week being planned

By default it is the last forecast date (`--date` picks another). The optimizer is replayed up
to that date with the 80% limits, so the stock is what its own earlier orders left over.
