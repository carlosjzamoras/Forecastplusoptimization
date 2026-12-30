# Forecast-plus-optimize

Forecasts retail demand on the public M5 data, then solves for the best weekly
order quantities. So far the repo contains the data step, the baseline forecast, the
LightGBM model, the order optimizer, a chat that changes its limits and answers questions
about the order in plain English, and a test of how often the chat reads a request correctly.

## Setup

Needs Python 3.12 or 3.13. On macOS 11, use 3.12, because PyArrow has no 3.13
build for it. The install then picks PyArrow 16.0.0, the last version that works there.

```
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On a Mac, check that LightGBM loads:

```
python -c "import lightgbm; print(lightgbm.__version__)"
```

If that fails with `Library not loaded: @rpath/libomp.dylib`, LightGBM can't find the
OpenMP library, which its Mac build doesn't include. Scikit-learn, installed alongside
MLflow, does include a copy. On an Intel Mac, link it to a folder LightGBM searches. Run
this from the repo folder; it asks for your Mac password:

```
sudo mkdir -p /usr/local/opt/libomp/lib
sudo ln -s "$(python -c 'import sklearn; print(sklearn.__path__[0])')/.dylibs/libomp.dylib" /usr/local/opt/libomp/lib/libomp.dylib
```

If you use Homebrew on a macOS version it supports, `brew install libomp` also works.

Download these files from the
[M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
and put them in `data/raw/`:

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

If they are already in another folder, leave them there and pass that folder to the
build with `--raw-dir`. `data/` is git-ignored, so the M5 files stay on your machine.

## Build the clean data

```
python -m src.data
```

Or, with the CSVs in another folder:

```
python -m src.data --raw-dir ~/Downloads/m5-forecasting-accuracy
```

This writes `data/clean.parquet` for store CA_1 and 100 items, with one row per
item per day. The main columns are `item_id`, `date`, `units` and `sell_price`,
followed by department, calendar, event and SNAP columns. The build stops with an
error if it finds duplicates, date gaps, negative sales or missing prices.

Run `python -m src.data --help` to change the store, item count, holdout or seed.

## Score the baseline

```
python -m src.baseline
```

This forecasts each item's sales for the next 7 days, from 8 weekly dates that cover
the last 56 days of data. It prints the scores and writes every forecast to
`data/baseline_backtest.parquet`. Two baselines are scored:

- **average only**: the item's average week over the last four weeks, used for every
  quantile.
- **average + past errors**: the same average, shifted by how far off it was for that
  item over the previous 52 weeks. This is the one the model has to beat.

Two measures are reported at the 0.5, 0.8 and 0.95 quantiles:

- **Pinball loss** is the average miss in units, weighted by direction. At 0.95, being
  one unit short costs 19 times as much as being one unit over. Lower is better.
- **Coverage** is how often actual sales were at or below the forecast. It should be
  close to the quantile, so about 95% at 0.95.

### Baseline scores

M5 store CA_1, 100 items, 8 forecast dates from 2016-03-27 to 2016-05-15. Items sold
12.83 units a week on average, and 12% of item-weeks had no sales.

| | Average only | Average + past errors |
| --- | --- | --- |
| Pinball loss, 0.5 | 2.209 | 2.248 |
| Pinball loss, 0.8 | 2.325 | 1.780 |
| Pinball loss, 0.95 | 2.383 | 0.791 |
| **Pinball loss, mean** | **2.306** | **1.606** |
| Coverage, 0.5 | 0.550 | 0.515 |
| Coverage, 0.8 | 0.550 | 0.792 |
| Coverage, 0.95 | 0.550 | 0.932 |

Adding the range cuts mean pinball loss by 30%. It doesn't help at the 0.5 quantile,
where the plain average is slightly better. By department, for average + past errors:

| Department | Units per week | Mean pinball loss | Coverage, 0.95 |
| --- | --- | --- | --- |
| FOODS_1 | 14.964 | 2.583 | 0.929 |
| FOODS_2 | 7.952 | 1.002 | 0.952 |
| FOODS_3 | 24.639 | 2.558 | 0.954 |
| HOBBIES_1 | 11.223 | 1.677 | 0.938 |
| HOBBIES_2 | 2.550 | 0.558 | 0.925 |
| HOUSEHOLD_1 | 11.090 | 1.465 | 0.903 |
| HOUSEHOLD_2 | 2.508 | 0.490 | 0.914 |

## Train and score the model

```
python -m src.forecast
```

This takes several minutes. It trains LightGBM at the 0.5, 0.8 and 0.95 quantiles and compares it with the
baseline on the same 8 holdout weeks. It works in three stages:

1. Six combinations of settings are scored on the 16 weeks before the holdout, and the
   one with the lowest mean pinball loss is chosen.
2. The chosen settings are scored once on the holdout.
3. The 0.95 forecast is [calibrated](#calibrate-the-high-forecasts) on the model's past errors.

It prints the comparison overall, by department and by week, and says where the model is
no better than the baseline. It writes the forecasts to `data/forecasts.parquet`, the
models for the last forecast date to `models/`, and logs all six candidates to MLflow.
To browse the runs:

```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

then open http://127.0.0.1:5000.

### Model scores

The model beats the baseline on the holdout, with a mean pinball loss 6.1% lower. It uses
the same items and weeks as the baseline scores above.

| | Average + past errors | LightGBM | Change |
| --- | --- | --- | --- |
| Pinball loss, 0.5 | 2.248 | 2.085 | -7.3% |
| Pinball loss, 0.8 | 1.780 | 1.664 | -6.5% |
| Pinball loss, 0.95 | 0.791 | 0.775 | -2.0% |
| **Pinball loss, mean** | **1.606** | **1.508** | **-6.1%** |
| Coverage, 0.5 | 0.515 | 0.522 | |
| Coverage, 0.8 | 0.792 | 0.797 | |
| Coverage, 0.95 | 0.932 | 0.924 | |

| Department | Baseline loss | Model loss | Change |
| --- | --- | --- | --- |
| FOODS_1 | 2.583 | 2.378 | -7.9% |
| FOODS_2 | 1.002 | 0.969 | -3.3% |
| FOODS_3 | 2.558 | 2.299 | -10.1% |
| HOBBIES_1 | 1.677 | 1.710 | +1.9% |
| HOBBIES_2 | 0.558 | 0.631 | +13.1% |
| HOUSEHOLD_1 | 1.465 | 1.370 | -6.5% |
| HOUSEHOLD_2 | 0.490 | 0.484 | -1.3% |

Where it falls short:

- **Hobbies:** it is worse than the baseline in both departments. HOBBIES_2 looks bad in
  percent, but its items sell about 2.5 units a week, so the gap is 0.07 units.
- **The 0.95 quantile:** the gain is small, and sales exceeded the forecast in 7.6% of
  item-weeks instead of 5%. Orders based on it would run short a bit more often than
  planned.
- **Consistency:** it wins in 6 of 8 weeks and for 58 of 100 items, so the gain is an
  average, not something every item sees.

The chosen settings were the roadmap's starting ones: 300 trees, learning rate 0.05,
31 leaves. They scored 1.576 on the tuning weeks, against 1.579 for the runner-up, so
tuning made little difference.

These scores are for the model before calibration.

### Calibrate the high forecasts

Sales went above the 0.95 forecast in 7.6% of item-weeks instead of 5%, and the order model
treated a spike much above it as impossible. `src/calibrate.py` corrects both with the
model's own past errors, as part of `python -m src.forecast`:

1. The chosen model forecasts each of the 52 weeks before the holdout, trained only on
   earlier weeks. How far sales landed from its 0.95 forecast is a past error.
2. **The 0.95 forecast is shifted** so that 95% of those past weeks would have been covered.
   This is split conformal calibration. Each holdout date uses only errors from weeks that
   had finished by then.
3. **The tail is measured**: how big sales were, on average, in the past weeks that still went
   above the shifted forecast. The order model uses this as its largest demand scenario.

One shift is shared by all items, so it needs a unit that suits both fast and slow sellers.
Three are compared on the 16 weeks before the holdout: plain units, the square root of the
forecast, and the forecast's own range. The one with the lowest 0.95 pinball loss is used.

The run prints coverage and loss before and after, and how many units per item and week the
order model planned for above the 0.95 forecast against how many there were. In
`data/forecasts.parquet`, `q95` and `tail` are the calibrated values. The 0.5 and 0.8 forecasts
don't change. `data/past_forecasts.parquet` has the same columns for the 39 weeks before the
holdout, each calibrated on the weeks before it, so that later steps can be judged there.

Real M5 data, the same 100 items. The square root of the forecast was chosen, at a loss of
0.812 against 0.814 and 0.818 for the other two:

| | 16 earlier weeks, before | After | 8 holdout weeks, before | After |
| --- | --- | --- | --- | --- |
| Coverage, 0.95 | 0.926 | 0.958 | 0.924 | 0.950 |
| Pinball loss, 0.95 | 0.825 | 0.812 | 0.775 | 0.755 |
| Units above the forecast, planned | 0.040 | 0.279 | 0.042 | 0.283 |
| Units above the forecast, actual | 0.390 | 0.305 | 0.338 | 0.250 |

The last two rows are per item and week. Before, the order model planned for about an eighth
of the units that sold above the forecast. Now it plans for about the right number: slightly
too few in the earlier weeks and slightly too many in the holdout. Holdout coverage rose in
every department. The lowest are HOBBIES_2 at 0.900 and HOUSEHOLD_1 at 0.931.

## Optimize the orders

```
python -m src.simulate
```

This reads `data/clean.parquet` and `data/forecasts.parquet`, so run the steps above first.
It replays the 8 holdout weeks. Each way of ordering starts with the same stock, places one
order a week, and carries its own leftovers into the next week:

- **reorder rule**: order up to the four-week average plus safety stock, which is based on
  how much the item's weekly sales varied over the last year. It doesn't use the model.
- **forecast only**: order up to the level the LightGBM forecast says is worth stocking. If
  the orders break a limit, shrink them all by the same share.
- **optimizer**: the same forecast, but HiGHS chooses which orders to cut.

The gap between the first two is what the forecast adds. The gap between the last two is what
the optimizer adds, so with no limits they are the same. The comparison is printed for three
sets of limits, and every order is written to `data/orders.parquet`.

The run also compares planned with real cost for two ways to fill in demand between the
forecasts: the curve that the order model uses, and the straight lines it used before. This is
done on the 39 weeks before the holdout first, where only "forecast only" is replayed because
it needs no solver, and then for the optimizer on the holdout.

### Results

Real M5 data, the same 100 items and 8 weeks as above.
Figures are average dollars per week, and "filled" is the share of units sold that the stock
covered.

At the default holding cost, 25% of unit cost per week:

| Limits | Reorder rule | Forecast only | Optimizer | Optimizer vs rule | Weeks better | Filled, rule / optimizer |
| --- | --- | --- | --- | --- | --- | --- |
| None | 295.37 | 272.06 | 272.06 | -7.9% | 7 of 8 | 92.7% / 90.8% |
| 100%: $1,874 and 1,203 units | 292.93 | 270.71 | 272.06 | -7.1% | 6 of 8 | 92.3% / 90.2% |
| 80%: $1,499 and 963 units | 349.75 | 359.52 | 329.88 | -5.7% | 7 of 8 | 79.8% / 78.7% |

At a holding cost of 5% (`--hold-rate 0.05`):

| Limits | Reorder rule | Forecast only | Optimizer | Optimizer vs rule | Weeks better | Filled, rule / optimizer |
| --- | --- | --- | --- | --- | --- | --- |
| None | 114.30 | 110.22 | 110.22 | -3.6% | 5 of 8 | 98.1% / 97.3% |
| 100% | 127.50 | 123.12 | 116.17 | -8.9% | 7 of 8 | 94.6% / 94.2% |
| 80% | 290.46 | 291.02 | 259.79 | -10.6% | 8 of 8 | 79.5% / 79.9% |

The optimizer costs less than the rule in all six cases, but the reason changes:

- **Without tight limits, the savings come from the forecast.** With no limits the optimizer
  gives the same orders as the forecast alone. At the 100% limits with 25% holding it costs
  $1.35 a week more than the forecast alone, which is too small to mean much over 8 weeks.
- **With tight limits, the savings come from the optimizer.** At the 80% limits the forecast
  alone costs more than the rule, by 2.8% at 25% holding and 0.2% at 5%. Choosing which
  orders to cut, instead of cutting all of them equally, more than makes up for that.
- **Cheaper doesn't mean fuller shelves.** The optimizer fills slightly less demand than the
  rule in five of the six cases. It saves by holding less stock or by running short on items
  with a lower margin.
- **Calibration barely changed the real costs.** Measured before the curve was added, the
  largest change is $0.89 a week, at 5%
  holding with no limits, where shortage fell from $44.59 to $33.59 and holding cost rose by
  about as much. At 25% holding with no limits, the orders are identical.

#### Planned against real cost

How far the optimizer's planned cost was from the real one on the 8 holdout weeks, at each of
the three stages the scenarios went through:

| Holding | Limits | No spikes, straight lines | Spikes, straight lines | Spikes, curve |
| --- | --- | --- | --- | --- |
| 25% | None | -5% | +16% | +7% |
| 25% | 100% | -5% | +16% | +7% |
| 25% | 80% | -1% | +17% | +8% |
| 5% | None | -31% | +8% | +5% |
| 5% | 100% | -26% | +19% | +10% |
| 5% | 80% | -6% | +15% | +9% |

The first stage looks accurate at 25% holding only because two errors cancelled out:

- **Spikes were left out**, which made the plan too low. Calibration fixed that.
- **Demand between the forecasts was filled in with straight lines**, and mirrored below the
  median. Real demand is bunched low with a long upper tail, so straight lines put too much of
  it far from the middle. In a simulation with perfectly known demand, this alone makes the
  plan about 10% too high at 25% holding, and up to 3% too high at 5%. The curve brings both
  within 2%.

The curve was chosen on the 39 weeks before the holdout, where its planned cost is closer to
the real one in all six cases. This check replays "forecast only", not the optimizer, because
that needs no solver. Dollars per week:

| Holding | Limits | Straight lines, planned / real | Gap | Curve, planned / real | Gap |
| --- | --- | --- | --- | --- | --- |
| 25% | None | 340.12 / 314.09 | +8.3% | 313.27 / 312.70 | +0.2% |
| 25% | 100% | 340.45 / 313.92 | +8.5% | 313.67 / 313.05 | +0.2% |
| 25% | 80% | 387.23 / 351.36 | +10.2% | 357.34 / 349.93 | +2.1% |
| 5% | None | 123.38 / 116.39 | +6.0% | 119.27 / 114.83 | +3.9% |
| 5% | 100% | 134.26 / 119.48 | +12.4% | 127.25 / 118.08 | +7.8% |
| 5% | 80% | 271.55 / 239.50 | +13.4% | 256.21 / 237.75 | +7.8% |

The curve orders slightly less, and its real cost is also slightly lower in all six cases here
and in five of six on the holdout, by at most $2.43 a week.

What remains:

- **Planned costs still run high**, by 5% to 10% on the holdout. Nearly all of that is planned
  shortage. In the simulation, 8 weeks of shortage cost vary by 13% at 25% holding and 30% at
  5%, so the holdout alone can't tell it from chance. The 39 weeks lean the same way.
- **The +0.2% is partly luck.** At 25% holding with no limits, planned shortage is 9% too high
  and planned holding cost 6% too low, and the two nearly cancel.

Eight weeks and one random starting stock is a short test, so treat small differences as noise.

### The model

For each item, `order` is a whole number, zero or more. Demand has 20 equally likely
scenarios. In each one:

- `short >= demand - stock - order`
- `left >= stock + order - demand`

HiGHS minimizes the average of `short_cost * short + hold_cost * left` over the scenarios,
summed over all items. Total `unit_cost * order` stays within the budget and total `order`
within the capacity. If a supplier has a cap, `unit_cost * order` over its items stays within it.
A minimum fill keeps the expected units short, over all items together, within
`(1 - fill) * expected demand`. A supplier minimum is a floor on that supplier's total
`unit_cost * order` or `order`.

### Assumptions

M5 has prices and sales, but no costs, stock or limits. All of these are assumed:

| | Value | Change it with |
| --- | --- | --- |
| Unit cost | 60% of the latest price | `--cost-share` |
| Shortage cost | the lost margin, price minus unit cost | follows `--cost-share` |
| Holding cost | 25% of unit cost per leftover unit per week | `--hold-rate` |
| Starting stock | random, between zero and one average week | `--seed` |
| Budget and capacity | none, 100% and 80% of an average week of sales | `LIMIT_SHARES` in `src/simulate.py` |
| Suppliers | S1, S2 or S3 for each item, at random in equal groups | `assign_suppliers` in `src/plan.py` |
| Delivery | an order arrives before the next day's sales | |
| Unmet demand | lost, not carried over | |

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

Apart from a supplier minimum, only a minimum fill can be impossible, because ordering nothing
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

### Measure how well requests are read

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
`S1 min spend`, `S1 min units`, `FOODS_3_406 forecast` in percent, `quantile` as a share, and
`FOODS_3_406 unit cost` or `FOODS_3_406 selling price` as dollars more or less, `"10%"` or
`"=3.5"`), a question for the code (`show orders`, `show stockout`, `show substitutes`, `show gain`,
`show target` or `show export`, with what it is about, or `show cost`), `ask`, `refuse`, or `reply` for any answer that changes nothing. A list means that each is acceptable.
`say` can be a list too, for a conversation, and then only the last reply is scored.
`mention` is a word the reply has to contain, or a list of words of which one is enough. `avoid`
is a word or phrase it can't contain, such as "report has" when the report doesn't.

There are 162 cases to tune against. They include the four sets that were held out for the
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

#### Results before supplier minimums, forecast changes and questions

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

##### Final accuracy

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

#### Results with quantiles, prices, one more unit and CSV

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

##### Final accuracy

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

#### Results with supplier minimums, forecast changes and questions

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

##### Final accuracy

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

### The week being planned

By default it is the last forecast date (`--date` picks another). The optimizer is replayed up
to that date with the 80% limits, so the stock is what its own earlier orders left over.

## Tests

```
pytest
```

The tests use a small synthetic dataset in the M5 format, generated by
`tests/sample.py`. CI runs them on every pull request.

## Design decisions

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
