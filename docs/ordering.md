# Choosing the orders

[Back to the README](../README.md)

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
