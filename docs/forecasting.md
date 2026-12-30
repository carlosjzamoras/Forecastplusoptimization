# Data, baseline and forecast

[Back to the README](../README.md)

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
