import numpy as np
import pandas as pd
import pytest

from src import baseline, forecast
from src.backtest import backtest_dates, daily_units, next_week_units
from src.features import FEATURES, build_features
from src.forecast import (
    CANDIDATES,
    calibration_dates,
    log_run,
    predict,
    rolling_forecasts,
    training_rows,
    tune,
    tuning_dates,
)

N_DAYS = 500
QUICK = {**CANDIDATES["small trees"], "n_trees": 20, "min_data_in_leaf": 5}


@pytest.fixture
def clean():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2015-01-01", periods=N_DAYS, name="date")
    parts = []
    for i, mean in enumerate((0.1, 1, 5, 9)):
        parts.append(
            pd.DataFrame(
                {
                    "item_id": f"item_{i}",
                    "dept_id": f"D_{i % 2}",
                    "cat_id": "D",
                    "date": dates,
                    "units": rng.poisson(mean, N_DAYS),
                    "sell_price": 2.0 + i + rng.integers(0, 2, N_DAYS),
                    "event_name_1": np.where(np.arange(N_DAYS) % 50 == 0, "E", None),
                    "snap": (dates.day <= 10).astype(int),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def scramble_after(clean, date):
    """Change every sale and price after a date."""
    changed = clean.copy()
    later = changed["date"] > date
    changed.loc[later, "units"] = 1000
    changed.loc[later, "sell_price"] = 99.0
    return changed


def test_features_do_not_use_later_sales_or_prices(clean):
    before = build_features(clean)
    for date in backtest_dates(daily_units(clean)):
        after = build_features(scramble_after(clean, date))
        known = before["forecast_date"] <= date
        pd.testing.assert_frame_equal(
            before.loc[known, FEATURES], after.loc[known, FEATURES]
        )


def test_training_targets_end_by_the_forecast_date(clean):
    table = build_features(clean)
    for date in backtest_dates(daily_units(clean)):
        rows = training_rows(table, date)
        # The newest usable target week ends on the forecast date itself.
        assert rows["forecast_date"].max() == date - pd.Timedelta(days=7)
        after = training_rows(build_features(scramble_after(clean, date)), date)
        pd.testing.assert_frame_equal(rows, after)


@pytest.mark.parametrize("relative", [False, True])
def test_forecasts_do_not_use_later_sales(clean, relative):
    settings = {**QUICK, "relative": relative}
    date = backtest_dates(daily_units(clean))[2]
    before, _ = rolling_forecasts(build_features(clean), [date], settings)
    changed = build_features(scramble_after(clean, date))
    after, _ = rolling_forecasts(changed, [date], settings)
    quantiles = ["q50", "q80", "q95"]
    pd.testing.assert_frame_equal(before[quantiles], after[quantiles])


def test_tuning_weeks_end_before_the_holdout(clean):
    units = daily_units(clean)
    tuning, holdout = tuning_dates(units), backtest_dates(units)
    assert len(tuning) == forecast.TUNING_WEEKS
    # The last tuning week ends on the first holdout forecast date.
    assert tuning[-1] + pd.Timedelta(days=7) == holdout[0]
    past = calibration_dates(units)
    assert len(past) == forecast.CALIBRATION_WEEKS
    assert past[-1] == tuning[-1]


def test_feature_values_by_hand(clean):
    table = build_features(clean).set_index(["item_id", "forecast_date"])
    date = backtest_dates(daily_units(clean))[3]
    days = clean[clean["item_id"] == "item_1"].set_index("date")
    past, week = days.loc[:date], days.loc[date + pd.Timedelta(days=1) :].iloc[:7]
    row = table.loc[("item_1", date)]
    sales = past["units"]
    weekly = [sales.iloc[len(sales) - 7 * (k + 1) : len(sales) - 7 * k].sum() for k in range(52)]
    assert row["units_7d"] == sales.iloc[-7:].sum()
    assert row["weekly_avg_4w"] == sales.iloc[-28:].sum() / 4
    assert row["weekly_avg_13w"] == pytest.approx(sales.iloc[-91:].sum() / 13)
    assert row["weekly_std_52w"] == pytest.approx(np.std(weekly, ddof=1))
    assert row["zero_share_28d"] == pytest.approx((sales.iloc[-28:] == 0).mean())
    assert row["daily_std_28d"] == pytest.approx(sales.iloc[-28:].std())
    assert row["price"] == past["sell_price"].iloc[-1]
    assert row["price_vs_13w"] == pytest.approx(
        past["sell_price"].iloc[-1] / past["sell_price"].iloc[-91:].mean()
    )
    assert row["event_days"] == week["event_name_1"].notna().sum()
    assert row["snap_days"] == week["snap"].sum()
    assert row["month"] == week.index[0].month
    assert row["target"] == week["units"].sum()


def test_crossed_or_negative_quantiles_are_fixed(clean):
    class Fixed:
        def __init__(self, value):
            self.value = value

        def predict(self, rows):
            return np.full(len(rows), self.value)

    rows = build_features(clean).tail(3)
    models = {"q50": Fixed(5.0), "q80": Fixed(-2.0), "q95": Fixed(3.0)}
    result = predict(models, rows, QUICK)
    assert (result == [0.0, 3.0, 5.0]).all(axis=None)


def test_forecasts_line_up_with_the_baseline(clean):
    units = daily_units(clean)
    model, models = rolling_forecasts(build_features(clean), backtest_dates(units), QUICK)
    keys = ["forecast_date", "item_id"]
    base = baseline.run(clean).query("model == @baseline.WITH_ERRORS")
    both = model.merge(base, on=keys, validate="one_to_one")
    assert len(both) == len(model) == 4 * 8
    assert (both["actual_x"] == both["actual_y"]).all()
    assert set(models) == {"q50", "q80", "q95"}


def test_report_names_where_the_model_loses():
    rows = []
    for date in pd.to_datetime(["2020-01-05", "2020-01-12"]):
        for dept, model_miss in (("A", 0), ("B", 5)):
            for name in (baseline.AVERAGE_ONLY, baseline.WITH_ERRORS, forecast.MODEL):
                miss = model_miss if name == forecast.MODEL else 2
                level = 10.0 + miss
                rows.append((name, dept, dept, date, level, level, level, 10.0))
    columns = ["model", "dept_id", "item_id", "forecast_date", "q50", "q80", "q95", "actual"]
    text = forecast.report(pd.DataFrame(rows, columns=columns))
    assert "The model does not beat the baseline" in text
    assert "better in 0 of 2 weeks and for 1 of 2 items" in text
    assert text.endswith("at: q50, q80, q95, B")


def test_tuning_and_mlflow_log(clean, tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(CANDIDATES, "quick", QUICK)
    monkeypatch.setitem(CANDIDATES, "one tree", {**QUICK, "n_trees": 1})
    table = build_features(clean)
    names = {name: CANDIDATES[name] for name in ("quick", "one tree")}
    tuning = tune(table, tuning_dates(daily_units(clean))[-2:], names)
    assert tuning["loss_mean"].is_monotonic_increasing
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "q50.txt").write_text("model")

    uri = f"sqlite:///{tmp_path}/mlflow.db"
    log_run("quick", QUICK, tuning, tuning.loc["quick"], tmp_path / "models", uri)
    runs = mlflow.search_runs(experiment_names=["weekly-demand"])
    assert len(runs) == 3
    chosen = runs[runs["tags.mlflow.runName"] == "chosen: quick"].iloc[0]
    assert chosen["params.num_leaves"] == "7"
    assert chosen["metrics.holdout_loss_mean"] == tuning.loc["quick", "loss_mean"]
