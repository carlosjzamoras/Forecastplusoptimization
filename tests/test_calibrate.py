import numpy as np
import pandas as pd
import pytest

from src.calibrate import (
    UNITS,
    calibrate,
    choose_unit,
    compare,
    conformal_shift,
    mean_excess,
    report,
)

N_WEEKS = 140
N_ITEMS = 50


@pytest.fixture(scope="module")
def forecasts():
    """Forecasts whose q95 is too low, for items that sell at different rates."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-05", periods=N_WEEKS, freq="7D")
    mean = np.tile(np.linspace(1, 40, N_ITEMS), N_WEEKS)
    return pd.DataFrame(
        {
            "forecast_date": np.repeat(dates, N_ITEMS),
            "item_id": np.tile([f"item_{i:02d}" for i in range(N_ITEMS)], N_WEEKS),
            "dept_id": np.tile(["A", "B"], N_WEEKS * N_ITEMS // 2),
            "q50": mean,
            "q80": mean + 0.5 * np.sqrt(mean),
            "q95": mean + np.sqrt(mean),
            "actual": rng.poisson(mean).astype(float),
        }
    )


def last_dates(forecasts, n):
    return forecasts["forecast_date"].drop_duplicates().iloc[-n:]


def test_shift_uses_the_conformal_rank():
    errors = np.random.default_rng(0).permutation(np.arange(1.0, 101.0))
    # 0.95 of 101 is 95.95, so the 96th smallest, where a plain quantile gives 95.05.
    assert conformal_shift(errors) == 96
    assert conformal_shift(np.arange(1.0, 20.0)) == 19


def test_too_few_errors_are_an_error(forecasts):
    with pytest.raises(ValueError, match="needs 19 past errors, got 18"):
        conformal_shift(np.arange(18.0))
    with pytest.raises(ValueError, match="got 0"):
        calibrate(forecasts, forecasts["forecast_date"].iloc[:1], "units")


def test_mean_excess_by_hand():
    errors = np.array([-1.0, 0.0, 2.0, 3.0, 7.0])
    assert mean_excess(errors, 2.0) == 3.0
    assert mean_excess(errors, 7.0) == 0.0


@pytest.mark.parametrize("unit", UNITS)
def test_calibration_fixes_the_coverage(forecasts, unit):
    rows = calibrate(forecasts, last_dates(forecasts, 100), unit)
    scores = compare(rows)
    assert scores.loc["cover_q95", "before"] < 0.9
    assert scores.loc["cover_q95", "after"] == pytest.approx(0.95, abs=0.02)
    assert scores.loc["loss_q95", "after"] < scores.loc["loss_q95", "before"]
    planned, actual = scores.loc[["planned above", "actual above"], "after"]
    assert planned == pytest.approx(actual, rel=0.3)


@pytest.mark.parametrize("unit", UNITS)
def test_calibration_does_not_use_later_sales(forecasts, unit):
    date = forecasts["forecast_date"].iloc[-1] - pd.Timedelta(days=70)
    changed = forecasts.copy()
    # The week that starts on the date itself hasn't happened yet either.
    changed.loc[changed["forecast_date"] >= date, "actual"] = 1000.0
    before = calibrate(forecasts, [date], unit).drop(columns="actual")
    after = calibrate(changed, [date], unit).drop(columns="actual")
    pd.testing.assert_frame_equal(before, after)
    # The week that ends on the date has, so it must count.
    changed = forecasts.copy()
    newest = changed["forecast_date"] == date - pd.Timedelta(days=7)
    changed.loc[newest, "actual"] = 1000.0
    assert (calibrate(changed, [date], unit)["q95"] > before["q95"]).all()


def test_only_the_high_end_changes(forecasts):
    dates = last_dates(forecasts, 3)
    rows = calibrate(forecasts, dates, "units")
    same = forecasts[forecasts["forecast_date"].isin(dates)].reset_index(drop=True)
    columns = ["forecast_date", "item_id", "q50", "q80", "actual"]
    pd.testing.assert_frame_equal(rows[columns], same[columns])
    assert (rows["q95_raw"] == same["q95"]).all()


def test_a_forecast_that_is_too_high_is_lowered_but_not_below_q80(forecasts):
    high = forecasts.assign(q95=forecasts["q95"] + 100)
    rows = calibrate(high, last_dates(forecasts, 1), "units")
    assert (rows["q95"] < rows["q95_raw"]).all()
    assert (rows["q95"] >= rows["q80"]).all()
    assert (rows["tail"] >= rows["q95"]).all()


def test_units_are_ranked_by_loss(forecasts):
    losses = choose_unit(forecasts, last_dates(forecasts, 10))
    assert set(losses.index) == set(UNITS)
    assert losses.is_monotonic_increasing


def test_compare_and_report_by_hand():
    rows = pd.DataFrame(
        {
            "dept_id": ["A", "B"],
            "q80": [4.0, 4.0],
            "q95": [12.0, 12.0],
            "tail": [16.0, 16.0],
            "q95_raw": [10.0, 10.0],
            "actual": [11.0, 13.0],
        }
    )
    scores = compare(rows)
    assert list(scores.loc["cover_q95"]) == [0.0, 0.5]
    assert list(scores.loc["loss_q95"]) == pytest.approx([0.95 * 2, (0.05 + 0.95) / 2])
    assert list(scores.loc["planned above"]) == pytest.approx([0.05 * 1, 0.05 * 4])
    assert list(scores.loc["actual above"]) == [2.0, 0.5]
    assert "Coverage by department" in report(rows)
