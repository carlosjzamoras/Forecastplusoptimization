import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest_dates, next_week_units, pinball_loss, score
from src.baseline import AVERAGE_ONLY, WITH_ERRORS, baseline_forecasts, run
from src.data import HOLDOUT_DAYS

N_DAYS = 500


@pytest.fixture
def units():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2015-01-01", periods=N_DAYS, name="date")
    data = {f"item_{m}": rng.poisson(m, N_DAYS).astype(float) for m in (0.1, 1, 5)}
    return pd.DataFrame(data, index=dates).rename_axis(columns="item_id")


def to_clean(units):
    return units.stack().rename("units").reset_index().assign(dept_id="D")


def test_target_is_the_seven_days_after_the_forecast_date(units):
    target = next_week_units(units)
    pd.testing.assert_series_equal(
        target.iloc[100], units.iloc[101:108].sum(), check_names=False
    )
    assert target.iloc[-7:].isna().all(axis=None)


def test_target_weeks_cover_the_holdout_exactly_once(units):
    days = [
        date + pd.Timedelta(days=offset)
        for date in backtest_dates(units)
        for offset in range(1, 8)
    ]
    assert days == list(units.index[-HOLDOUT_DAYS:])


def test_forecasts_match_a_direct_calculation(units):
    forecasts = baseline_forecasts(units).set_index(
        ["model", "forecast_date", "item_id"]
    )
    date = backtest_dates(units)[3]
    end = units.index.get_loc(date) + 1
    sales = units["item_5"].to_numpy()
    average = sales[end - 28 : end].sum() / 4
    errors = [
        sales[e : e + 7].sum() - sales[e - 28 : e].sum() / 4
        for e in range(end - 7, end - 7 * 53, -7)
    ]
    assert len(errors) == 52
    assert forecasts.loc[(AVERAGE_ONLY, date, "item_5"), "q95"] == average
    for name, q in {"q50": 0.5, "q80": 0.8, "q95": 0.95}.items():
        expected = max(0, average + np.quantile(errors, q))
        actual = forecasts.loc[(WITH_ERRORS, date, "item_5"), name]
        assert actual == pytest.approx(expected)


def test_forecasts_do_not_use_later_sales(units):
    before = baseline_forecasts(units)
    for date in backtest_dates(units):
        changed = units.copy()
        changed.loc[changed.index > date] = 1000
        after = baseline_forecasts(changed)
        known = before["forecast_date"] <= date
        pd.testing.assert_frame_equal(before[known], after[known])


def test_quantiles_are_ordered_and_not_negative(units):
    forecasts = baseline_forecasts(units)
    assert (forecasts["q50"] >= 0).all()
    assert (forecasts["q50"] <= forecasts["q80"]).all()
    assert (forecasts["q80"] <= forecasts["q95"]).all()


def test_pinball_loss_by_hand():
    loss = pinball_loss(pd.Series([10, 10, 10]), pd.Series([8, 12, 10]), 0.95)
    assert list(loss) == pytest.approx([1.9, 0.1, 0])


def test_score_by_hand():
    forecasts = pd.DataFrame(
        {"model": "m", "q50": [2, 2], "q80": [4, 4], "q95": [5, 5], "actual": [2, 6]}
    )
    scores = score(forecasts, ["model"]).loc["m"]
    assert scores["loss_q50"] == pytest.approx(1.0)
    assert scores["loss_q80"] == pytest.approx((0.4 + 1.6) / 2)
    assert scores["loss_q95"] == pytest.approx((0.15 + 0.95) / 2)
    assert scores["loss_mean"] == pytest.approx((1.0 + 1.0 + 0.55) / 3)
    # A forecast equal to actual sales counts as covered.
    assert scores["cover_q50"] == 0.5


def test_run_has_one_row_per_model_item_and_date(units):
    forecasts = run(to_clean(units))
    assert len(forecasts) == 2 * 3 * 8
    assert not forecasts.isna().any(axis=None)
    target = next_week_units(units)
    row = forecasts.iloc[5]
    assert row["actual"] == target.loc[row["forecast_date"], row["item_id"]]


def test_too_little_history_is_an_error(units):
    units.iloc[:300, 0] = np.nan
    with pytest.raises(ValueError, match="too little history"):
        baseline_forecasts(units)
