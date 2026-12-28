"""Train the LightGBM quantile model and compare it with the baseline.

    python -m src.forecast

Reads data/clean.parquet. Chooses between a few settings on the weeks before the
holdout, then scores the chosen one on the holdout. Calibrates the 0.95 forecast on
the chosen model's past errors. Prints the comparison, writes data/forecasts.parquet,
data/past_forecasts.parquet and models/, and logs the run to MLflow.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import baseline, calibrate
from src.backtest import (
    HORIZON_DAYS,
    QUANTILES,
    backtest_dates,
    daily_units,
    score,
    weekly_dates,
)
from src.features import FEATURES, build_features

MODEL = "LightGBM"
TUNING_WEEKS = 16
CALIBRATION_WEEKS = 52
# Weeks of past errors to collect before the first calibrated forecast.
MIN_CALIBRATION_WEEKS = 13
TRACKING_URI = "sqlite:///mlflow.db"

# The roadmap's starting point.
START = {"n_trees": 300, "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50}
SMALL = {**START, "num_leaves": 7}
SMALL_SHORT = {**SMALL, "n_trees": 100}
# With `relative`, the model predicts sales as a multiple of the item's recent
# average, so fast and slow sellers can share the same patterns.
CANDIDATES = {
    "start": {**START, "relative": False},
    "small trees": {**SMALL, "relative": False},
    "small trees, fewer": {**SMALL_SHORT, "relative": False},
    "start, relative": {**START, "relative": True},
    "small trees, relative": {**SMALL, "relative": True},
    "small trees, fewer, relative": {**SMALL_SHORT, "relative": True},
}


def tuning_dates(units):
    """Return the forecast dates just before the holdout, used to pick settings."""
    return calibration_dates(units)[-TUNING_WEEKS:]


def calibration_dates(units):
    """Return the year of forecast dates before the holdout, used for past errors."""
    first = backtest_dates(units)[0]
    weeks = weekly_dates(units)
    return weeks[weeks < first][-CALIBRATION_WEEKS:]


def training_rows(table, forecast_date):
    """Return the rows whose target week had finished by the forecast date."""
    finished = table["forecast_date"] + pd.Timedelta(days=HORIZON_DAYS) <= forecast_date
    return table[finished]


def scale_of(rows, relative):
    # The 1 stops a division by zero when an item sold nothing in four weeks.
    return rows["weekly_avg_4w"] + 1 if relative else pd.Series(1.0, index=rows.index)


def train(rows, settings):
    """Return one trained model per quantile."""
    scale = scale_of(rows, settings["relative"])
    # Weighting by the scale turns the loss on the ratio back into a loss in units.
    params = {
        "objective": "quantile",
        "learning_rate": settings["learning_rate"],
        "num_leaves": settings["num_leaves"],
        "min_data_in_leaf": settings["min_data_in_leaf"],
        "seed": 0,
        "deterministic": True,
        "force_row_wise": True,
        # The data is small, so it's faster to train several dates at once with
        # one thread each than to share all the threads on one model.
        "num_threads": 1,
        "verbose": -1,
    }
    data = lgb.Dataset(
        rows[FEATURES],
        rows["target"] / scale,
        weight=scale,
        params=params,
        free_raw_data=False,
    )
    return {
        name: lgb.train({**params, "alpha": q}, data, settings["n_trees"])
        for name, q in QUANTILES.items()
    }


def predict(models, rows, settings):
    """Return q50, q80 and q95 in units, sorted and not below zero."""
    scale = scale_of(rows, settings["relative"]).to_numpy()
    raw = np.column_stack([models[n].predict(rows[FEATURES]) * scale for n in QUANTILES])
    # The three models are trained separately, so their forecasts can cross.
    return pd.DataFrame(
        np.sort(raw, axis=1).clip(min=0), columns=list(QUANTILES), index=rows.index
    )


def rolling_forecasts(table, dates, settings):
    """Forecast each date with models trained only on weeks finished by then.

    Returns the forecasts and the models trained for the last date.
    """

    def forecast_one(date):
        models = train(training_rows(table, date), settings)
        rows = table[table["forecast_date"] == date]
        keys = rows[["forecast_date", "item_id", "dept_id"]].astype(
            {"item_id": str, "dept_id": str}
        )
        forecast = predict(models, rows, settings)
        actual = rows["target"].rename("actual")
        return pd.concat([keys, forecast, actual], axis=1), models

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts, models = zip(*pool.map(forecast_one, dates))
    return pd.concat(parts, ignore_index=True).assign(model=MODEL), models[-1]


def tune(table, dates, candidates=CANDIDATES):
    """Return the scores of every candidate on the tuning dates, best first."""
    scores = {}
    for name, settings in candidates.items():
        forecasts, _ = rolling_forecasts(table, dates, settings)
        scores[name] = score(forecasts, ["model"]).loc[MODEL]
        print(f"  {name}: {scores[name]['loss_mean']:.3f}", flush=True)
    return pd.DataFrame(scores).T.sort_values("loss_mean")


def compare(forecasts, by):
    """Return mean pinball loss for the baseline and the model in each group."""
    loss = score(forecasts, ["model", by])["loss_mean"].unstack("model")
    table = loss[[baseline.WITH_ERRORS, MODEL]].sort_index()
    table.columns = ["baseline", "model"]
    table["change"] = table["model"] / table["baseline"] - 1
    return table


def report(forecasts):
    """Return the printed comparison on the holdout weeks."""
    overall = score(forecasts, ["model"])
    base, model = overall.loc[baseline.WITH_ERRORS], overall.loc[MODEL]
    dept, week = compare(forecasts, "dept_id"), compare(forecasts, "forecast_date")
    item = compare(forecasts, "item_id")
    week.index = week.index.strftime("%Y-%m-%d")

    change = model["loss_mean"] / base["loss_mean"] - 1
    verdict = "beats" if change < 0 else "does not beat"
    worse = [n for n in QUANTILES if model[f"loss_{n}"] >= base[f"loss_{n}"]]
    worse += list(dept.index[dept["change"] >= 0])
    formats = {"change": "{:+.1%}".format}
    number = "{:.3f}".format
    return "\n".join(
        [
            "Holdout: pinball loss (units, lower is better) and coverage "
            "(targets 0.50, 0.80, 0.95)",
            overall.T.to_string(float_format=number),
            "",
            f"By department, mean pinball loss against {baseline.WITH_ERRORS}",
            dept.to_string(float_format=number, formatters=formats),
            "",
            "By forecast date",
            week.to_string(float_format=number, formatters=formats),
            "",
            f"The model {verdict} the baseline: mean loss {model['loss_mean']:.3f} "
            f"against {base['loss_mean']:.3f} ({change:+.1%}).",
            f"It is better in {(week['change'] < 0).sum()} of {len(week)} weeks and "
            f"for {(item['model'] < item['baseline']).sum()} of {len(item)} items.",
            f"No better than the baseline at: {', '.join(worse) or 'nothing'}",
        ]
    )


def log_run(name, settings, tuning, holdout, models_dir, tracking_uri=TRACKING_URI):
    """Log every candidate's tuning scores, and the holdout scores of the chosen one."""
    # Keep MLflow from sending usage statistics to its developers.
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    # Imported here so the scores are already printed if MLflow fails to load.
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("weekly-demand")
    with mlflow.start_run(run_name=f"chosen: {name}"):
        mlflow.log_params({"candidate": name, **settings, "features": len(FEATURES)})
        mlflow.log_metrics({f"tuning_{k}": v for k, v in tuning.loc[name].items()})
        mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout.items()})
        mlflow.log_artifacts(str(models_dir), "models")
        for other, scores in tuning.iterrows():
            with mlflow.start_run(run_name=other, nested=True):
                mlflow.log_params({"candidate": other, **CANDIDATES[other]})
                mlflow.log_metrics({f"tuning_{k}": v for k, v in scores.items()})


def main():
    parser = argparse.ArgumentParser(description="Train and score the LightGBM model.")
    parser.add_argument("--data", default="data/clean.parquet")
    parser.add_argument("--out", default="data/forecasts.parquet")
    parser.add_argument("--past-out", default="data/past_forecasts.parquet")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    args = parser.parse_args()

    if not Path(args.data).is_file():
        parser.exit(1, f"error: {args.data} not found, run python -m src.data first\n")
    clean = pd.read_parquet(args.data)
    units = daily_units(clean)
    try:
        base = baseline.run(clean)
    except ValueError as error:
        parser.exit(1, f"error: {error}\n")
    table = build_features(clean)

    dates = tuning_dates(units)
    print(
        f"Choosing settings on {len(dates)} earlier weeks, "
        f"{dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d} (mean pinball loss)"
    )
    tuning = tune(table, dates)
    name = tuning.index[0]
    print(f"Chosen: {name}\n")

    settings = CANDIDATES[name]
    past, holdout = calibration_dates(units), backtest_dates(units)
    rolling, last_models = rolling_forecasts(table, past.append(holdout), settings)
    model = rolling[rolling["forecast_date"].isin(holdout)]
    forecasts = pd.concat([base, model], ignore_index=True)
    print(report(forecasts))

    print("\nCalibrating the 0.95 forecast on the model's errors in earlier weeks")
    print(f"Choosing what to measure errors in, on the {len(dates)} weeks above (0.95 loss)")
    losses = calibrate.choose_unit(rolling, dates)
    for unit, loss in losses.items():
        print(f"  {unit}: {loss:.3f}")
    unit = losses.index[0]
    print(f"Chosen: {unit}")
    print("\nThose earlier weeks: 0.95 forecast before and after calibration")
    print(calibrate.report(calibrate.calibrate(rolling, dates, unit)))
    calibrated = calibrate.calibrate(rolling, holdout, unit)
    print("\nHoldout: 0.95 forecast before and after calibration")
    print(calibrate.report(calibrated))

    out, models_dir = Path(args.out), Path(args.models_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = ["item_id", "forecast_date", *QUANTILES, "tail", "actual"]
    calibrated[columns].to_parquet(out, index=False)
    # Forecasts for the weeks before the holdout, so that later steps can be judged there.
    earlier = calibrate.calibrate(rolling, past[MIN_CALIBRATION_WEEKS:], unit)
    past_out = Path(args.past_out)
    past_out.parent.mkdir(parents=True, exist_ok=True)
    earlier[columns].to_parquet(past_out, index=False)
    models_dir.mkdir(parents=True, exist_ok=True)
    for quantile, booster in last_models.items():
        booster.save_model(models_dir / f"{quantile}.txt")
    print(
        f"\nWrote {len(calibrated):,} forecasts to {out}, {len(earlier):,} for earlier "
        f"weeks to {past_out} and 3 models to {models_dir}/"
    )

    scores = score(model, ["model"]).loc[MODEL]
    after = calibrate.compare(calibrated)["after"]
    for metric in ("loss_q95", "cover_q95"):
        scores[f"calibrated_{metric}"] = after[metric]
    settings = {**settings, "calibration_unit": unit}
    log_run(name, settings, tuning, scores, models_dir, args.tracking_uri)
    print(f"Logged the run to MLflow at {args.tracking_uri}")


if __name__ == "__main__":
    main()
