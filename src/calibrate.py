"""Correct the 0.95 forecast using the model's own past errors.

This is split conformal calibration. Past forecasts, each made without seeing the
week it describes, show how far sales went above or below the 0.95 forecast. The
forecast is then shifted so that 95% of those past weeks would have been covered.

The same errors say how big demand is on average in the weeks that still go above the
shifted forecast. That is the `tail` column, which the order model uses as its
largest demand scenario.
"""

import numpy as np
import pandas as pd

from src.backtest import HORIZON_DAYS, QUANTILES, pinball_loss

LEVEL = QUANTILES["q95"]
# With fewer errors than this, the largest one can't stand for the 0.95 level.
MIN_ERRORS = 19

# What an error is measured in. One shift is shared by all items, so this decides how
# it is split between fast and slow sellers. The 1 keeps the unit above zero.
UNITS = {
    "units": lambda rows: pd.Series(1.0, index=rows.index),
    "square root of forecast": lambda rows: np.sqrt(rows["q95"] + 1),
    "forecast range": lambda rows: rows["q95"] - rows["q50"] + 1,
}


def conformal_shift(errors, level=LEVEL):
    """Return the error that a share `level` of new errors should not exceed.

    The rank is out of n + 1, not n, to count the new error as well.
    """
    if len(errors) < MIN_ERRORS:
        raise ValueError(f"Calibration needs {MIN_ERRORS} past errors, got {len(errors)}")
    # The small number stops 0.95 * 20 from rounding up to rank 20.
    rank = int(np.ceil(level * (len(errors) + 1) - 1e-9))
    return float(np.sort(errors)[rank - 1])


def mean_excess(errors, shift):
    """Return how far the errors above `shift` go past it, on average."""
    above = errors[errors > shift]
    return float((above - shift).mean()) if len(above) else 0.0


def calibrate(forecasts, dates, unit):
    """Return the forecasts for `dates` with a calibrated q95 and a tail.

    `forecasts` also holds earlier dates. Each date is calibrated only on forecasts
    whose target week had finished by then. The model's own q95 is kept as `q95_raw`,
    and `tail_raw` is the tail that goes with it.
    """
    size = UNITS[unit](forecasts)
    errors = (forecasts["actual"] - forecasts["q95"]) / size
    finished = forecasts["forecast_date"] + pd.Timedelta(days=HORIZON_DAYS)
    parts = []
    for date in dates:
        past = errors[finished <= date].to_numpy()
        shift = conformal_shift(past)
        rows = forecasts[forecasts["forecast_date"] == date]
        raw, by = rows["q95"], size[rows.index]
        q95 = (raw + shift * by).clip(lower=rows["q80"])
        parts.append(
            rows.assign(
                q95=q95,
                tail=q95 + mean_excess(past, shift) * by,
                q95_raw=raw,
                tail_raw=raw + mean_excess(past, 0.0) * by,
            )
        )
    return pd.concat(parts, ignore_index=True)


def choose_unit(forecasts, dates):
    """Return the 0.95 pinball loss of each unit on `dates`, best first."""
    losses = {}
    for unit in UNITS:
        rows = calibrate(forecasts, dates, unit)
        losses[unit] = pinball_loss(rows["actual"], rows["q95"], LEVEL).mean()
    return pd.Series(losses).sort_values(kind="stable")


def compare(rows):
    """Return the scores of the 0.95 forecast before and after calibration.

    "planned above" is how many units per item and week the order model expects above
    the 0.95 forecast, and "actual above" is how many there were.
    """
    # Without a tail, the order model carries on the line from q80 to q95, which puts
    # its largest scenario a sixth of that distance above q95.
    versions = {
        "before": (rows["q95_raw"], (rows["q95_raw"] - rows["q80"]) / 6),
        "after": (rows["q95"], rows["tail"] - rows["q95"]),
    }
    return pd.DataFrame(
        {
            name: {
                "loss_q95": pinball_loss(rows["actual"], q95, LEVEL).mean(),
                "cover_q95": (rows["actual"] <= q95).mean(),
                "planned above": (1 - LEVEL) * excess.mean(),
                "actual above": (rows["actual"] - q95).clip(lower=0).mean(),
            }
            for name, (q95, excess) in versions.items()
        }
    )


def report(rows):
    """Return the printed comparison for one set of weeks."""
    number = "{:.3f}".format
    dept = {name: compare(part).loc["cover_q95"] for name, part in rows.groupby("dept_id")}
    return "\n".join(
        [
            compare(rows).to_string(float_format=number),
            "",
            "Coverage by department",
            pd.DataFrame(dept).T.to_string(float_format=number),
        ]
    )
