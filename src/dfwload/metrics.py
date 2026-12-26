# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Forecast accuracy: a handful of error measures and a scorer for backtest results.

The measures are plain functions on arrays, small enough to check by hand. Each takes
the actual values first and the forecast second. They pair values up by position (never
by index label) and they do not skip missing values: NaN in, NaN out.

`score` does the bookkeeping for a table returned by `backtest`: it removes the hours
that cannot or should not be scored, reports how many forecasts were missing, and then
applies the plain functions to all rows or to each group. `skill` compares two such
tables.

This module reads and writes no file, and no command runs it: it is imported in a
notebook or a script, as in DETAILS.md, "The backtest harness". `score` and `skill` use
these columns of a table of results:

    y, yhat     the actual and the forecast, in the unit of the target (MW for this
                project's load_mw)
    q0.05, ...  quantile forecasts, if there are any, in the same unit
    quality     the quality code of the hour, for `exclude_quality`
    ts_utc      the start of the forecast hour, UTC: `skill` matches two tables on it
    ts_local    the same instant in local time (US Central in this project's data):
                `score` reads its calendar keys from it

Nothing here reads the clock or draws a random number, so the same table always gives
the same figures. DETAILS.md says how to use the quality codes under "Using the codes" and
gives figures to compare with under "Yardsticks". tests/test_metrics.py checks every
measure against sums worked out by hand.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from dfwload.backtest import quantile_level

# Grouping keys that `score` works out from ts_local when the results have no such column.
# Each is the name of a pandas datetime attribute, read from ts_local, so the values are
# those of the local calendar: the year, the month (1 to 12), the hour of the day at which
# the forecast hour starts (0 to 23) and the day of the week (Monday is 0, Sunday 6).
CALENDAR_KEYS = ("year", "month", "hour", "day_of_week")


def mae(y: ArrayLike, yhat: ArrayLike) -> float:
    """Mean absolute error, in the units of the data: the typical size of a miss."""
    y, yhat = _as_arrays(y, yhat)
    return _mean(np.abs(yhat - y))


def rmse(y: ArrayLike, yhat: ArrayLike) -> float:
    """Root mean squared error, in the units of the data.

    Squaring makes a few large misses count for more than many small ones, so an RMSE well
    above the MAE means the errors come in bursts.
    """
    y, yhat = _as_arrays(y, yhat)
    return float(np.sqrt(_mean((yhat - y) ** 2)))


def mape(y: ArrayLike, yhat: ArrayLike) -> float:
    """Mean absolute percentage error, in percent (4.2 means 4.2 %).

    It is the figure most load-forecasting reports quote, which makes it handy for
    comparisons. It weighs a miss at a low-load hour more heavily than the same miss in MW
    at the peak, and it breaks down (infinite) when an actual value is zero.
    """
    y, yhat = _as_arrays(y, yhat)
    # A zero actual makes the division give inf, or NaN where the forecast is zero as
    # well, and the mean is then inf or NaN too. The figure itself shows it (see the
    # docstring), so numpy's two warnings about such a division are turned off.
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * _mean(np.abs((yhat - y) / y))


def bias(y: ArrayLike, yhat: ArrayLike) -> float:
    """Mean of forecast minus actual: positive when the model forecasts too high on average.

    Errors of opposite sign cancel here, so a bias near zero says nothing about accuracy.
    A bias far from zero says the model misses in one direction, for example because load
    has grown since the data it was fitted on.
    """
    y, yhat = _as_arrays(y, yhat)
    return _mean(yhat - y)


def pinball_loss(y: ArrayLike, q_forecast: ArrayLike, q: float) -> float:
    """Mean pinball (quantile) loss of a forecast of the `q` quantile, 0 < q < 1.

    A forecast of the 0.95 quantile should lie above the actual 95 % of the time. So when
    the actual comes in above it, every unit of the gap costs 0.95; when the actual comes
    in below it, every unit costs only 0.05. The forecast that minimises this loss on
    average is the true quantile, which makes it the standard score for quantile
    forecasts. For q = 0.5 it is half the absolute error. It is in the units of the data.
    """
    if not 0 < q < 1:
        raise ValueError(f"q must lie strictly between 0 and 1, got {q}.")
    y, q_forecast = _as_arrays(y, q_forecast)
    above = y - q_forecast  # positive where the actual came in above the forecast
    return _mean(np.maximum(q * above, (q - 1) * above))


def coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Share of actual values inside [lower, upper], between 0 and 1.

    A 90 % interval is honest if this comes out near 0.90. Clearly less means the
    intervals are too narrow, clearly more that they are wider than they need to be.
    """
    y, lower, upper = _as_arrays(y, lower, upper)
    inside = ((lower <= y) & (y <= upper)).astype(float)
    # A comparison with NaN is simply False; put the NaN back so that it is not counted as
    # a miss.
    inside[np.isnan(y) | np.isnan(lower) | np.isnan(upper)] = np.nan
    return _mean(inside)


def mean_width(lower: ArrayLike, upper: ArrayLike) -> float:
    """Average width of an interval, in the units of the data.

    Coverage alone is easy to game with very wide intervals. Of two intervals with the
    same coverage, the narrower one is the more useful.
    """
    lower, upper = _as_arrays(lower, upper)
    return _mean(upper - lower)


def score(
    results: pd.DataFrame,
    *,
    by: str | Sequence[str] | None = None,
    exclude_quality: Sequence[str] = (),
) -> pd.DataFrame:
    """Summarise backtest results in one row, or in one row per group.

    Rows are dropped before anything is computed when their actual `y` is missing or when
    their `quality` is one of `exclude_quality` (for example "load_shed": during rotating
    outages the data shows the load that was served, not the demand a model should be
    judged on). Of what remains, the rows without a complete forecast (`yhat` or one of
    the quantile columns is NaN) are counted in `n_missing_forecast` and left out as well,
    so that every figure in a row of the table describes the same `n` hours.

    Columns: n, n_missing_forecast, mae, rmse, mape_pct and bias; pinball_<q> for every
    quantile column (q0.05 gives pinball_0.05); coverage_<level> and width_<level> for
    every pair of quantile columns placed symmetrically around the median (q0.05 with
    q0.95 gives coverage_90 and width_90). n and n_missing_forecast count hours,
    mape_pct is in percent and coverage a share between 0 and 1; the other figures are
    in the unit of y (MW for this project's load).

    `by` names what to group on: any column of the results ("fold", "horizon_h",
    "quality", ...), one of the calendar keys "year", "month", "hour" and "day_of_week"
    (Monday is 0), which are read from `ts_local`, or a list of these. Averages hide a
    lot: the same model can be fine in July and poor in January, so look at groups.
    """
    _require_columns(results, ["y", "yhat"])
    keys = [by] if isinstance(by, str) else list(by or [])
    frame = results
    for key in keys:
        # A column of the results wins over a calendar key of the same name.
        if key in frame.columns:
            continue
        if key not in CALENDAR_KEYS:
            raise ValueError(
                f"Cannot group by {key!r}: it is neither a column of the results nor one "
                f"of the calendar keys {CALENDAR_KEYS}."
            )
        if "ts_local" not in frame.columns:
            raise ValueError(f"Grouping by {key!r} needs a ts_local column in the results.")
        # assign() returns a new frame: the caller's `results` gains no column.
        frame = frame.assign(**{key: getattr(frame["ts_local"].dt, key)})

    # The rows left after these two cuts are what `n` and `n_missing_forecast` add up to,
    # in the whole table and in every group.
    frame = _without_quality(frame, exclude_quality)
    frame = frame.loc[frame["y"].notna()]
    if frame.empty:
        raise ValueError(
            "Nothing to score: every row has a missing actual or an excluded quality code."
        )

    quantiles = {quantile_level(c): c for c in frame.columns if quantile_level(c) is not None}
    # By level, lowest first, whatever the order of the columns in the results. This fixes
    # the order of the pinball columns, and of the coverage and width columns after them
    # (the widest interval first).
    quantiles = dict(sorted(quantiles.items()))
    if not keys:
        return pd.DataFrame([_summary(frame, quantiles)], index=["all"])
    # groupby sorts the groups by their key, which fixes the order of the rows. With
    # dropna=False the rows whose key is None or NaN are scored together, in a group of
    # their own; left to its default, groupby would drop them without a word.
    rows = [
        dict(zip(keys, key, strict=True)) | _summary(group, quantiles)
        for key, group in frame.groupby(keys, dropna=False)
    ]
    return pd.DataFrame(rows).set_index(keys)


def skill(
    results: pd.DataFrame,
    baseline_results: pd.DataFrame,
    metric: str = "mae",
    *,
    exclude_quality: Sequence[str] = (),
) -> float:
    """Skill of a model against a baseline: 1 - error(model) / error(baseline).

    1 is a perfect forecast, 0 is no better than the baseline, negative is worse than it.
    An error of 600 MW means little by itself; that it is 40 % smaller than what "same
    hour yesterday" achieves on the same hours means a lot.

    Both errors are computed on the same hours: the timestamps for which the actual, the
    model's forecast and the baseline's forecast are all present. Without that, a model
    that skips the difficult hours would look better than it is. `metric` is "mae",
    "rmse" or "mape". The result is NaN when the baseline's error is exactly zero.

    `exclude_quality` leaves out the hours whose `quality` is listed, as score() does; the
    baseline loses the same hours when the two tables are matched, so it needs no quality
    column. So skill(results, baseline, exclude_quality=codes) describes the same hours as
    score(results, exclude_quality=codes), as long as the baseline has a forecast for each
    and the model's quantile columns, if it has any, have no gaps: where one of them is
    missing, score() drops the row (and counts it in n_missing_forecast) while skill()
    keeps it, because skill() looks at `yhat` only.
    """
    measures = {"mae": mae, "rmse": rmse, "mape": mape}
    if metric not in measures:
        raise ValueError(f"metric must be one of {sorted(measures)}, got {metric!r}.")
    for name, frame in (("results", results), ("baseline_results", baseline_results)):
        _require_columns(frame, ["ts_utc", "y", "yhat"])
        if frame["ts_utc"].duplicated().any():
            raise ValueError(
                f"{name} has several forecasts for the same hour (overlapping test windows?). "
                "skill() compares hour by hour: keep one forecast per timestamp, for "
                "example by filtering on horizon_h."
            )
    results = _without_quality(results, exclude_quality)
    # merge keeps the hours that both tables hold and no other. The actual is taken from
    # `results`; the baseline's own `y` is not read.
    both = results[["ts_utc", "y", "yhat"]].merge(
        baseline_results[["ts_utc", "yhat"]], on="ts_utc", suffixes=("", "_baseline")
    )
    # Of those, only the hours with an actual and with both forecasts.
    both = both.dropna()
    if both.empty:
        raise ValueError("The two result tables have no scored hour in common.")
    baseline_error = measures[metric](both["y"], both["yhat_baseline"])
    if baseline_error == 0:
        return float("nan")
    return 1 - measures[metric](both["y"], both["yhat"]) / baseline_error


def _summary(rows: pd.DataFrame, quantiles: dict[float, str]) -> dict[str, float]:
    """Every measure for one group of rows (their actuals are known to be present).

    `quantiles` maps a level to the name of its column, lowest level first.
    """
    # A row is scored only if its point forecast and every quantile are there.
    scored = rows.loc[rows[["yhat", *quantiles.values()]].notna().all(axis=1)]
    y, yhat = scored["y"], scored["yhat"]
    summary = {
        "n": len(scored),
        "n_missing_forecast": len(rows) - len(scored),
        "mae": mae(y, yhat),
        "rmse": rmse(y, yhat),
        "mape_pct": mape(y, yhat),
        "bias": bias(y, yhat),
    }
    for level, column in quantiles.items():
        summary[f"pinball_{level:g}"] = pinball_loss(y, scored[column], level)
    for level, column in quantiles.items():
        # The partner of the 0.05 quantile is the 0.95 one: together they bound the central
        # 90 % of the forecast distribution.
        # 1 - level is rounded before it is looked up because floats do not always
        # subtract cleanly: 1 - 0.07 is 0.9299999999999999, not the 0.93 that the name
        # q0.93 gives. Nine decimals undo that and keep any level written with up to nine.
        partner = quantiles.get(round(1 - level, 9))
        if level < 0.5 and partner is not None:
            # The share between the two quantiles, in percent: 90 for 0.05 and 0.95. For
            # 0.013 and 0.987 the name ends in 97.4, not in 97.39999999999999.
            nominal = f"{round(100 * (1 - 2 * level), 6):g}"
            summary[f"coverage_{nominal}"] = coverage(y, scored[column], scored[partner])
            summary[f"width_{nominal}"] = mean_width(scored[column], scored[partner])
    return summary


def _without_quality(results: pd.DataFrame, exclude_quality: str | Sequence[str]) -> pd.DataFrame:
    """The rows of `results` whose quality is not one of `exclude_quality` (a code or a list)."""
    excluded = [exclude_quality] if isinstance(exclude_quality, str) else list(exclude_quality)
    if not excluded:
        return results
    if "quality" not in results.columns:
        raise ValueError("exclude_quality needs a quality column in the results.")
    return results.loc[~results["quality"].isin(excluded)]


def _require_columns(results: pd.DataFrame, columns: Sequence[str]) -> None:
    """Fail early, and say why, when a frame is not a table of backtest results."""
    missing = [column for column in columns if column not in results.columns]
    if missing:
        raise ValueError(
            f"Expected a table as returned by backtest(), but the columns {missing} are missing."
        )


def _as_arrays(*inputs: ArrayLike) -> list[np.ndarray]:
    """The inputs as float arrays of one common shape.

    Converting to plain arrays first is what makes the pairing positional. Two pandas
    Series would otherwise be matched on their index labels, and a label present in only
    one of them would quietly become a NaN.
    """
    arrays = [np.asarray(values, dtype=float) for values in inputs]
    if len({array.shape for array in arrays}) > 1:
        raise ValueError(
            f"The inputs must have the same shape, got {[array.shape for array in arrays]}."
        )
    return arrays


def _mean(values: np.ndarray) -> float:
    """Mean as a plain float; NaN (and no numpy warning) when there is nothing to average."""
    return float(values.mean()) if values.size else float("nan")
