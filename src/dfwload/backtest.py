# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Rolling-origin backtesting: replay the past without letting the future in.

A backtest answers "how good would my forecasts have been?". It pretends, again and
again, that it is some moment in the past (the origin), lets a model forecast the
hours that followed, and compares the forecasts with what then happened.

The comparison is only worth something if the model saw nothing it could not have
known at the origin. That is easy to get wrong by accident: a lag that reaches into
the test window, a scaler fitted on all the data, the day's actual temperature (ERA5
reanalysis) used as if it had been a forecast. So this module does the slicing, and a
model only ever receives two frames:

    history   every column of the rows whose hour starts before the origin
    future    the hours to forecast: their timestamps, plus only the columns the
              caller names in `known_future`

The target, and every other column of the hours being forecast, never leave this
module. Nothing here knows about any particular model: whatever has `fit(history)`
and `predict(history, future)` can be backtested (see `Model`).

What the slicing cannot see is how a column was made. A feature computed over the
whole table beforehand (a centred rolling mean, a back-fill, a lag of the target
that is then listed in `known_future`) can carry later hours into earlier rows.
Build such features inside the model, from `history`.

This module reads and writes no file, and no command runs it: `backtest` is called
from a notebook or a script with a table that is already in memory. For this project
that is data/processed/dataset_hourly.parquet, which `uv run dfwload build` makes
(DETAILS.md, "What is where", lists its columns). The harness cuts and counts on
instants in UTC, and an hour is named by its START. Lead times, histories and
horizons are counted in elapsed hours; the local calendar comes in where
`operating_day_folds` cuts the test windows at local midnights.

The harness reads no clock and draws no random number. The same data, the same
folds and a model that answers the same way give the same table of results, row
for row. `backtest` calls fit() on the model object it is given, not on a copy,
so what fit() leaves in the object is still there when the run ends, and when the
same object is backtested again. The harness sets no random seed: a model that
draws random numbers gives the same results twice only if it fixes a seed of its
own.

DETAILS.md, "The backtest harness", describes the calls and the result table and has
a run to try; "Yardsticks" gives figures measured with this harness.
tests/test_backtest.py pins the behaviour on made-up data.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Protocol, Self

import numpy as np
import pandas as pd

from dfwload import config

# The step of the data: each row is one hour. `train_hours`, `step` and `horizon_h` are
# counted in these elapsed hours, as the lead time is, never in hours of the wall clock.
HOUR = pd.Timedelta(hours=1)

# The name of a quantile column: q, then the level written as 0 and its decimals, as in
# q0.05, q0.5 or q0.95. quantile_level() reads the level from it.
_QUANTILE_NAME = re.compile(r"q(0\.\d+)")


@dataclass(frozen=True)
class Fold:
    """One forecasting exercise: at `origin`, forecast the hours in [test_start, test_end).

    All three are UTC timestamps. The model may use the hours that start before `origin`;
    with hourly rows and an origin on the hour, those are the hours that are over by then.
    Hours between `origin` and `test_start` (the lead time) are neither shown to the model
    nor scored: at the origin they have not happened yet, and nobody asked for them.

    `operating_day_folds` builds the day-ahead case. Other designs (a week ahead, several
    horizons from one origin) are a list of hand-made folds.
    """

    origin: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def __post_init__(self) -> None:
        for name in ("origin", "test_start", "test_end"):
            moment = pd.Timestamp(getattr(self, name))
            if moment.tz is None:
                raise ValueError(
                    f"Fold.{name} = {moment} has no time zone. A fold is made of instants: "
                    "pass tz-aware timestamps such as pd.Timestamp('2025-03-09 06:00', tz='UTC')."
                )
            # The class is frozen, so this is the one way to store the value converted to UTC.
            object.__setattr__(self, name, moment.tz_convert("UTC"))
        if not self.origin <= self.test_start < self.test_end:
            raise ValueError(
                f"A fold needs origin <= test_start < test_end, but got origin={self.origin}, "
                f"test_start={self.test_start}, test_end={self.test_end}. An origin after "
                "test_start would show the model part of what it is asked to forecast."
            )


class Model(Protocol):
    """What backtest() asks of a model. Any object with these two methods will do.

    The two steps are kept apart so that a backtest can refit rarely (fitting may be slow)
    and still forecast every fold from up-to-date history.
    """

    def fit(self, history: pd.DataFrame) -> Self:
        """Learn whatever the model needs from `history`, then return the model itself.

        `history` holds every column, target included, for the hours that start before the
        fold's origin.
        """

    def predict(
        self, history: pd.DataFrame, future: pd.DataFrame
    ) -> Sequence[float] | np.ndarray | pd.Series | pd.DataFrame:
        """Forecast every row of `future`, in the same order.

        `history` is handed over again and can be more recent than at the last fit(): take
        lags from it. `future` holds the timestamps to forecast and the `known_future`
        columns, nothing else. Return point forecasts as a 1-D array or Series, or a
        DataFrame with a "yhat" column and, if the model gives intervals, quantile columns
        named like "q0.05" and "q0.95".
        """


def operating_day_folds(
    first_day: str | date,
    last_day: str | date,
    *,
    lead_hours: int = 0,
    tz: str = config.LOCAL_TZ,
) -> list[Fold]:
    """One fold per local calendar day from `first_day` to `last_day`, both included.

    The test window of a fold is one whole local day, midnight to midnight, because that is
    the unit grid operators plan in and day-ahead forecasts are judged on. Measured in
    elapsed hours such a day lasts 23 hours when the clocks go forward in March and 25 when
    they go back in November, so the windows are cut at local midnights, not every 24 hours.

    The origin is the local midnight that starts the day, minus `lead_hours`. The default 0
    is the easy case, and a little too kind: the model knows the load right up to midnight.
    `lead_hours=10` imitates a forecast issued at 14:00 the day before, which is closer to
    how day-ahead forecasts are made. The lead is counted in elapsed hours.

    `first_day` and `last_day` are calendar days of the zone `tz`, given as text such as
    '2026-01-31' or as dates; a value with a time zone, or with a time of day other than
    midnight, is refused. The folds come back in time order, and their three times are
    UTC instants.
    """
    first, last = _as_day(first_day), _as_day(last_day)
    if last < first:
        raise ValueError(f"last_day ({last.date()}) is before first_day ({first.date()}).")
    if lead_hours < 0:
        raise ValueError(
            f"lead_hours must be 0 or more, got {lead_hours}: a negative lead would put the "
            "origin inside the day being forecast."
        )
    # One midnight more than there are days. Each day ends at the midnight that starts the
    # next one, so consecutive windows share an edge: no hour is left out or used twice.
    days = pd.date_range(first, last + pd.Timedelta(days=1), freq="D")
    # tz_localize refuses a midnight that the clock of the zone skips or shows twice.
    # With the default zone that cannot happen: US Central time changes its clocks at
    # 02:00.
    midnights = days.tz_localize(tz).tz_convert("UTC")
    lead = pd.Timedelta(hours=lead_hours)
    return [
        Fold(origin=start - lead, test_start=start, test_end=end)
        for start, end in pairwise(midnights)
    ]


def backtest(
    data: pd.DataFrame,
    model: Model,
    folds: Iterable[Fold],
    *,
    target: str = "load_mw",
    time_col: str = "ts_utc",
    known_future: Sequence[str] = (),
    refit_every: int = 1,
    train_hours: int | None = None,
) -> pd.DataFrame:
    """Run `model` over `folds` and return its forecasts next to what really happened.

    For every fold the model gets `history` (all columns of the rows before the origin,
    or only the last `train_hours` hours of them) and `future` (the timestamps of the test
    window plus the `known_future` columns). A calendar column such as a holiday flag
    really is known in advance. An actual (reanalysis) weather column is not: listing it
    assumes a perfect weather forecast, which flatters the scores, so it has to be asked
    for by name.

    fit() is called on the first fold and then on every `refit_every`-th one (7 with daily
    folds means a weekly refit). predict() is called on every fold with fresh history, so
    lags stay current even when the fitted parameters are a few days old.

    The result has one row per forecast hour:

        fold        position of the fold in `folds`, counted from 0
        origin      when the forecast was made (UTC)
        ts_utc      start of the forecast hour (UTC)
        ts_local    the same instant in local time, if the data has that column
        step        1 + whole hours from the start of the test window (the row number
                    when no hour is missing)
        horizon_h   hours from the origin to the END of the forecast hour
        y           the actual value (NaN where the data has none)
        yhat        the point forecast
        q...        quantile forecasts, if the model returned any
        quality     the data's quality flag for that hour, if it has one

    A test window that the data covers only in part (the last, unfinished day) yields rows
    for the hours that exist. A window without any rows is an error, as is a fold without
    history.

    `data` is hourly: each row is one hour, named in `time_col` by the UTC instant at which
    it starts. The rows must be in time order with no hour twice (_checked_times); an hour
    may be missing. `train_hours` is counted in elapsed hours back from the origin.

    The rows of the result are in the order of the folds and, within a fold, of the data,
    and the index counts them from 0. The hour is named ts_utc in the result whatever
    `time_col` is called in the data (metrics.skill matches two tables on that name).
    step is a whole number and horizon_h a float; y, yhat and the quantiles are in the
    unit of the target. Quantile columns come lowest level first.
    """
    times = _checked_times(data, time_col)
    folds = _checked_folds(folds)
    if refit_every < 1:
        raise ValueError(
            f"refit_every must be 1 or more, got {refit_every}. To fit only once, pass a "
            "number at least as large as the number of folds."
        )
    # All a model may see of the hours it forecasts. The target is not in this frame, so no
    # slip further down can hand it over.
    known_ahead = data[_future_columns(data, target, time_col, known_future)]

    pieces = []
    for number, fold in enumerate(folds):
        where = f"Fold {number} (origin {fold.origin})"
        # Both cuts take their first instant and leave out their last: the history is
        # [history_start, origin) and the test window [test_start, test_end).
        history_start = times.iloc[0] if train_hours is None else fold.origin - train_hours * HOUR
        history_rows = _rows(times, history_start, fold.origin)
        test_rows = _rows(times, fold.test_start, fold.test_end)
        test = data.iloc[test_rows]  # holds the answers: never given to the model
        if data.iloc[history_rows].empty:
            raise ValueError(
                f"{where} has no history: the data has no rows in [{history_start}, "
                f"{fold.origin}). It starts at {times.iloc[0]}. Start the folds later, or "
                "check train_hours."
            )
        if test.empty:
            raise ValueError(
                f"{where} has nothing to forecast: the data has no rows in its test window "
                f"[{fold.test_start}, {fold.test_end}). It covers {times.iloc[0]} to "
                f"{times.iloc[-1]}."
            )

        # Every call below gets frames of its own, cut fresh. pandas copies a slice the
        # moment it is modified (copy-on-write), so a model can add columns or overwrite
        # values freely: neither `data` nor the frames of another call change.
        refitted = number % refit_every == 0
        if refitted:
            # What fit() returns is not used: the model object itself has to keep what it
            # learned, because predict() is called on that same object.
            model.fit(data.iloc[history_rows])
        prediction = model.predict(data.iloc[history_rows], known_ahead.iloc[test_rows])
        forecast = _checked_forecast(
            prediction,
            known_ahead.iloc[test_rows],
            time_col,
            where,
            refitted=refitted,
            lead=fold.test_start > fold.origin,
        )

        # The columns of the result, in the order of the docstring. Each is one value for
        # the whole fold or a Series that carries the row labels of `data`, and pandas
        # sets Series side by side by label: this is why _checked_forecast puts those
        # labels on the forecast.
        columns = {"fold": number, "origin": fold.origin, "ts_utc": test[time_col]}
        if "ts_local" in data.columns:
            columns["ts_local"] = test["ts_local"]
        # Counted from the clock, not from the rows: an hour missing from the data must not
        # make every later hour of the window look one step closer.
        columns["step"] = (test[time_col] - fold.test_start) // HOUR + 1
        columns["horizon_h"] = (test[time_col] + HOUR - fold.origin) / HOUR
        columns["y"] = test[target]
        columns.update(forecast.items())
        if "quality" in data.columns:
            columns["quality"] = test["quality"]
        pieces.append(pd.DataFrame(columns))
    return pd.concat(pieces, ignore_index=True)


def quantile_level(column: object) -> float | None:
    """The quantile a column holds, read from its name: 0.05 for "q0.05", None otherwise."""
    # The pattern also matches q0.0, but a level of 0 is no quantile: metrics.pinball_loss
    # needs a level strictly between 0 and 1.
    match = _QUANTILE_NAME.fullmatch(column) if isinstance(column, str) else None
    if match is None or float(match.group(1)) == 0:
        return None
    return float(match.group(1))


# --- the fine print: checks that turn silent mistakes into clear errors -------------------


def _as_day(value: str | date) -> pd.Timestamp:
    """A calendar day as a tz-naive midnight.

    Values that carry a time of day or a time zone are refused: which local day they mean
    would be a guess.
    """
    day = pd.Timestamp(value)
    if day.tz is not None or day != day.normalize():
        raise ValueError(f"{value!r} is not a plain calendar day such as '2025-03-09'.")
    return day


def _checked_times(data: pd.DataFrame, time_col: str) -> pd.Series:
    """The time column, once it is known to be safe to slice on.

    Everything in backtest() rests on "before the origin" having one meaning. That needs
    instants rather than wall-clock times (local time repeats an hour every autumn), in
    time order, each appearing once.
    """
    if time_col not in data.columns:
        raise ValueError(
            f"The data has no column {time_col!r}. If the timestamps are the index, call "
            "data.reset_index() first."
        )
    times = data[time_col]
    if not isinstance(times.dtype, pd.DatetimeTZDtype) or str(times.dt.tz) != "UTC":
        raise ValueError(
            f"Column {time_col!r} must hold tz-aware UTC timestamps, but its dtype is "
            f"{times.dtype}. Use .dt.tz_convert('UTC') on tz-aware values, or "
            ".dt.tz_localize('UTC') on naive values that are already in UTC."
        )
    if data.empty:
        raise ValueError("The data has no rows.")
    if times.isna().any():
        raise ValueError(f"Column {time_col!r} has missing timestamps (NaT).")
    if times.duplicated().any():
        raise ValueError(
            f"Column {time_col!r} has duplicate timestamps, the first one being "
            f"{times[times.duplicated()].iloc[0]}. Every hour must appear exactly once."
        )
    if not times.is_monotonic_increasing:
        raise ValueError(
            f"Column {time_col!r} is not in time order. Sort the data first: "
            f"data.sort_values({time_col!r}, ignore_index=True)."
        )
    return times


def _checked_folds(folds: Iterable[Fold]) -> list[Fold]:
    """The folds as a list, in an order that cannot leak."""
    folds = list(folds)
    if not folds:
        raise ValueError("No folds were given.")
    if not all(isinstance(fold, Fold) for fold in folds):
        raise TypeError("folds must be Fold objects, for example from operating_day_folds().")
    origins = [fold.origin for fold in folds]
    if origins != sorted(origins):
        raise ValueError(
            "The folds are not in time order. A model fitted at a later origin would then "
            "be reused for an earlier fold, forecasting hours it was trained on. Sort them: "
            "sorted(folds, key=lambda fold: fold.origin)."
        )
    return folds


def _future_columns(
    data: pd.DataFrame, target: str, time_col: str, known_future: Sequence[str]
) -> list[str]:
    """The columns of the test window that the model is allowed to see.

    The timestamps come first (time_col, then ts_local if the data has it), then the
    known_future columns that are not among them, in the order given.
    """
    if target not in data.columns:
        raise ValueError(f"The data has no target column {target!r}.")
    known_future = [known_future] if isinstance(known_future, str) else list(known_future)
    if target in known_future:
        raise ValueError(
            f"{target!r} is the target. It cannot be listed in known_future: that would "
            "hand the model the answers."
        )
    unknown = [column for column in known_future if column not in data.columns]
    if unknown:
        raise ValueError(f"known_future names columns that are not in the data: {unknown}.")
    columns = [time_col, "ts_local"] if "ts_local" in data.columns else [time_col]
    return columns + [column for column in known_future if column not in columns]


def _rows(times: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> slice:
    """Positions of the rows with start <= time < end.

    `times` is sorted, so these rows form one block and two binary searches find its edges.
    Cutting by position costs next to nothing, where a boolean mask would copy years of
    history on every fold.
    """
    return slice(times.searchsorted(start, side="left"), times.searchsorted(end, side="left"))


def _checked_forecast(
    prediction: object,
    future: pd.DataFrame,
    time_col: str,
    where: str,
    *,
    refitted: bool,
    lead: bool,
) -> pd.DataFrame:
    """What predict() returned, as float columns (yhat, then quantiles) on the index of `future`.

    Raises, naming the fold, when the return value cannot be matched with certainty to the
    hours that were to be forecast. Scoring a forecast against the wrong hour would not
    crash anything; it would just quietly give wrong numbers. `refitted` (fit() was called
    on this fold's history) and `lead` (the fold has a lead time) say which of the usual
    slips the message should point out.
    """
    if isinstance(prediction, pd.DataFrame):
        if "yhat" not in prediction.columns:
            raise ValueError(
                f"{where}: predict() returned a DataFrame without a 'yhat' column. Its "
                f"columns are {list(prediction.columns)}."
            )
        quantiles = [c for c in prediction.columns if quantile_level(c) is not None]
        keep = ["yhat", *sorted(quantiles, key=quantile_level)]
        # Columns that came with `future` are ignored (a model may return `future` with
        # forecasts added). Anything else is probably a quantile under another name, which
        # would otherwise be dropped without a word.
        stray = [c for c in prediction.columns if c not in keep and c not in future.columns]
        if stray:
            raise ValueError(
                f"{where}: predict() returned columns the harness cannot use: {stray}. "
                "Besides 'yhat' it keeps quantile columns, named like 'q0.05' or 'q0.95'."
            )
        forecast = prediction[keep]
    elif isinstance(prediction, pd.Series):
        forecast = prediction.to_frame("yhat")
    else:
        values = np.asarray(prediction)
        if values.ndim != 1:
            raise ValueError(
                f"{where}: predict() must return a 1-D array, a Series, or a DataFrame "
                f"with a 'yhat' column. It returned {type(prediction).__name__} of shape "
                f"{values.shape}."
            )
        forecast = pd.DataFrame({"yhat": values})

    if len(forecast) != len(future):
        raise ValueError(
            f"{where}: predict() returned {len(forecast)} values for {len(future)} hours. "
            "It must return one forecast per row of `future`, in the same order."
        )
    if not _lines_up(forecast.index, future, time_col):
        naive = isinstance(forecast.index, pd.DatetimeIndex) and forecast.index.tz is None
        keep_the_zone = (
            "Keep the time zone on the labels (.values, .dt.tz_convert(None) and "
            ".dt.tz_localize(None) drop it)."
        )
        if naive and _naive_lines_up(forecast.index, future[time_col]):
            raise ValueError(
                f"{where}: the index of what predict() returned does not match the hours to "
                "forecast, because its labels carry no time zone: its first label is "
                f"{forecast.index[0]}, and the first hour to forecast is "
                f"{future[time_col].iloc[0]}. {keep_the_zone}"
            )
        slips = []
        if not refitted:
            slips.append(
                " This fold reuses a model fitted on an earlier fold (refit_every > 1), so "
                "predict() must forecast from the end of the history it is given, not from "
                "the end of the data the model was last fitted on."
            )
        if lead:
            slips.append(
                " This fold has a lead time, so predict() must forecast the rows of `future` "
                "starting at its first row, not the hours that follow the origin."
            )
        if naive:
            slips.append(f" The labels also carry no time zone. {keep_the_zone}")
        raise ValueError(
            f"{where}: the index of what predict() returned does not match the hours to "
            f"forecast. Its first label is {forecast.index[0]}, but the first hour to "
            f"forecast is {future[time_col].iloc[0]}: the forecast appears to be for other "
            f"hours, or in another order.{''.join(slips)} A plain array is the right return "
            "only for a forecast whose labels carry no meaning; these labels show a "
            "mismatch, which dropping them would hide, not mend."
        )
    try:
        forecast = forecast.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{where}: predict() returned values that are not numbers.") from error
    return forecast.set_axis(future.index)


def _lines_up(index: pd.Index, future: pd.DataFrame, time_col: str) -> bool:
    """Whether the labels on a returned forecast agree, row for row, with `future`.

    Three labellings are accepted: the index of `future` itself, the timestamps being
    forecast (what statsmodels returns for a series indexed by time) and a plain 0..n-1
    range (a freshly built Series or DataFrame, which carries no information to check).
    """
    if index.equals(future.index) or index.equals(pd.RangeIndex(len(future))):
        return True
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        return bool((index == pd.DatetimeIndex(future[time_col])).all())
    return False


def _naive_lines_up(index: pd.DatetimeIndex, times: pd.Series) -> bool:
    """Whether labels without a time zone are the hours of `times` with the zone dropped.

    Dropping the zone keeps one of two clocks: .dt.tz_convert(None) and .values keep the
    UTC clock, .dt.tz_localize(None) keeps the local wall clock.
    """
    utc_clock = times.dt.tz_convert(None)
    wall_clock = times.dt.tz_convert(config.LOCAL_TZ).dt.tz_localize(None)
    return any(bool((index == pd.DatetimeIndex(clock)).all()) for clock in (utc_clock, wall_clock))
