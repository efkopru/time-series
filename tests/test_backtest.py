"""The backtesting harness, checked on synthetic data.

In every frame built here load_mw is simply the row number. Wherever a value turns up,
it says which hour it came from, so a leak would show as a plain number.
"""

from __future__ import annotations

import dataclasses
from datetime import date
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from dfwload.backtest import Fold, backtest, operating_day_folds, quantile_level

# Any warning (pandas deprecations included) fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

HOUR = pd.Timedelta(hours=1)
CHICAGO = "America/Chicago"
RESULT_COLUMNS = ["fold", "origin", "ts_utc", "ts_local", "step", "horizon_h", "y", "yhat"]


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def make_data(start: str = "2025-03-01 00:00", hours: int = 24 * 16) -> pd.DataFrame:
    """An hourly frame laid out like the real dataset. The default spans 9 March 2025."""
    ts_utc = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "ts_utc": ts_utc,
            "ts_local": ts_utc.tz_convert(CHICAGO),
            "load_mw": np.arange(hours, dtype=float),
            "quality": "ok",
            "temp_c": np.arange(hours, dtype=float) / 10,
            "wind_ms": 5.0,
        }
    )


def window(data: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows with start <= ts_utc < end, picked the slow and obvious way."""
    return data[(data["ts_utc"] >= start) & (data["ts_utc"] < end)]


class Spy:
    """Remembers every frame the harness hands over, and forecasts zero."""

    def __init__(self) -> None:
        self.fit_histories: list[pd.DataFrame] = []
        self.predict_calls: list[tuple[pd.DataFrame, pd.DataFrame]] = []

    def fit(self, history: pd.DataFrame) -> Spy:
        self.fit_histories.append(history)
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        self.predict_calls.append((history, future))
        return np.zeros(len(future))


class Answers:
    """A model whose forecast is whatever the given function makes of (history, future)."""

    def __init__(self, answer) -> None:
        self.answer = answer

    def fit(self, history: pd.DataFrame) -> Answers:
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame):
        return self.answer(history, future)


def constant(history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
    return np.full(len(future), 7.0)


# --- folds ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "start_utc", "end_utc", "hours"),
    [
        ("2025-03-09", "2025-03-09 06:00", "2025-03-10 05:00", 23),  # clocks go forward
        ("2025-11-02", "2025-11-02 05:00", "2025-11-03 06:00", 25),  # clocks go back
        ("2025-07-15", "2025-07-15 05:00", "2025-07-16 05:00", 24),
    ],
)
def test_a_fold_covers_one_whole_local_day(day, start_utc, end_utc, hours):
    (fold,) = operating_day_folds(day, day)

    assert fold.test_start == utc(start_utc)
    assert fold.test_end == utc(end_utc)
    assert fold.test_end - fold.test_start == hours * HOUR
    assert fold.test_start.tz_convert(CHICAGO) == pd.Timestamp(day, tz=CHICAGO)
    assert fold.origin == fold.test_start
    assert {str(moment.tz) for moment in dataclasses.astuple(fold)} == {"UTC"}


def test_folds_tile_the_timeline_without_gap_or_overlap():
    folds = operating_day_folds("2025-01-01", "2025-12-31")

    assert len(folds) == 365
    assert folds[0].test_start == utc("2025-01-01 06:00")
    assert folds[-1].test_end == utc("2026-01-01 06:00")
    for earlier, later in pairwise(folds):
        assert earlier.test_end == later.test_start
    lengths = [(fold.test_end - fold.test_start) / HOUR for fold in folds]
    assert sorted(set(lengths)) == [23, 24, 25]
    assert lengths.count(23) == 1 and lengths.count(25) == 1
    assert sum(lengths) == 8760


def test_lead_hours_moves_only_the_origin():
    plain = operating_day_folds("2025-03-08", "2025-03-10")
    early = operating_day_folds("2025-03-08", "2025-03-10", lead_hours=10)

    for without, with_lead in zip(plain, early, strict=True):
        assert with_lead.test_start == without.test_start
        assert with_lead.test_end == without.test_end
        assert with_lead.origin == without.test_start - 10 * HOUR
    # 10 hours before midnight is 14:00 on the day before.
    assert early[0].origin.tz_convert(CHICAGO) == pd.Timestamp("2025-03-07 14:00", tz=CHICAGO)


def test_the_lead_is_counted_in_elapsed_hours_across_a_clock_change():
    # A lead under about 22 hours cannot tell elapsed hours from wall-clock hours, because
    # the clocks change at 02:00. At 34 hours the Sunday of the change lies in between.
    (spring,) = operating_day_folds("2025-03-10", "2025-03-10", lead_hours=34)
    (autumn,) = operating_day_folds("2025-11-03", "2025-11-03", lead_hours=34)
    assert spring.origin == utc("2025-03-08 19:00")  # 13:00 CST, not 14:00: Sunday had 23 hours
    assert autumn.origin == utc("2025-11-01 20:00")  # 15:00 CDT, not 14:00: Sunday had 25 hours


def test_days_can_be_given_as_text_dates_or_timestamps():
    from_text = operating_day_folds("2025-03-08", "2025-03-10")

    assert operating_day_folds(date(2025, 3, 8), pd.Timestamp("2025-03-10")) == from_text
    assert len(from_text) == 3


@pytest.mark.parametrize("bad_day", ["2025-03-09 05:00", pd.Timestamp("2025-03-09", tz="UTC")])
def test_a_day_with_a_time_or_a_zone_is_refused(bad_day):
    with pytest.raises(ValueError, match="plain calendar day"):
        operating_day_folds(bad_day, "2025-03-10")
    with pytest.raises(ValueError, match="plain calendar day"):
        operating_day_folds("2025-03-08", bad_day)


def test_fold_arguments_are_checked():
    with pytest.raises(ValueError, match="before first_day"):
        operating_day_folds("2025-03-10", "2025-03-09")
    with pytest.raises(ValueError, match="lead_hours must be 0 or more"):
        operating_day_folds("2025-03-09", "2025-03-10", lead_hours=-1)


def test_a_fold_cannot_have_its_origin_after_the_test_window_starts():
    start, end = utc("2025-03-09 06:00"), utc("2025-03-10 05:00")

    with pytest.raises(ValueError, match="origin <= test_start < test_end"):
        Fold(origin=start + HOUR, test_start=start, test_end=end)
    with pytest.raises(ValueError, match="origin <= test_start < test_end"):
        Fold(origin=start, test_start=start, test_end=start)
    with pytest.raises(ValueError, match="origin <= test_start < test_end"):
        Fold(origin=start, test_start=end, test_end=start)


def test_a_fold_needs_time_zones_and_stores_utc():
    with pytest.raises(ValueError, match="no time zone"):
        Fold(pd.Timestamp("2025-03-09 06:00"), utc("2025-03-09 06:00"), utc("2025-03-10 05:00"))

    local_midnight = pd.Timestamp("2025-03-09 00:00", tz=CHICAGO)
    fold = Fold(local_midnight, local_midnight, pd.Timestamp("2025-03-10 00:00", tz=CHICAGO))
    assert fold == Fold(utc("2025-03-09 06:00"), utc("2025-03-09 06:00"), utc("2025-03-10 05:00"))
    assert str(fold.origin.tz) == "UTC"


def test_a_fold_cannot_be_changed_once_made():
    (fold,) = operating_day_folds("2025-03-09", "2025-03-09")

    with pytest.raises(dataclasses.FrozenInstanceError):
        fold.origin = fold.origin + HOUR


# --- what the model is shown ---------------------------------------------------------------


def test_the_model_sees_the_past_and_only_the_future_columns_it_was_promised():
    data = make_data()
    folds = operating_day_folds("2025-03-08", "2025-03-10")
    spy = Spy()

    backtest(data, spy, folds, known_future=["temp_c"])

    assert len(spy.fit_histories) == len(spy.predict_calls) == 3
    calls = zip(folds, spy.fit_histories, spy.predict_calls, strict=True)
    for fold, fit_history, (history, future) in calls:
        hours_before_origin = int((fold.origin - data["ts_utc"].iloc[0]) / HOUR)
        for seen in (fit_history, history):
            # All of the past, every column of it, and not one hour more.
            pd.testing.assert_frame_equal(seen, data.iloc[:hours_before_origin])
            assert seen["ts_utc"].max() == fold.origin - HOUR
            assert seen["load_mw"].max() == hours_before_origin - 1
        # Of the hours to forecast: timestamps and the listed column. No target, no
        # quality flag, no other weather column.
        assert list(future.columns) == ["ts_utc", "ts_local", "temp_c"]
        expected = window(data, fold.test_start, fold.test_end)
        pd.testing.assert_frame_equal(future, expected[["ts_utc", "ts_local", "temp_c"]])


def test_nothing_but_timestamps_reaches_the_model_unless_listed():
    data = make_data()
    spy = Spy()

    backtest(data, spy, operating_day_folds("2025-03-08", "2025-03-08"))

    _, future = spy.predict_calls[0]
    assert list(future.columns) == ["ts_utc", "ts_local"]


def test_with_a_lead_time_the_hours_up_to_the_test_window_stay_hidden():
    data = make_data()
    folds = operating_day_folds("2025-03-08", "2025-03-09", lead_hours=10)
    spy = Spy()

    results = backtest(data, spy, folds)

    for fold, fit_history, (history, future) in zip(
        folds, spy.fit_histories, spy.predict_calls, strict=True
    ):
        assert fit_history["ts_utc"].max() == fold.test_start - 11 * HOUR
        assert history["ts_utc"].max() == fold.test_start - 11 * HOUR
        assert future["ts_utc"].min() == fold.test_start
    first_day = results[results["fold"] == 0]
    assert first_day["step"].tolist() == list(range(1, 25))
    assert first_day["horizon_h"].tolist() == list(range(11, 35))
    assert (first_day["origin"] == folds[0].test_start - 10 * HOUR).all()


def test_known_future_may_be_a_single_name():
    spy = Spy()

    backtest(
        make_data(), spy, operating_day_folds("2025-03-08", "2025-03-08"), known_future="temp_c"
    )

    assert list(spy.predict_calls[0][1].columns) == ["ts_utc", "ts_local", "temp_c"]


def test_other_column_names_and_data_without_local_time_or_quality():
    data = make_data().rename(columns={"ts_utc": "when", "load_mw": "demand"})
    data = data.drop(columns=["ts_local", "quality"])
    spy = Spy()

    results = backtest(
        data, spy, operating_day_folds("2025-03-08", "2025-03-08"), target="demand", time_col="when"
    )

    assert list(spy.predict_calls[0][1].columns) == ["when"]
    assert list(results.columns) == ["fold", "origin", "ts_utc", "step", "horizon_h", "y", "yhat"]
    assert results["y"].tolist() == data["demand"].iloc[174:198].tolist()


class Vandal:
    """Overwrites everything it is handed, in fit() and in predict()."""

    def __init__(self) -> None:
        self.received: list[tuple[pd.DataFrame, pd.DataFrame]] = []

    @staticmethod
    def wreck(frame: pd.DataFrame) -> None:
        try:
            frame["temp_c"].to_numpy()[:] = -99.0  # straight into the shared memory
        except ValueError:
            pass  # pandas hands out read-only arrays, so this attempt fails loudly
        for column in list(frame.columns):
            frame[column] = frame[column].iloc[0]
        frame.iloc[-1, 0] = frame.iloc[0, 0]
        frame.loc[frame.index[0], "temp_c"] = -1.0
        frame["scribble"] = 1.0
        del frame["ts_local"]
        frame.index = pd.RangeIndex(100, 100 + len(frame))

    def fit(self, history: pd.DataFrame) -> Vandal:
        self.wreck(history)
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        self.received.append((history.copy(), future.copy()))
        hours = len(future)
        self.wreck(history)
        self.wreck(future)
        return np.zeros(hours)


def test_a_model_that_overwrites_its_inputs_cannot_touch_the_callers_data():
    data = make_data()
    untouched = data.copy(deep=True)
    folds = operating_day_folds("2025-03-08", "2025-03-10")
    vandal = Vandal()

    results = backtest(data, vandal, folds, known_future=["temp_c"])

    pd.testing.assert_frame_equal(data, untouched)
    # Each call got clean frames, whatever happened to those of earlier calls.
    for fold, (history, future) in zip(folds, vandal.received, strict=True):
        pd.testing.assert_frame_equal(
            history, window(untouched, untouched["ts_utc"].iloc[0], fold.origin)
        )
        expected = window(untouched, fold.test_start, fold.test_end)
        pd.testing.assert_frame_equal(future, expected[["ts_utc", "ts_local", "temp_c"]])
    # And the result was assembled from the caller's data, not from the model's frames.
    scored = window(untouched, folds[0].test_start, folds[-1].test_end)
    assert results["ts_utc"].tolist() == scored["ts_utc"].tolist()
    assert results["y"].tolist() == scored["load_mw"].tolist()


# --- fitting schedule and training window --------------------------------------------------


@pytest.mark.parametrize(
    ("refit_every", "refitted_folds"),
    [(1, [0, 1, 2, 3, 4, 5, 6]), (3, [0, 3, 6]), (7, [0]), (100, [0])],
)
def test_refit_every_sets_which_folds_fit_again(refit_every, refitted_folds):
    folds = operating_day_folds("2025-03-06", "2025-03-12")
    spy = Spy()

    backtest(make_data(), spy, folds, refit_every=refit_every)

    fitted_until = [history["ts_utc"].max() for history in spy.fit_histories]
    assert fitted_until == [folds[number].origin - HOUR for number in refitted_folds]
    # predict() runs on every fold, always with history right up to that fold's origin.
    predicted_from = [history["ts_utc"].max() for history, _ in spy.predict_calls]
    assert predicted_from == [fold.origin - HOUR for fold in folds]


def test_refit_every_below_one_is_refused():
    with pytest.raises(ValueError, match="refit_every must be 1 or more"):
        backtest(make_data(), Spy(), operating_day_folds("2025-03-08", "2025-03-08"), refit_every=0)


def test_a_model_whose_fit_returns_nothing_still_works():
    class Forgetful(Spy):
        def fit(self, history):
            super().fit(history)

    results = backtest(make_data(), Forgetful(), operating_day_folds("2025-03-08", "2025-03-09"))

    assert len(results) == 24 + 23


def test_train_hours_keeps_only_the_most_recent_history():
    folds = operating_day_folds("2025-03-08", "2025-03-10", lead_hours=10)
    spy = Spy()

    backtest(make_data(), spy, folds, train_hours=48)

    for fold, fit_history, (history, _) in zip(
        folds, spy.fit_histories, spy.predict_calls, strict=True
    ):
        for seen in (fit_history, history):
            assert len(seen) == 48
            assert seen["ts_utc"].min() == fold.origin - 48 * HOUR
            assert seen["ts_utc"].max() == fold.origin - HOUR


def test_train_hours_longer_than_the_data_gives_all_there_is():
    data = make_data()
    (fold,) = operating_day_folds("2025-03-03", "2025-03-03")
    spy = Spy()

    backtest(data, spy, [fold], train_hours=24 * 365)

    history, _ = spy.predict_calls[0]
    assert len(history) == 54  # 1 March 00:00 UTC up to local midnight on 3 March (06:00 UTC)
    assert history["ts_utc"].min() == data["ts_utc"].iloc[0]


# --- the result ----------------------------------------------------------------------------


def test_the_result_sets_each_forecast_beside_what_happened():
    data = make_data()
    gap = data["ts_utc"] == utc("2025-03-09 12:00")
    data.loc[gap, "load_mw"] = np.nan
    data.loc[gap, "quality"] = "missing"
    folds = operating_day_folds("2025-03-08", "2025-03-10")

    results = backtest(data, Answers(constant), folds)

    assert list(results.columns) == [*RESULT_COLUMNS, "quality"]
    assert results.index.equals(pd.RangeIndex(len(results)))
    assert results.groupby("fold").size().tolist() == [24, 23, 24]
    # Every hour of the three days exactly once, in order: no gap and no overlap.
    scored = window(data, folds[0].test_start, folds[-1].test_end).reset_index(drop=True)
    pd.testing.assert_series_equal(results["ts_utc"], scored["ts_utc"])
    pd.testing.assert_series_equal(results["ts_local"], scored["ts_local"])
    pd.testing.assert_series_equal(results["y"], scored["load_mw"], check_names=False)
    pd.testing.assert_series_equal(results["quality"], scored["quality"])
    assert results["y"].isna().sum() == 1
    assert (results["yhat"] == 7.0).all()

    short_day = results[results["fold"] == 1]
    assert (short_day["origin"] == folds[1].origin).all()
    assert short_day["step"].tolist() == list(range(1, 24))
    assert short_day["horizon_h"].tolist() == list(range(1, 24))
    assert str(results["origin"].dt.tz) == "UTC"


def test_step_counts_hours_from_the_start_of_the_window_even_past_a_missing_row():
    data = make_data()
    data = data[data["ts_utc"] != utc("2025-03-08 10:00")]  # the fifth hour of 8 March, local

    results = backtest(data, Answers(constant), operating_day_folds("2025-03-08", "2025-03-08"))

    assert results["step"].tolist() == [1, 2, 3, 4, *range(6, 25)]
    assert (results["step"] == results["horizon_h"]).all()  # without a lead the two agree
    assert results["step"].dtype == "int64"


def test_a_test_window_covered_only_in_part_gives_the_hours_that_exist():
    data = make_data()  # ends at 16 March 23:00 UTC, 19 hours into the local day

    results = backtest(data, Answers(constant), operating_day_folds("2025-03-15", "2025-03-16"))

    assert results.groupby("fold").size().tolist() == [24, 19]
    assert results["ts_utc"].iloc[-1] == data["ts_utc"].iloc[-1]


def test_folds_may_come_from_a_generator():
    folds = operating_day_folds("2025-03-08", "2025-03-09")

    results = backtest(make_data(), Answers(constant), (fold for fold in folds))

    assert results["fold"].unique().tolist() == [0, 1]


# --- what predict() may return -------------------------------------------------------------

ACCEPTED_ANSWERS = {
    "array": lambda history, future: np.arange(len(future), dtype=float),
    "list": lambda history, future: list(range(len(future))),
    "series on the index of future": lambda history, future: pd.Series(
        np.arange(len(future), dtype=float), index=future.index
    ),
    "series with a fresh index": lambda history, future: pd.Series(np.arange(len(future))),
    "series indexed by utc time": lambda history, future: pd.Series(
        np.arange(len(future), dtype=float), index=pd.DatetimeIndex(future["ts_utc"])
    ),
    "series indexed by local time": lambda history, future: pd.Series(
        np.arange(len(future), dtype=float), index=pd.DatetimeIndex(future["ts_local"])
    ),
    "frame with yhat": lambda history, future: pd.DataFrame({"yhat": np.arange(len(future))}),
    "future with yhat added": lambda history, future: future.assign(
        yhat=np.arange(len(future), dtype=float)
    ),
}


@pytest.mark.parametrize("answer", ACCEPTED_ANSWERS.values(), ids=ACCEPTED_ANSWERS.keys())
def test_forecasts_are_accepted_in_several_shapes(answer):
    folds = operating_day_folds("2025-03-08", "2025-03-09")

    results = backtest(make_data(), Answers(answer), folds, known_future=["temp_c"])

    assert list(results.columns) == [*RESULT_COLUMNS, "quality"]
    assert results["yhat"].dtype == float
    assert results["yhat"].tolist() == [*range(24), *range(23)]


def test_quantile_columns_are_carried_into_the_result_in_order_of_level():
    def answer(history, future):
        point = np.arange(len(future), dtype=float)
        return pd.DataFrame(
            {"q0.95": point + 2, "yhat": point, "q0.05": point - 1}, index=future.index
        )

    results = backtest(
        make_data(), Answers(answer), operating_day_folds("2025-03-08", "2025-03-08")
    )

    assert list(results.columns) == [*RESULT_COLUMNS, "q0.05", "q0.95", "quality"]
    assert (results["q0.95"] - results["yhat"] == 2).all()
    assert (results["yhat"] - results["q0.05"] == 1).all()


def shifted_by_the_lead(history, future):
    """The classic lead-time slip: forecasting from the origin, not from the test window."""
    first_hour_after_history = history["ts_utc"].iloc[-1] + HOUR
    index = pd.date_range(first_hour_after_history, periods=len(future), freq="h")
    return pd.Series(0.0, index=index)


REFUSED_ANSWERS = {
    "too short": (lambda history, future: np.zeros(len(future) - 1), "23 values for 24 hours"),
    "too long": (lambda history, future: np.zeros(len(future) + 1), "25 values for 24 hours"),
    "nothing": (lambda history, future: None, "must return a 1-D array"),
    "two-dimensional": (lambda history, future: np.zeros((len(future), 1)), r"shape \(24, 1\)"),
    "frame without yhat": (
        lambda history, future: pd.DataFrame({"forecast": np.zeros(len(future))}),
        "without a 'yhat' column",
    ),
    "frame with unknown columns": (
        lambda history, future: pd.DataFrame({"yhat": 0.0, "lower": -1.0}, index=future.index),
        r"cannot use: \['lower'\]",
    ),
    "series in another order": (
        lambda history, future: pd.Series(0.0, index=future.index[::-1]),
        "does not match the hours",
    ),
    "series for other hours": (shifted_by_the_lead, "does not match the hours"),
    "series with naive times": (
        lambda history, future: pd.Series(
            0.0, index=pd.DatetimeIndex(future["ts_utc"]).tz_localize(None)
        ),
        "does not match the hours.*carry no time zone",
    ),
    # The right hours, but the time zone dropped on the way (as Series.values also does).
    "series labelled with naive utc times": (
        lambda history, future: pd.Series(
            0.0, index=future["ts_utc"].dt.tz_convert(None).to_numpy()
        ),
        "does not match the hours.*carry no time zone",
    ),
    "text": (lambda history, future: ["high"] * len(future), "not numbers"),
}


@pytest.mark.parametrize(
    ("answer", "message"), REFUSED_ANSWERS.values(), ids=REFUSED_ANSWERS.keys()
)
def test_a_forecast_that_cannot_be_matched_to_the_hours_is_refused(answer, message):
    folds = operating_day_folds("2025-03-08", "2025-03-08", lead_hours=10)

    with pytest.raises(ValueError, match=message) as error:
        backtest(make_data(), Answers(answer), folds)

    assert "Fold 0 (origin 2025-03-07 20:00:00+00:00)" in str(error.value)


class FittedOnce:
    """Forecasts from the end of the data it was fitted on, as a statsmodels result does."""

    def fit(self, history: pd.DataFrame) -> FittedOnce:
        self.end = history["ts_utc"].iloc[-1] + HOUR
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        return pd.Series(0.0, index=pd.date_range(self.end, periods=len(future), freq="h"))


def test_a_forecast_for_other_hours_is_refused_with_its_first_hour_and_the_wanted_one():
    folds = operating_day_folds("2025-03-08", "2025-03-08", lead_hours=10)

    with pytest.raises(ValueError) as error:
        backtest(make_data(), Answers(shifted_by_the_lead), folds)

    message = str(error.value)
    assert "Its first label is 2025-03-07 20:00:00+00:00" in message  # the origin
    assert "the first hour to forecast is 2025-03-08 06:00:00+00:00" in message
    assert "This fold has a lead time" in message
    assert "refit_every" not in message  # this fold was fitted on the history it was given


def test_a_forecast_labelled_in_local_time_without_a_time_zone_is_told_just_that():
    # Wall-clock labels with the time zone dropped. They are the right hours, so the
    # message must not send the reader looking for a shift or a slip that is not there.
    folds = operating_day_folds("2025-03-08", "2025-03-08", lead_hours=10)

    def naive_local(history, future):
        return pd.Series(0.0, index=future["ts_local"].dt.tz_localize(None))

    with pytest.raises(ValueError) as error:
        backtest(make_data(), Answers(naive_local), folds)

    message = str(error.value)
    assert "its labels carry no time zone: its first label is 2025-03-08 00:00:00, and" in message
    assert "the first hour to forecast is 2025-03-08 06:00:00+00:00." in message
    assert "other hours" not in message and "lead time" not in message


def test_labels_without_a_time_zone_that_are_also_an_hour_late_are_told_both():
    # With the time zone put back these labels would still be wrong, so the lost zone is
    # not the reason they do not match, and the usual slips are pointed out as well.
    folds = operating_day_folds("2025-03-08", "2025-03-08", lead_hours=10)

    def naive_and_late(history, future):
        late = (future["ts_utc"] + HOUR).dt.tz_convert(None)  # UTC clock, an hour on
        return pd.Series(0.0, index=pd.DatetimeIndex(late))

    with pytest.raises(ValueError) as error:
        backtest(make_data(), Answers(naive_and_late), folds)

    message = str(error.value)
    assert "Its first label is 2025-03-08 07:00:00, but the first hour to forecast is" in message
    assert "the forecast appears to be for other hours" in message
    assert "This fold has a lead time" in message
    assert "The labels also carry no time zone. Keep the time zone on the labels" in message
    assert "because its labels carry no time zone" not in message


def test_a_model_that_forecasts_from_its_last_fit_is_refused_on_the_next_fold():
    folds = operating_day_folds("2025-03-08", "2025-03-10")

    with pytest.raises(ValueError) as error:
        backtest(make_data(), FittedOnce(), folds, refit_every=7)

    message = str(error.value)
    assert message.startswith("Fold 1 ")  # fold 0 was fitted on its own history, and passed
    assert "Its first label is 2025-03-08 06:00:00+00:00" in message
    assert "the first hour to forecast is 2025-03-09 06:00:00+00:00" in message
    assert "reuses a model fitted on an earlier fold (refit_every > 1)" in message
    assert "lead time" not in message


# --- data and folds the harness refuses ----------------------------------------------------


def one_day() -> list[Fold]:
    return operating_day_folds("2025-03-08", "2025-03-08")


def test_time_column_without_a_time_zone_is_refused():
    data = make_data()
    data["ts_utc"] = data["ts_utc"].dt.tz_localize(None)

    with pytest.raises(ValueError, match="must hold tz-aware UTC timestamps"):
        backtest(data, Spy(), one_day())


def test_time_column_in_local_time_is_refused():
    data = make_data()

    with pytest.raises(ValueError, match="must hold tz-aware UTC timestamps"):
        backtest(data, Spy(), one_day(), time_col="ts_local")


def test_time_column_out_of_order_is_refused():
    data = make_data().iloc[::-1]

    with pytest.raises(ValueError, match="not in time order"):
        backtest(data, Spy(), one_day())


def test_time_column_with_a_repeated_hour_is_refused():
    data = make_data()
    data = pd.concat([data.iloc[:101], data.iloc[100:]], ignore_index=True)

    with pytest.raises(ValueError, match=r"duplicate timestamps.*2025-03-05 04:00"):
        backtest(data, Spy(), one_day())


def test_time_column_with_a_missing_timestamp_is_refused():
    data = make_data()
    data.loc[5, "ts_utc"] = pd.NaT

    with pytest.raises(ValueError, match="missing timestamps"):
        backtest(data, Spy(), one_day())


def test_missing_columns_and_empty_data_are_refused():
    data = make_data()

    with pytest.raises(ValueError, match="no column 'ts_utc'"):
        backtest(data.set_index("ts_utc"), Spy(), one_day())
    with pytest.raises(ValueError, match="no target column 'demand'"):
        backtest(data, Spy(), one_day(), target="demand")
    with pytest.raises(ValueError, match="no rows"):
        backtest(data.iloc[:0], Spy(), one_day())


def test_a_fold_without_history_is_refused():
    data = make_data(start="2025-03-08 06:00")  # begins exactly at the fold's origin

    with pytest.raises(ValueError, match="Fold 0 .* has no history"):
        backtest(data, Spy(), one_day())
    with pytest.raises(ValueError, match="Fold 0 .* has no history"):
        backtest(make_data(), Spy(), one_day(), train_hours=0)


def test_a_fold_without_rows_to_forecast_is_refused():
    folds = operating_day_folds("2025-03-16", "2025-03-18")  # the data ends during the 16th

    with pytest.raises(ValueError, match="Fold 1 .* has nothing to forecast"):
        backtest(make_data(), Spy(), folds)


def test_known_future_is_checked():
    with pytest.raises(ValueError, match=r"not in the data: \['humidity'\]"):
        backtest(make_data(), Spy(), one_day(), known_future=["temp_c", "humidity"])
    with pytest.raises(ValueError, match="'load_mw' is the target"):
        backtest(make_data(), Spy(), one_day(), known_future=["temp_c", "load_mw"])


def test_folds_out_of_time_order_are_refused():
    folds = operating_day_folds("2025-03-08", "2025-03-10")

    with pytest.raises(ValueError, match="not in time order"):
        backtest(make_data(), Spy(), folds[::-1], refit_every=2)


def test_folds_must_be_fold_objects_and_there_must_be_some():
    start, end = utc("2025-03-08 06:00"), utc("2025-03-09 06:00")

    with pytest.raises(TypeError, match="must be Fold objects"):
        backtest(make_data(), Spy(), [(start, start, end)])
    with pytest.raises(ValueError, match="No folds"):
        backtest(make_data(), Spy(), [])


# --- quantile column names -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "level"),
    [("q0.05", 0.05), ("q0.5", 0.5), ("q0.975", 0.975), ("q0.10", 0.1)],
)
def test_quantile_columns_are_recognised_by_name(name, level):
    assert quantile_level(name) == level


@pytest.mark.parametrize(
    "name", ["quality", "yhat", "q5", "q95", "q1.0", "q0.0", "Q0.5", "q0.5x", 5]
)
def test_other_names_are_not_quantile_columns(name):
    assert quantile_level(name) is None
