# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The seasonal naive baseline, checked on synthetic data.

Unless a test says otherwise load_mw is the row number, so a forecast names the row it
was copied from: forecast 72 for row 96 means "taken from 24 hours earlier".

What is pinned: dfwload.baselines.SeasonalNaive, on its own (predict() on a history and a
future cut by split) and inside the harness (dfwload.backtest). DETAILS.md uses it under
"The backtest harness" and "Yardsticks".

The made-up data (make_data) is 14 days of hourly rows from 1 March 2025 00:00 UTC, rows
0 to 335. Most tests forecast from row 96, which is 5 March 00:00 UTC (4 * 24 = 96): the
24 hours to forecast are then rows 96 to 119, and "24 hours earlier" is rows 72 to 95.
The data includes Sunday 9 March 2025, when US Central time put its clocks forward: a
local day of 23 hours.

Nothing in data/ is read, and no test here is skipped. To run this file alone:

    uv run pytest tests/test_baselines.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dfwload.backtest import backtest, operating_day_folds
from dfwload.baselines import SeasonalNaive

# Any warning (pandas deprecations included) fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

HOUR = pd.Timedelta(hours=1)
# US Central time: the zone config.LOCAL_TZ names, and the default `tz` of
# operating_day_folds().
CHICAGO = "America/Chicago"


def utc(text: str) -> pd.Timestamp:
    """The instant that `text` names on the UTC clock, as a timestamp with its time zone."""
    return pd.Timestamp(text, tz="UTC")


def make_data(hours: int = 24 * 14) -> pd.DataFrame:
    """Hourly rows from 1 March 2025 00:00 UTC; row r is r hours after that."""
    ts_utc = pd.date_range("2025-03-01 00:00", periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "ts_utc": ts_utc,
            "ts_local": ts_utc.tz_convert(CHICAGO),
            "load_mw": np.arange(hours, dtype=float),
        }
    )


def split(
    data: pd.DataFrame, origin: pd.Timestamp, hours: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """History and future the way the harness would cut them for a forecast made at `origin`.

    `history` is every row before `origin`. `future` is the `hours` hours from `origin` on,
    with only their two time columns, as backtest() hands them to the model on a fold
    without a lead time when nothing is listed in known_future.
    """
    history = data[data["ts_utc"] < origin]
    ahead = (data["ts_utc"] >= origin) & (data["ts_utc"] < origin + hours * HOUR)
    return history, data.loc[ahead, ["ts_utc", "ts_local"]]


ROW_96 = utc("2025-03-05 00:00")  # four days into the data


def test_each_hour_gets_the_value_of_24_hours_earlier():
    history, future = split(make_data(), ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    assert isinstance(yhat, np.ndarray)
    assert yhat.tolist() == list(range(72, 96))  # rows 96 to 119, each minus 24


def test_exact_on_a_series_that_repeats_every_day():
    data = make_data()
    # The same 24 values, 100, 110, ... 330, every 24 hours. The series repeats in elapsed
    # hours, which is how the lag is counted, so the clock change of 9 March does not
    # disturb it.
    data["load_mw"] = 100.0 + 10.0 * (np.arange(len(data)) % 24)
    folds = operating_day_folds("2025-03-05", "2025-03-11")  # 9 March has 23 hours

    results = backtest(data, SeasonalNaive(), folds)

    assert len(results) == 6 * 24 + 23  # seven days, one of them an hour short
    assert (results["yhat"] == results["y"]).all()


def test_the_season_can_be_a_week():
    # Three weeks of a series that repeats every 168 hours and takes each of its values once
    # a week: the value of a week earlier is always right, that of a day earlier never.
    data = make_data(hours=24 * 21)
    data["load_mw"] = 100.0 + (np.arange(len(data)) % 168)
    # The first origin, 10 March 05:00 UTC, is 9 days and 5 hours into the data: more than
    # the week the forecast looks back.
    folds = operating_day_folds("2025-03-10", "2025-03-14")

    weekly = backtest(data, SeasonalNaive(season_hours=168), folds)
    daily = backtest(data, SeasonalNaive(season_hours=24), folds)

    assert (weekly["yhat"] == weekly["y"]).all()
    assert not (daily["yhat"] == daily["y"]).any()


def test_a_missing_value_sends_the_forecast_one_more_season_back():
    data = make_data()
    data.loc[80, "load_mw"] = np.nan  # 24 hours before row 104
    data.loc[[81, 57], "load_mw"] = np.nan  # 24 and 48 hours before row 105
    history, future = split(data, ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    # Row 104 finds no value 24 hours back (row 80) and takes row 104 - 48 = 56. Row 105
    # finds none in row 81 or in row 57 and takes row 105 - 72 = 33.
    expected = np.arange(72.0, 96.0)
    expected[104 - 96] = 56.0  # two days back
    expected[105 - 96] = 33.0  # three days back
    assert yhat.tolist() == expected.tolist()


def test_a_missing_row_counts_like_a_missing_value():
    data = make_data().drop(index=80)  # the hour is not in the data at all
    history, future = split(data, ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    # Row 104 again takes row 56. The other hours take rows 72 to 95, row 80 left out.
    assert yhat[104 - 96] == 56.0
    assert np.delete(yhat, 104 - 96).tolist() == [*range(72, 80), *range(81, 96)]


def test_a_horizon_longer_than_the_season_repeats_the_last_known_season():
    history, future = split(make_data(), ROW_96, hours=72)

    yhat = SeasonalNaive().predict(history, future)

    # Rows 96 to 119 are not history, so the second and third day cannot copy them.
    assert yhat.tolist() == [*range(72, 96)] * 3
    assert yhat.max() < 96


def test_with_a_lead_time_nothing_from_the_origin_onwards_is_used():
    data = make_data()
    folds = operating_day_folds("2025-03-05", "2025-03-11", lead_hours=10)

    results = backtest(data, SeasonalNaive(), folds)

    # The forecast is made 10 hours before midnight. The first 14 hours of the day can
    # still copy "yesterday" (24 hours back); for the last 10 that hour lies at or after
    # the origin, so they copy the day before yesterday.
    # In numbers: step s starts 10 + s - 1 hours after the origin, and 24 hours before that
    # is s - 15 hours after the origin, which is before it up to s = 14. (9 March has 23
    # hours, so on that day the hours after step 14 are 9, not 10.)
    # load_mw is the row number, so y - yhat is the lag in hours.
    lag = results["y"] - results["yhat"]
    assert (lag[results["step"] <= 14] == 24).all()
    assert (lag[results["step"] > 14] == 48).all()
    # A forecast below the row number of the origin was copied from before the origin.
    origin_row = (results["origin"] - data["ts_utc"].iloc[0]) / HOUR
    assert (results["yhat"] < origin_row).all()


def test_no_forecast_where_the_history_has_no_value_to_offer():
    data = make_data()
    recent = data[data["ts_utc"] >= ROW_96 - 10 * HOUR]  # only 10 hours of history
    history, future = split(recent, ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    # The history is rows 86 to 95. Row 96 + k looks for row 72 + k, which the history
    # holds from k = 14 on (72 + 14 = 86).
    assert np.isnan(yhat[:14]).all()  # 24 hours earlier is before the history starts
    assert yhat[14:].tolist() == list(range(86, 96))


def test_a_single_hour_of_history_is_still_used():
    data = make_data()
    history, future = split(data[data["ts_utc"] >= ROW_96 - HOUR], ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    # The history is row 95 alone, and only the last hour, row 119 = 95 + 24, finds it.
    assert len(history) == 1
    assert np.isnan(yhat[:23]).all()
    assert yhat[23] == 95.0


def test_an_hour_of_the_day_that_was_never_observed_gets_no_forecast():
    data = make_data()
    # No value at 05:00 UTC on any day: rows 5, 29, 53, 77, 101, ...
    data.loc[data.index % 24 == 5, "load_mw"] = np.nan
    history, future = split(data, ROW_96, hours=24)

    yhat = SeasonalNaive().predict(history, future)

    # Row 101 = 96 + 5 steps back to rows 77, 53, 29 and 5 and finds a value in none.
    assert np.isnan(yhat[5])
    assert np.delete(yhat, 5).tolist() == [*range(72, 77), *range(78, 96)]


def test_empty_history_gives_no_forecast_at_all():
    data = make_data()
    # The origin is the first hour of the data: nothing lies before it.
    history, future = split(data, data["ts_utc"].iloc[0], hours=24)

    yhat = SeasonalNaive().predict(history, future)

    assert history.empty
    assert np.isnan(yhat).all() and len(yhat) == 24


def test_lags_are_elapsed_hours_not_wall_clock_hours():
    data = make_data()
    data["load_mw"] = data["ts_local"].dt.hour.astype(float)  # the "load" is the clock time
    folds = operating_day_folds("2025-03-09", "2025-03-10")  # the 23-hour day and the next

    results = backtest(data, SeasonalNaive(), folds)

    clock = results["ts_local"].dt.hour
    change = pd.Timestamp("2025-03-09 03:00", tz=CHICAGO)  # 02:00 does not exist that day
    day_after_change = (results["ts_local"] >= change) & (results["ts_local"] < change + 24 * HOUR)
    # During the 24 hours after the clocks go forward, the hour 24 elapsed hours earlier
    # shows one hour less on the wall clock. Before and after, the clock times agree.
    assert day_after_change.sum() == 24
    assert (results.loc[day_after_change, "yhat"] == (clock[day_after_change] - 1) % 24).all()
    assert (results.loc[~day_after_change, "yhat"] == clock[~day_after_change]).all()
    # The two days hold 23 + 24 = 47 hours: the 24 after the change and 23 others (00:00
    # and 01:00 on 9 March, 03:00 to 23:00 on 10 March).
    assert (~day_after_change).sum() == 23


def test_fit_returns_the_model_and_nothing_is_modified():
    data = make_data()
    history, future = split(data, ROW_96, hours=24)
    history_before, future_before = history.copy(), future.copy()
    model = SeasonalNaive()

    assert model.fit(history) is model
    model.predict(history, future)

    pd.testing.assert_frame_equal(history, history_before)
    pd.testing.assert_frame_equal(future, future_before)


def test_column_names_can_be_changed():
    data = make_data().rename(columns={"ts_utc": "when", "load_mw": "demand"})
    history = data[data["when"] < ROW_96]
    future = data.loc[(data["when"] >= ROW_96) & (data["when"] < ROW_96 + 24 * HOUR), ["when"]]

    yhat = SeasonalNaive(target="demand", time_col="when").predict(history, future)

    assert yhat.tolist() == list(range(72, 96))


def test_the_season_must_be_at_least_one_hour():
    with pytest.raises(ValueError, match="season_hours must be 1 or more"):
        SeasonalNaive(season_hours=0)
