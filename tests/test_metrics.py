# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""The accuracy measures, checked against numbers worked out by hand.

What is pinned: dfwload.metrics, that is the plain measures (mae, rmse, mape, bias,
pinball_loss, coverage, mean_width) and the two functions that read a table of backtest
results, score() and skill(). DETAILS.md describes score() and skill() under "The backtest
harness" and "Using the codes".

Every table here is made up. All but those of the last test, which runs the harness on
three weeks of hourly data, are small enough to check with pencil and paper, and the sums
stand beside the expected numbers. Three sets of numbers come back again and again: Y and
YHAT, four hours; make_results(), eight hours, among them one without a forecast, one
without an actual and two with a flagged code (load_shed and suspect); and make_pair(), a
model and a baseline. Most expected numbers are compared through pytest.approx, which lets
a float differ by one part in a million.

Nothing in data/ is read, and no test here is skipped. To run this file alone:

    uv run pytest tests/test_metrics.py
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from dfwload import config
from dfwload.backtest import backtest, operating_day_folds
from dfwload.baselines import SeasonalNaive
from dfwload.metrics import (
    bias,
    coverage,
    mae,
    mape,
    mean_width,
    pinball_loss,
    rmse,
    score,
    skill,
)

# Any warning (numpy's "mean of empty slice" included) fails the test that triggers it.
pytestmark = pytest.mark.filterwarnings("error")

# US Central time, the zone config.LOCAL_TZ names. The ts_local columns made here are in
# it, and score() reads its calendar keys (year, month, hour, day_of_week) from ts_local.
CHICAGO = "America/Chicago"

# Errors (forecast minus actual): +10, -10, +30, -40. In percent of the actual: 10, 5, 10, 10.
# (That is 10 / 100, 10 / 200, 30 / 300 and 40 / 400, each times 100.)
Y = [100.0, 200.0, 300.0, 400.0]
YHAT = [110.0, 190.0, 330.0, 360.0]


# --- the plain functions -------------------------------------------------------------------


def test_mae():
    assert mae(Y, YHAT) == pytest.approx((10 + 10 + 30 + 40) / 4)  # 22.5


def test_rmse():
    # The four errors squared, their mean, then the root: sqrt(2700 / 4) = sqrt(675).
    assert rmse(Y, YHAT) == pytest.approx(math.sqrt((100 + 100 + 900 + 1600) / 4))  # 25.98...


def test_mape_is_in_percent():
    assert mape(Y, YHAT) == pytest.approx((10 + 5 + 10 + 10) / 4)  # 8.75


def test_bias_is_forecast_minus_actual():
    assert bias(Y, YHAT) == pytest.approx((10 - 10 + 30 - 40) / 4)  # -2.5
    assert bias([100.0], [130.0]) == 30.0  # forecasting too high is positive


def test_pinball_loss():
    y = [10.0, 20.0, 30.0, 40.0]
    forecast = [12.0, 18.0, 25.0, 40.0]  # actual minus forecast: -2, +2, +5, 0

    # q = 0.9: an actual above the forecast costs 0.9 per unit, one below it 0.1 per unit.
    # For the four hours: 0.1 * 2, 0.9 * 2, 0.9 * 5 and 0.
    assert pinball_loss(y, forecast, 0.9) == pytest.approx((0.2 + 1.8 + 4.5 + 0.0) / 4)
    # q = 0.1 turns the two prices round: 0.9 * 2, 0.1 * 2, 0.1 * 5 and 0.
    assert pinball_loss(y, forecast, 0.1) == pytest.approx((1.8 + 0.2 + 0.5 + 0.0) / 4)
    # q = 0.5 prices both sides at 0.5 per unit: half the absolute error.
    assert pinball_loss(y, forecast, 0.5) == pytest.approx(mae(y, forecast) / 2)


# The two ends, 0 and 1, are refused like the values outside them.
@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5])
def test_pinball_loss_needs_a_quantile_between_0_and_1(q):
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        pinball_loss(Y, YHAT, q)


def test_coverage_and_mean_width():
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    lower = [0.0, 2.5, 3.0, 0.0, 6.0]
    upper = [2.0, 3.0, 3.0, 3.0, 7.0]

    # Inside, below, on the edge (counts as inside), above, below.
    assert coverage(y, lower, upper) == pytest.approx(2 / 5)
    # Upper minus lower: 2, 0.5, 0, 3 and 1.
    assert mean_width(lower, upper) == pytest.approx((2 + 0.5 + 0 + 3 + 1) / 5)


def test_values_are_paired_by_position_not_by_index_label():
    actual = pd.Series([1.0, 2.0], index=[0, 1])
    forecast = pd.Series([1.0, 2.0], index=[1, 0])  # same order, other labels

    assert mae(actual, forecast) == 0.0


def test_missing_values_are_not_skipped():
    assert math.isnan(mae([1.0, np.nan], [1.0, 2.0]))
    assert math.isnan(rmse([1.0, 2.0], [np.nan, 2.0]))
    assert math.isnan(pinball_loss([1.0, np.nan], [1.0, 2.0], 0.5))
    assert math.isnan(coverage([1.0, np.nan], [0.0, 0.0], [2.0, 2.0]))
    assert math.isnan(coverage([1.0, 1.0], [0.0, np.nan], [2.0, 2.0]))
    assert math.isnan(mean_width([0.0, 0.0], [2.0, np.nan]))


def test_nothing_to_average_gives_nan_without_a_warning():
    assert math.isnan(mae([], []))
    assert math.isnan(rmse([], []))
    assert math.isnan(mape([], []))
    assert math.isnan(bias([], []))
    assert math.isnan(pinball_loss([], [], 0.5))
    assert math.isnan(coverage([], [], []))
    assert math.isnan(mean_width([], []))


def test_mape_is_infinite_when_an_actual_is_zero():
    assert mape([0.0, 100.0], [10.0, 100.0]) == math.inf


def test_inputs_of_different_length_are_refused():
    with pytest.raises(ValueError, match="same shape"):
        mae([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="same shape"):
        coverage([1.0, 2.0], [0.0, 0.0], [3.0])


# --- score ---------------------------------------------------------------------------------


def make_results() -> pd.DataFrame:
    """Eight hours around New Year in Chicago, which in UTC all fall on 1 January 2025.

    row  local time        y     yhat  quality    error  percent
    0    Tue 31 Dec 21:00  100   110   ok         +10    10
    1    Tue 31 Dec 22:00  200   190   ok         -10    5
    2    Tue 31 Dec 23:00  300   330   ok         +30    10
    3    Wed  1 Jan 00:00  400   360   ok         -40    10
    4    Wed  1 Jan 01:00  100   100   load_shed    0    0
    5    Wed  1 Jan 02:00  200   -     ok         (no forecast)
    6    Wed  1 Jan 03:00  -     300   missing    (no actual)
    7    Wed  1 Jan 04:00  400   440   suspect    +40    10

    Rows 0 to 3 are fold 0 and repeat Y and YHAT; rows 4 to 7 are fold 1. The first hour
    starts at 1 January 2025 03:00 UTC, which is 21:00 on 31 December 2024 in Chicago
    (Central Standard Time, 6 hours behind UTC). "error" is forecast minus actual, and
    "percent" its size in percent of the actual.
    """
    ts_utc = pd.date_range("2025-01-01 03:00", periods=8, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "fold": [0, 0, 0, 0, 1, 1, 1, 1],
            "ts_utc": ts_utc,
            "ts_local": ts_utc.tz_convert(CHICAGO),
            "y": [100.0, 200.0, 300.0, 400.0, 100.0, 200.0, np.nan, 400.0],
            "yhat": [110.0, 190.0, 330.0, 360.0, 100.0, np.nan, 300.0, 440.0],
            "quality": ["ok", "ok", "ok", "ok", "load_shed", "ok", "missing", "suspect"],
        }
    )


def test_score_overall():
    table = score(make_results())

    assert list(table.index) == ["all"]
    assert list(table.columns) == ["n", "n_missing_forecast", "mae", "rmse", "mape_pct", "bias"]
    row = table.loc["all"]
    # Row 6 has no actual and is ignored. Row 5 has no forecast: counted, not scored.
    # Scored: rows 0 to 4 and row 7, with the errors +10, -10, +30, -40, 0 and +40.
    assert row["n"] == 6
    assert row["n_missing_forecast"] == 1
    assert row["mae"] == pytest.approx((10 + 10 + 30 + 40 + 0 + 40) / 6)
    assert row["rmse"] == pytest.approx(math.sqrt((100 + 100 + 900 + 1600 + 0 + 1600) / 6))
    assert row["mape_pct"] == pytest.approx((10 + 5 + 10 + 10 + 0 + 10) / 6)
    assert row["bias"] == pytest.approx((10 - 10 + 30 - 40 + 0 + 40) / 6)


def test_score_leaves_out_the_listed_quality_codes():
    table = score(make_results(), exclude_quality=["load_shed", "suspect"])

    # Without rows 4 (load_shed) and 7 (suspect) the scored hours are rows 0 to 3, which
    # are Y and YHAT. Row 5 is ok but has no forecast, and is still counted as missing.
    row = table.loc["all"]
    assert row["n"] == 4
    assert row["n_missing_forecast"] == 1
    assert row["mae"] == pytest.approx(mae(Y, YHAT))
    assert row["rmse"] == pytest.approx(rmse(Y, YHAT))
    assert row["mape_pct"] == pytest.approx(mape(Y, YHAT))
    assert row["bias"] == pytest.approx(bias(Y, YHAT))


def test_exclude_quality_may_be_a_single_code():
    table = score(make_results(), exclude_quality="load_shed")

    # Without row 4: rows 0 to 3 and row 7 are scored.
    assert table.loc["all", "n"] == 5
    assert table.loc["all", "mae"] == pytest.approx((10 + 10 + 30 + 40 + 40) / 5)


def test_score_by_a_column_of_the_results():
    table = score(make_results(), by="quality")

    # One row per code, the codes in alphabetical order. load_shed is row 4 (no error) and
    # suspect row 7 (+40, 10 percent). The four scored ok rows are Y and YHAT: MAE 22.5,
    # MAPE 8.75 and bias -2.5, as in the first tests of this file. The fifth ok row is
    # row 5, which has no forecast.
    assert table.index.name == "quality"
    assert list(table.index) == ["load_shed", "ok", "suspect"]  # "missing" has no actual
    assert table["n"].tolist() == [1, 4, 1]
    assert table["n_missing_forecast"].tolist() == [0, 1, 0]
    assert table["mae"].tolist() == pytest.approx([0.0, 22.5, 40.0])
    assert table["mape_pct"].tolist() == pytest.approx([0.0, 8.75, 10.0])
    assert table["bias"].tolist() == pytest.approx([0.0, -2.5, 40.0])

    # Fold 0 is rows 0 to 3. Of fold 1 only rows 4 and 7 can be scored.
    by_fold = score(make_results(), by="fold")
    assert by_fold["n"].tolist() == [4, 2]
    assert by_fold["mae"].tolist() == pytest.approx([22.5, (0 + 40) / 2])


def test_calendar_keys_are_read_from_local_time():
    results = make_results()

    # In UTC every row is Wednesday 1 January 2025; in Chicago the first three are not.
    by_day = score(results, by="day_of_week")
    assert list(by_day.index) == [1, 2]  # Tuesday, Wednesday
    assert by_day["n"].tolist() == [3, 3]
    assert by_day["n_missing_forecast"].tolist() == [0, 1]
    assert by_day["mae"].tolist() == pytest.approx([(10 + 10 + 30) / 3, (40 + 0 + 40) / 3])

    assert score(results, by="year")["n"].to_dict() == {2024: 3, 2025: 3}
    assert score(results, by="month")["n"].to_dict() == {1: 3, 12: 3}
    # Local hour 3 (row 6) has no actual, so it has no row. Hour 2 (row 5) has an actual
    # and no forecast, and keeps its row. Hour 0 is row 3, the one with the error of -40.
    by_hour = score(results, by="hour")
    assert list(by_hour.index) == [0, 1, 2, 4, 21, 22, 23]
    assert by_hour.loc[0, "mae"] == 40.0


def test_a_group_without_any_forecast_is_listed_with_n_zero():
    by_hour = score(make_results(), by="hour")

    # Local hour 2 is row 5: an actual, but no forecast.
    assert by_hour.loc[2, "n"] == 0
    assert by_hour.loc[2, "n_missing_forecast"] == 1
    assert by_hour.loc[2, ["mae", "rmse", "mape_pct", "bias"]].isna().all()


def test_score_by_several_keys():
    table = score(make_results(), by=["year", "quality"])

    # The local year 2024 holds rows 0 to 2. In 2025, row 3 is the one scored ok hour and
    # row 5 the ok hour without a forecast; row 4 is load_shed and row 7 suspect.
    assert table.index.names == ["year", "quality"]
    assert table["n"].to_dict() == {
        (2024, "ok"): 3,
        (2025, "load_shed"): 1,
        (2025, "ok"): 1,
        (2025, "suspect"): 1,
    }
    assert table.loc[(2025, "ok"), "n_missing_forecast"] == 1


def test_rows_without_a_group_label_keep_a_row_of_their_own():
    results = make_results()
    results.loc[0, "quality"] = None

    table = score(results, by="quality")

    # pandas leaves a group without a label out unless told otherwise; score() groups with
    # dropna=False, so the six scored hours are all still there.
    assert table.index.isna().sum() == 1
    assert table["n"].sum() == score(results).loc["all", "n"] == 6


def test_a_column_of_the_results_wins_over_a_calendar_key_of_the_same_name():
    results = make_results().assign(hour=["peak"] * 4 + ["off-peak"] * 4)

    assert list(score(results, by="hour").index) == ["off-peak", "peak"]


def test_score_does_not_modify_the_results():
    results = make_results()
    before = results.copy(deep=True)

    score(results, by=["month", "hour"], exclude_quality=["suspect"])

    pd.testing.assert_frame_equal(results, before)


def make_quantile_results() -> pd.DataFrame:
    """Four hours with a point forecast and four quantile columns, not in order of level.

    The frame holds the quantile columns in the order q0.95, q0.05, q0.25, q0.5; the
    table below has them by level.

    row  y    yhat  q0.05  q0.25  q0.5  q0.95
    0    10   10    8      9      10    12
    1    20   20    21     19     20    30
    2    30   28    25     27     28    29
    3    40   45    30     41     45    50

    q0.5 is the same as yhat. q0.05 and q0.95 bound a 90 % interval. q0.25 has no q0.75
    beside it, so it gets a pinball loss and no interval.
    """
    return pd.DataFrame(
        {
            "y": [10.0, 20.0, 30.0, 40.0],
            "yhat": [10.0, 20.0, 28.0, 45.0],
            "q0.95": [12.0, 30.0, 29.0, 50.0],
            "q0.05": [8.0, 21.0, 25.0, 30.0],
            "q0.25": [9.0, 19.0, 27.0, 41.0],
            "q0.5": [10.0, 20.0, 28.0, 45.0],
        }
    )


def test_score_adds_quantile_measures():
    table = score(make_quantile_results())

    assert list(table.columns) == [
        "n",
        "n_missing_forecast",
        "mae",
        "rmse",
        "mape_pct",
        "bias",
        "pinball_0.05",
        "pinball_0.25",
        "pinball_0.5",
        "pinball_0.95",
        "coverage_90",
        "width_90",
    ]
    row = table.loc["all"]
    assert row["n"] == 4
    # yhat minus actual: 0, 0, -2 and +5.
    assert row["mae"] == pytest.approx((0 + 0 + 2 + 5) / 4)
    assert row["bias"] == pytest.approx((0 + 0 - 2 + 5) / 4)
    # Actual minus the 0.05 quantile: 2, -1, 5, 10. Above costs 0.05, below costs 0.95.
    assert row["pinball_0.05"] == pytest.approx((0.1 + 0.95 + 0.25 + 0.5) / 4)
    # Actual minus the 0.25 quantile: 1, 1, 3, -1.
    assert row["pinball_0.25"] == pytest.approx((0.25 + 0.25 + 0.75 + 0.75) / 4)
    # Actual minus the median: 0, 0, 2, -5.
    assert row["pinball_0.5"] == pytest.approx((0 + 0 + 1 + 2.5) / 4)
    # Actual minus the 0.95 quantile: -2, -10, 1, -10.
    assert row["pinball_0.95"] == pytest.approx((0.1 + 0.5 + 0.95 + 0.5) / 4)
    # 10 is in [8, 12] and 40 in [30, 50]; 20 is below [21, 30] and 30 above [25, 29].
    assert row["coverage_90"] == pytest.approx(2 / 4)
    # The 0.95 quantile minus the 0.05 one: 4, 9, 4 and 20.
    assert row["width_90"] == pytest.approx((4 + 9 + 4 + 20) / 4)


def test_a_row_with_an_incomplete_forecast_is_not_scored_at_all():
    results = make_quantile_results()
    results.loc[3, "q0.95"] = np.nan

    row = score(results).loc["all"]

    # Row 3 has lost one quantile, so none of its figures count, its yhat included. The
    # errors left are 0, 0 and -2, and of the three intervals left only the first, [8, 12],
    # holds its actual.
    assert row["n"] == 3
    assert row["n_missing_forecast"] == 1
    assert row["mae"] == pytest.approx((0 + 0 + 2) / 3)
    assert row["coverage_90"] == pytest.approx(1 / 3)


def test_intervals_are_named_after_their_nominal_coverage():
    # A quantile below the median pairs with the one as far below 1 as it is above 0, and
    # the pair is named 100 * (1 - 2 * level): 0.005 gives 99, 0.025 gives 95, 0.1 gives 80.
    # Every quantile value is 1.5 here, because only the names of the columns are checked.
    columns = ["q0.005", "q0.025", "q0.1", "q0.9", "q0.975", "q0.995"]
    results = pd.DataFrame({"y": [1.0, 2.0], "yhat": [1.0, 2.0]} | dict.fromkeys(columns, 1.5))

    table = score(results)

    interval_columns = [c for c in table.columns if c.startswith(("coverage", "width"))]
    assert interval_columns == [
        "coverage_99",
        "width_99",
        "coverage_95",
        "width_95",
        "coverage_80",
        "width_80",
    ]


def test_score_explains_what_it_cannot_do():
    results = make_results()

    # The calendar key is called day_of_week; "weekday" is neither a key nor a column.
    with pytest.raises(ValueError, match="Cannot group by 'weekday'"):
        score(results, by="weekday")
    with pytest.raises(ValueError, match="needs a ts_local column"):
        score(results.drop(columns="ts_local"), by="hour")
    with pytest.raises(ValueError, match="needs a quality column"):
        score(results.drop(columns="quality"), exclude_quality=["suspect"])
    with pytest.raises(ValueError, match="Nothing to score"):
        score(results.assign(y=np.nan))
    with pytest.raises(ValueError, match=r"columns \['yhat'\] are missing"):
        score(results.drop(columns="yhat"))


# --- skill ---------------------------------------------------------------------------------


def make_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A model with absolute errors 10, 20, 30, 40 and a baseline with 40, 10, 30, 80."""
    ts_utc = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    model = pd.DataFrame({"ts_utc": ts_utc, "y": Y, "yhat": [110.0, 220.0, 330.0, 440.0]})
    baseline = pd.DataFrame({"ts_utc": ts_utc, "y": Y, "yhat": [140.0, 210.0, 330.0, 480.0]})
    return model, baseline


def test_skill_is_the_share_of_the_baseline_error_removed():
    model, baseline = make_pair()

    # MAE: (10 + 20 + 30 + 40) / 4 = 25 against (40 + 10 + 30 + 80) / 4 = 40.
    # Mean squared error: (100 + 400 + 900 + 1600) / 4 = 750 against
    # (1600 + 100 + 900 + 6400) / 4 = 2250; the RMSE is the root of each.
    # MAPE: every error of the model is 10 percent of its actual; the baseline's are 40, 5,
    # 10 and 20 percent, and (40 + 5 + 10 + 20) / 4 = 18.75.
    assert skill(model, baseline) == pytest.approx(1 - 25 / 40)  # MAE 25 against 40
    assert skill(model, baseline, metric="rmse") == pytest.approx(1 - math.sqrt(750 / 2250))
    assert skill(model, baseline, metric="mape") == pytest.approx(1 - 10 / 18.75)
    assert skill(baseline, model) == pytest.approx(1 - 40 / 25)  # worse than the "baseline"


def test_skill_reference_points():
    model, baseline = make_pair()
    perfect = model.assign(yhat=model["y"])

    assert skill(baseline, baseline) == 0.0
    assert skill(perfect, baseline) == 1.0
    assert math.isnan(skill(model, perfect))  # nothing can be compared with a zero error


def test_skill_uses_only_the_hours_both_tables_can_score():
    model, baseline = make_pair()
    model.loc[0, "yhat"] = np.nan  # the model has no forecast for the first hour
    baseline = baseline.iloc[[2, 1, 0]]  # the baseline lacks the last hour; order is irrelevant

    # Left to compare: hours 1 and 2. Model errors 20 and 30, baseline errors 10 and 30.
    # MAE (20 + 30) / 2 = 25 against (10 + 30) / 2 = 20.
    assert skill(model, baseline) == pytest.approx(1 - 25 / 20)


def test_skill_leaves_out_the_same_quality_codes_as_score():
    model = make_results()  # flagged hours: row 4 (load_shed) and row 7 (suspect)
    # The baseline is 50 MW off in every hour. Like the model, it has no forecast for row 5.
    baseline = model.assign(yhat=model["y"] + [50.0, -50.0, 50.0, -50.0, 50.0, np.nan, 50, -50])
    # load_shed, suspect and sources_disagree (src/dfwload/config.py, "data quality"). The
    # third does not occur in this table.
    codes = config.QUALITY_FLAGGED

    errors = [score(table, exclude_quality=codes).loc["all", "mae"] for table in (model, baseline)]
    assert skill(model, baseline, exclude_quality=codes) == pytest.approx(1 - errors[0] / errors[1])
    # The model's MAE against the baseline's 50, on three sets of hours. Without flagged
    # hours: rows 0 to 3, MAE 22.5. With them: rows 0 to 4 and row 7,
    # (10 + 10 + 30 + 40 + 0 + 40) / 6 = 130 / 6. Leaving out only suspect (row 7):
    # (10 + 10 + 30 + 40 + 0) / 5 = 18.
    assert skill(model, baseline, exclude_quality=codes) == pytest.approx(1 - 22.5 / 50)
    assert skill(model, baseline) == pytest.approx(1 - (130 / 6) / 50)  # the flagged hours too
    assert skill(model, baseline, exclude_quality="suspect") == pytest.approx(1 - 18 / 50)
    # The baseline needs no quality column: matching the tables drops the same hours from it.
    unflagged = baseline.drop(columns="quality")
    assert skill(model, unflagged, exclude_quality=codes) == pytest.approx(1 - 22.5 / 50)


def test_skill_explains_what_it_cannot_do():
    model, baseline = make_pair()

    with pytest.raises(ValueError, match="needs a quality column in the results"):
        skill(model, baseline, exclude_quality=["suspect"])
    with pytest.raises(ValueError, match="metric must be one of"):
        skill(model, baseline, metric="bias")
    with pytest.raises(ValueError, match="baseline_results has several forecasts"):
        skill(model, pd.concat([baseline, baseline]))
    with pytest.raises(ValueError, match="no scored hour in common"):
        skill(model, baseline.assign(ts_utc=baseline["ts_utc"] + pd.Timedelta(days=1)))
    with pytest.raises(ValueError, match=r"columns \['ts_utc'\] are missing"):
        skill(model.drop(columns="ts_utc"), baseline)


# --- together with the harness -------------------------------------------------------------


def test_score_and_skill_read_what_backtest_returns():
    # Three weeks of hourly rows from 1 March 2025 00:00 UTC. The five folds, 10 to 14
    # March, come after the clock change of 9 March and have 24 hours each: 5 * 24 = 120
    # forecasts. "Same hour last week" is exact on this series; "same hour yesterday" never.
    hours = 24 * 21
    ts_utc = pd.date_range("2025-03-01", periods=hours, freq="h", tz="UTC")
    data = pd.DataFrame(
        {
            "ts_utc": ts_utc,
            "ts_local": ts_utc.tz_convert(CHICAGO),
            "load_mw": 1000.0 + np.arange(hours) % 168,  # repeats every week, not every day
            "quality": "ok",
        }
    )
    folds = operating_day_folds("2025-03-10", "2025-03-14")
    weekly = backtest(data, SeasonalNaive(season_hours=168), folds)
    daily = backtest(data, SeasonalNaive(season_hours=24), folds)

    by_fold = score(daily, by="fold")
    assert by_fold["n"].tolist() == [24] * 5
    assert (by_fold["mae"] > 0).all()
    assert score(weekly).loc["all", "mae"] == 0.0
    assert score(daily, by=["month", "hour"])["n"].sum() == 120
    assert skill(weekly, daily) == 1.0
    assert skill(daily, daily) == 0.0
