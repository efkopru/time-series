# Copyright (c) 2026 Esad Kopru
# SPDX-License-Identifier: MIT
"""Baselines: forecasts so simple that a real model has to beat them to earn its keep.

Electricity load repeats itself. Tomorrow at 17:00 looks a lot like today at 17:00, and
next Tuesday like this Tuesday. A seasonal naive forecast uses that and nothing else: no
parameters, no weather, no calendar. The error it leaves is the yardstick, and
`metrics.skill` reports how much of it a model removes. A model that cannot beat "same
hour yesterday" has not learned anything yet, however sophisticated it looks.

This module reads and writes no file, and no command runs it. A SeasonalNaive is handed to
`backtest.backtest`, which calls fit() and predict() with frames cut from the data it was
given: for this project data/processed/dataset_hourly.parquet, whose ts_utc (the start of
each hour, UTC) and load_mw (MW) are the defaults below. The model keeps nothing between
calls, reads no clock and draws no random number, so the same two frames always give the
same forecast.

DETAILS.md, "The backtest harness", has the lines that score it on the dataset, and
"Yardsticks" what the daily and the weekly season score there. tests/test_baselines.py
pins its behaviour on made-up series.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd


@dataclass
class SeasonalNaive:
    """Forecast every hour with the value observed a whole number of seasons earlier.

    With the default season of 24 hours this is "same hour yesterday". 168 gives "same hour
    last week", which also matches the day of the week.

    The value one season back is used when the history has it. It may not: that hour can lie
    at or after the forecast origin (a horizon longer than the season, or a lead time), or
    its value can be missing. The forecast then steps back one more season, and another,
    until it finds a value. A 48-hour forecast with a 24-hour season therefore repeats one
    day twice. Nothing from the origin onwards is ever used, because the model looks only
    inside the `history` it is given.

    Lags are elapsed hours, not wall-clock hours. The two differ around a clock change: on
    the 23-hour Sunday in March, 24 hours before 08:00 is 07:00 on Saturday's clock. So an
    hour after a change whose value is copied from before it is forecast from one hour off
    on the wall clock. With the default season that happens for the 24 hours after each
    change and, with a lead time, for lead_hours more: the hours that have to step back a
    further season reach across the change too (34 hours in all with lead_hours=10). With a
    weekly season it happens for the 168 hours after each change, at any lead under six
    days. Lining the seasons up on local time is a good exercise.
    """

    # The season in elapsed hours: 24 is a day, 168 = 7 * 24 a week.
    season_hours: int = 24
    # The column of `history` that is copied, and the column of both frames that holds the
    # start of each hour. The defaults are those of backtest(); with other names, give the
    # same ones to both.
    target: str = "load_mw"
    time_col: str = "ts_utc"

    def __post_init__(self) -> None:
        # With a season of 0 or less the search in predict() would never step back into
        # the history, and never end.
        if self.season_hours < 1:
            raise ValueError(f"season_hours must be 1 or more, got {self.season_hours}.")

    def fit(self, history: pd.DataFrame) -> Self:
        """Nothing to learn: predict() reads its forecast straight from the history."""
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        """One forecast per row of `future`; NaN where the history has no value to offer.

        The forecasts are in the order of `future` and in the unit of the target column
        (MW for load_mw).
        """
        season = pd.Timedelta(hours=self.season_hours)
        # The history as values by the instant at which their hour starts. Looking an
        # instant up in it (reindex, below) gives NaN for an hour that the history does
        # not hold as well as for one whose value is missing: the two count alike.
        known = history.set_index(self.time_col)[self.target]
        earliest = known.index.min()
        wanted = pd.DatetimeIndex(future[self.time_col]) - season
        yhat = np.full(len(wanted), np.nan)
        # Look one season back. For the hours still without a value look two seasons back,
        # then three, until every hour has one or the history is used up.
        while np.isnan(yhat).any() and wanted.max() >= earliest:
            found = known.reindex(wanted).to_numpy(dtype=float)
            yhat = np.where(np.isnan(yhat), found, yhat)
            wanted = wanted - season
        return yhat
