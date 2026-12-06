"""Baselines: forecasts so simple that a real model has to beat them to earn its keep.

Electricity load repeats itself. Tomorrow at 17:00 looks a lot like today at 17:00, and
next Tuesday like this Tuesday. A seasonal naive forecast uses that and nothing else: no
parameters, no weather, no calendar. The error it leaves is the yardstick, and
`metrics.skill` reports how much of it a model removes. A model that cannot beat "same
hour yesterday" has not learned anything yet, however sophisticated it looks.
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

    season_hours: int = 24
    target: str = "load_mw"
    time_col: str = "ts_utc"

    def __post_init__(self) -> None:
        if self.season_hours < 1:
            raise ValueError(f"season_hours must be 1 or more, got {self.season_hours}.")

    def fit(self, history: pd.DataFrame) -> Self:
        """Nothing to learn: predict() reads its forecast straight from the history."""
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> np.ndarray:
        """One forecast per row of `future`; NaN where the history has no value to offer."""
        season = pd.Timedelta(hours=self.season_hours)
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
