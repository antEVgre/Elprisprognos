"""From an hourly to a 15-minute price forecast: the shape within the hour.

Since 2025-10-01 the day-ahead auction clears in 15-minute steps. That is too short a history
to retrain the hourly models on, so the forecast is split in two:

    price(day, hour, quarter) = hourly forecast(day, hour) + shape(day, hour, quarter)

where the four shape values of an hour sum to zero. The hourly model keeps its long history and
its track record, and only the shape is learnt from the 15-minute prices.

Why there is a shape at all: demand and solar power ramp *through* the hour, while many plants,
and much of the trade between countries, still move in hourly blocks. In a morning ramp the
first quarter is therefore cheap and the last one expensive; in the evening it is the reverse.

Everything used for delivery day D is known before gate closure on D-1: 15-minute prices up to
D-1, the hourly forecast for D and the weather/load forecasts the hourly model already uses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import TZ

START = pd.Timestamp("2025-10-01")      # first delivery day with 15-minute prices
OFFSETS = (np.arange(4) - 1.5) / 4      # centre of each quarter, in hours from the middle of the hour
COLUMNS = pd.MultiIndex.from_product([range(24), range(4)], names=["hour", "quarter"])
RAMPS = ("load_fc_SE_3", "res_load_DE", "vre_nordic_south")     # inputs whose hour-to-hour steps are used


def quarter_matrix(prices: pd.Series) -> pd.DataFrame:
    """UTC price series -> (delivery day x (hour, quarter)) in local time, from 2025-10-01.

    Same clock-change convention as ``data.to_daily_matrix``: the repeated autumn hour is
    averaged and the missing spring hour interpolated."""
    local = prices.tz_convert(TZ)
    local = local[local.index >= START.tz_localize(TZ)]
    m = local.groupby([local.index.tz_localize(None).normalize(), local.index.hour,
                       local.index.minute // 15]).mean().unstack([1, 2])
    m = m.reindex(columns=COLUMNS).interpolate(axis=1, limit_area="inside")
    m.index.name = "delivery_day"
    return m.dropna(how="any")


def clock_change(days: pd.DatetimeIndex) -> np.ndarray:
    """True for the two days a year that do not have 24 hours."""
    t = pd.DatetimeIndex(days)
    return (t + pd.Timedelta(days=1)).tz_localize(TZ) - t.tz_localize(TZ) != pd.Timedelta(days=1)


def shape_of(quarters: np.ndarray) -> np.ndarray:
    """(..., 24, 4) prices -> deviations from the mean of their hour."""
    return quarters - quarters.mean(axis=-1, keepdims=True)


def steps(hourly: np.ndarray, before: np.ndarray) -> np.ndarray:
    """(n, 24) -> (n, 24, 2): change from the hour before and to the hour after.

    ``before`` is the value in the last hour of the day before. The hour after 23 belongs to an
    auction that has not happened yet; its change is set to zero."""
    d = np.diff(np.column_stack([before, hourly, hourly[:, -1]]), axis=1)
    return np.stack([d[:, :-1], d[:, 1:]], axis=-1)


class ShapeModel:
    """Forecasts the (24, 4) shape of the last day in ``x`` from the days before it."""
    name = "shape"

    def predict(self, x: dict[str, np.ndarray], shapes: np.ndarray) -> np.ndarray:
        """``x``: inputs for days 0..n (n = target day), ``shapes``: outcomes for days 0..n-1."""
        raise NotImplementedError


class Flat(ShapeModel):
    """The hourly forecast as it is: the same price in all four quarters."""
    name = "flat (hourly forecast)"

    def predict(self, x, shapes):
        return np.zeros((24, 4))


class Interpolated(ShapeModel):
    """A straight line through each hour, sloping towards its neighbours. Nothing is estimated."""
    name = "interpolated"

    def predict(self, x, shapes):
        return x["price_steps"][-1].mean(axis=-1, keepdims=True) * OFFSETS


class RecentMean(ShapeModel):
    """Mean shape of the last ``days`` days, per hour and quarter."""

    def __init__(self, days: int = 14):
        self.days, self.name = days, f"mean shape, last {days} days"

    def predict(self, x, shapes):
        return shapes[-self.days:].mean(axis=0)


def _table(x: dict[str, np.ndarray], shapes: np.ndarray, memory: int = 14) -> np.ndarray:
    """(n + 1, 24, features) for days 0..n; the first ``memory`` days are NaN.

    Features: steps in the hourly price forecast and in the ramp inputs, the shape of the day
    before and the mean shape of the ``memory`` days before."""
    n = len(shapes)
    recent = np.full((n + 1, 24, 8), np.nan)
    for i in range(memory, n + 1):
        recent[i] = np.concatenate([shapes[i - 1], shapes[i - memory:i].mean(axis=0)], axis=-1)
    return np.concatenate([*x.values(), recent], axis=-1)


class RidgeShape(ShapeModel):
    """One ridge regression per hour for its four quarters. The penalty is chosen by
    leave-one-out on the training days."""
    name = "ridge"

    def predict(self, x, shapes):
        from sklearn.linear_model import RidgeCV
        t, out = _table(x, shapes), np.empty((24, 4))
        first = 14
        for h in range(24):
            a, new = t[first:-1, h], t[-1:, h]
            mu, sd = a.mean(0), a.std(0)
            sd[sd < 1e-9] = 1.0
            fit = RidgeCV(alphas=np.logspace(0, 4, 13)).fit((a - mu) / sd, shapes[first:, h])
            out[h] = fit.predict((new - mu) / sd)[0]
        return shape_of(out)


class BoostedShape(ShapeModel):
    """LightGBM over all hours and quarters, absolute-error loss, same settings as the hourly
    model but fewer trees and larger leaves, because the history is short."""
    name = "LightGBM"
    PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=80,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  objective="l1", random_state=0, n_jobs=1, verbose=-1)

    @staticmethod
    def _long(t: np.ndarray) -> np.ndarray:
        """One row per day, hour and quarter; the own quarter's history gets its own columns."""
        n, _, k = t.shape
        wide = np.repeat(t.reshape(n * 24, k), 4, axis=0)
        hour, quarter = np.tile(np.repeat(np.arange(24), 4), n), np.tile(np.arange(4), n * 24)
        row = np.arange(len(wide))
        own = np.column_stack([wide[row, k - 8 + quarter], wide[row, k - 4 + quarter]])
        return np.column_stack([hour, quarter, own, wide[:, :k - 8]])

    def predict(self, x, shapes):
        import lightgbm as lgb
        t = _table(x, shapes)
        fit = lgb.LGBMRegressor(**self.PARAMS).fit(self._long(t[14:-1]), shapes[14:].ravel())
        return shape_of(fit.predict(self._long(t[-1:])).reshape(24, 4))


class MeanOf(ShapeModel):
    """Equal-weight average of other shape models."""

    def __init__(self, members: list[ShapeModel], name: str):
        self.members, self.name = members, name

    def predict(self, x, shapes):
        return np.mean([m.predict(x, shapes) for m in self.members], axis=0)


def live_model() -> ShapeModel:
    """The model chosen in ``scripts/run_quarter_experiment.py``."""
    return MeanOf([RidgeShape(), BoostedShape()], "ridge + LightGBM")


def shape_inputs(hourly_forecast: pd.DataFrame, hourly_actual: pd.DataFrame,
                 ramps: dict[str, pd.DataFrame], days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Inputs per delivery day, as known at gate closure on D-1.

    The first step of the day runs from the last hour of D-1, whose price is known. The price
    steps are those of the *forecast* on the training days too: the model then learns how much
    to trust them."""
    last = hourly_actual[23].shift(1, freq="D").reindex(days).to_numpy()
    x = {"price_steps": steps(hourly_forecast.reindex(days).to_numpy(dtype=float), last)}
    for name in RAMPS:
        r = ramps[name].reindex(days).to_numpy(dtype=float)
        x[name] = steps(r, ramps[name][23].shift(1, freq="D").reindex(days).to_numpy(dtype=float))
    for name, v in x.items():
        if np.isnan(v).any():
            raise ValueError(f"missing input for the quarter shape: {name}")
    return x


def forecast_shapes(models: list[ShapeModel], x: dict[str, np.ndarray], shapes: np.ndarray,
                    days: pd.DatetimeIndex, targets: pd.DatetimeIndex,
                    n_jobs: int = -1) -> dict[str, pd.DataFrame]:
    """Walk forward: refit every model for each target day on the days strictly before it.

    ``x`` covers ``days``; ``shapes`` the same days, and may stop the day before the last target."""
    def one(day):
        i = days.get_loc(day)
        if len(shapes) < i:
            raise ValueError(f"15-minute prices are missing before {day.date()}")
        past = {k: v[:i + 1] for k, v in x.items()}
        return [m.predict(past, shapes[:i]).ravel() for m in models]

    rows = Parallel(n_jobs=n_jobs)(delayed(one)(d) for d in targets)
    return {m.name: pd.DataFrame([r[k] for r in rows], index=targets, columns=COLUMNS)
            for k, m in enumerate(models)}


def add_shape(hourly: pd.DataFrame, shape: pd.DataFrame) -> pd.DataFrame:
    """Hourly forecast + shape = 15-minute forecast; the mean of every hour is unchanged."""
    return shape + np.repeat(hourly.reindex(shape.index).to_numpy(dtype=float), 4, axis=1)
