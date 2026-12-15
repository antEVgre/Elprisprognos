"""Day-ahead forecasting models.

Every model implements ``predict(history) -> np.ndarray[24]`` where ``history``
is the daily price matrix containing *only* delivery days strictly before the
target day. Because the backtest slices the matrix before calling the model,
a model cannot see the price it is asked to forecast.

Information set: the forecast for delivery day D is issued on D-1 before the
SDAC gate closure (12:00 CET). At that time all prices up to and including
day D-1 are known (they were published on D-2 around 12:45 CET).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC


class Model:
    name = "model"

    def predict(self, history: pd.DataFrame, target_day: pd.Timestamp) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Naive benchmarks
# --------------------------------------------------------------------------- #
class NaiveDayBefore(Model):
    """Tomorrow looks like today: P_hat(D, h) = P(D-1, h)."""
    name = "naive_d-1"

    def predict(self, history, target_day):
        return history.iloc[-1].to_numpy()


class NaiveWeekBefore(Model):
    """Same weekday last week: P_hat(D, h) = P(D-7, h)."""
    name = "naive_d-7"

    def predict(self, history, target_day):
        return history.loc[target_day - pd.Timedelta(days=7)].to_numpy()


class NaiveWeekday(Model):
    """Standard EPF naive benchmark (Nowotarski & Weron 2018):
    Monday, Saturday and Sunday use D-7, other days use D-1."""
    name = "naive_weekday"

    def predict(self, history, target_day):
        lag = 7 if target_day.dayofweek in (0, 5, 6) else 1
        return history.loc[target_day - pd.Timedelta(days=lag)].to_numpy()


class MeanLastWeek(Model):
    """Hour-wise mean of the last 7 days."""
    name = "mean_7d"

    def predict(self, history, target_day):
        return history.iloc[-7:].mean().to_numpy()


# --------------------------------------------------------------------------- #
# LEAR: LASSO-estimated autoregressive model (Lago, De Ridder & De Schutter 2021)
# --------------------------------------------------------------------------- #
class LEAR(Model):
    """24 hour-specific linear models with LASSO regularisation.

    Features for target (D, h), all known before gate closure on D-1:
      * all 24 prices of D-1, D-2, D-3 and D-7     (96)
      * day-of-week dummies                         (7)
    Prices are standardised and asinh-transformed (variance-stabilising,
    handles negative prices; Uniejewski, Weron & Ziel 2018). The model is
    re-estimated every day on a rolling window, and the LASSO penalty is
    chosen per hour by AIC, so there is no hyper-parameter tuned on the test set.

    Price-only version: no load, wind, hydro or fuel features yet.
    """

    LAGS = (1, 2, 3, 7)

    def __init__(self, window_days: int = 364):
        self.window_days = window_days
        self.name = f"lear_{window_days}d"

    @staticmethod
    def _features(mat: np.ndarray, dows: np.ndarray, idx: np.ndarray) -> np.ndarray:
        parts = [mat[idx - lag] for lag in LEAR.LAGS]
        parts.append(np.eye(7)[dows[idx]])
        return np.hstack(parts)

    def predict(self, history, target_day):
        hist = history.iloc[-(self.window_days + max(self.LAGS)):]
        # append a placeholder row for the target day so lags line up; its
        # values are never used as features or targets.
        raw = np.vstack([hist.to_numpy(), np.full(24, np.nan)])
        days = hist.index.append(pd.DatetimeIndex([target_day]))
        dows = days.dayofweek.to_numpy()

        train = raw[:-1]
        med = np.median(train)
        mad = np.median(np.abs(train - med)) * 1.4826 or 1.0
        z = np.arcsinh((raw - med) / mad)

        max_lag = max(self.LAGS)
        train_idx = np.arange(max_lag, len(raw) - 1)
        X = self._features(z, dows, train_idx)
        x_new = self._features(z, dows, np.array([len(raw) - 1]))

        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Xs, xs = (X - mu) / sd, (x_new - mu) / sd

        out = np.empty(24)
        for h in range(24):
            y = z[train_idx, h]
            m = LassoLarsIC(criterion="aic", max_iter=200).fit(Xs, y)
            out[h] = m.predict(xs)[0]
        return np.sinh(out) * mad + med


def default_models() -> list[Model]:
    return [NaiveDayBefore(), NaiveWeekBefore(), NaiveWeekday(), MeanLastWeek(),
            LEAR(364), LEAR(728)]
