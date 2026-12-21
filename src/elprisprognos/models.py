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

    Price features for target (D, h), all known before gate closure on D-1:
      * all 24 prices of D-1, D-2, D-3 and D-7     (96)
      * day-of-week dummies                         (7)
    Optional exogenous features (must be known before gate closure on D-1):
      * ``daily_exog``  DataFrame indexed by delivery day, one value per day
                        (e.g. holiday flags); the value for D is used.
      * ``hourly_exog`` dict name -> DataFrame (delivery day x hour 0..23), e.g.
                        a weather *forecast*; all 24 values of D are used (Lago et
                        al. 2021 also use D-1; dropped here to keep the feature count
                        well below the number of training days, since the forecast
                        archive only starts in March 2024).
      * ``price_exog``  dict name -> (day x hour) price matrix of another bidding
                        zone. These clear in the *same* auction as SE3, so only
                        D-1 and earlier are known: all 24 values of D-1 are used,
                        never D. Transformed with the SE3 asinh scaling.

    Prices are standardised and asinh-transformed (variance-stabilising, handles
    negative prices; Uniejewski, Weron & Ziel 2018). Hourly exogenous series are
    standardised on the training window. The model is re-estimated every day on a
    rolling window and the LASSO penalty is chosen per hour by AIC, so no
    hyper-parameter is tuned on the test set.
    """

    LAGS = (1, 2, 3, 7)

    def __init__(self, window_days: int = 364, daily_exog: pd.DataFrame | None = None,
                 hourly_exog: dict[str, pd.DataFrame] | None = None,
                 price_exog: dict[str, pd.DataFrame] | None = None, name: str | None = None,
                 horizon: int = 1):
        # horizon h: the forecast is issued on D-h, so the newest known prices are
        # those of D-h (direct multi-step strategy). h = 1 is the day-ahead model.
        self.horizon = horizon
        self.lags = self.LAGS if horizon == 1 else tuple(sorted({horizon, horizon + 1, horizon + 2, 7}))
        self.window_days = window_days
        self.daily_exog = daily_exog
        self.hourly_exog = hourly_exog or {}
        self.price_exog = price_exog or {}
        self.name = name or f"lear_{window_days}d"

    @staticmethod
    def _lagged(mat: np.ndarray, idx: np.ndarray, lags) -> list[np.ndarray]:
        return [mat[idx - lag] for lag in lags]

    def _exog_block(self, days: pd.DatetimeIndex, idx: np.ndarray, n_train: int,
                    med: float, mad: float) -> list[np.ndarray]:
        parts = []
        for name, frame in self.price_exog.items():
            x = np.arcsinh((frame.reindex(days).to_numpy(dtype=float) - med) / mad)
            parts += self._lagged(x, idx, (self.horizon,))  # newest known day only (D-h)
        if self.daily_exog is not None:
            parts.append(self.daily_exog.reindex(days).to_numpy()[idx])
        for name, frame in self.hourly_exog.items():
            x = frame.reindex(days).to_numpy(dtype=float)
            mu, sd = np.nanmean(x[:n_train]), np.nanstd(x[:n_train]) or 1.0
            x = (x - mu) / sd
            parts += self._lagged(x, idx, (0,))
        return parts

    def predict(self, history, target_day):
        max_lag = max(self.lags)
        nph = self.horizon  # placeholder rows D-h+1 .. D (unknown prices)
        hist = history.iloc[-(self.window_days + max_lag):]
        # append placeholder rows up to the target day so lags line up; their
        # price values are never used as features or targets.
        if hist.index[-1] != target_day - pd.Timedelta(days=nph):
            raise ValueError(f"{self.name}: history must end {nph} day(s) before the target")
        raw = np.vstack([hist.to_numpy(), np.full((nph, 24), np.nan)])
        days = hist.index.append(pd.date_range(end=target_day, periods=nph, freq="D"))
        dows = days.dayofweek.to_numpy()

        train = raw[:-nph]
        med = np.median(train)
        mad = np.median(np.abs(train - med)) * 1.4826 or 1.0
        z = np.arcsinh((raw - med) / mad)

        def features(idx):
            parts = self._lagged(z, idx, self.lags) + [np.eye(7)[dows[idx]]]
            return np.hstack(parts + self._exog_block(days, idx, len(raw) - nph, med, mad))

        train_idx = np.arange(max_lag, len(raw) - nph)
        X = features(train_idx)
        x_new = features(np.array([len(raw) - 1]))
        # drop training days with missing exogenous data (e.g. before a source starts)
        ok = ~np.isnan(X).any(axis=1)
        if np.isnan(x_new).any():
            raise ValueError(f"{self.name}: missing exogenous data for {target_day.date()}")
        X, train_idx = X[ok], train_idx[ok]

        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Xs, xs = (X - mu) / sd, (x_new - mu) / sd

        # AIC needs the noise variance. scikit-learn estimates it from an OLS fit,
        # which is impossible when there are fewer training days than features
        # (short calibration windows). Then fall back to var(y), which is what
        # scikit-learn < 1.1 always did and what the original LEAR of Lago et al.
        # (2021) was run with: a feature enters only if it explains about 2/n of
        # the variance, so short windows give sparse models.
        short = len(Xs) <= Xs.shape[1] + 1
        out = np.empty(24)
        for h in range(24):
            y = z[train_idx, h]
            nv = (float(np.var(y)) or 1.0) if short else None
            try:
                m = LassoLarsIC(criterion="aic", max_iter=200, noise_variance=nv).fit(Xs, y)
                out[h] = m.predict(xs)[0]
            except ValueError:
                # scikit-learn's LARS path can fail when several columns are exactly
                # equal (e.g. an hourly input that is constant over the day). Equal
                # columns carry no extra information: drop the copies and refit.
                _, keep = np.unique(Xs, axis=1, return_index=True)
                keep = np.sort(keep)
                m = LassoLarsIC(criterion="aic", max_iter=200, noise_variance=nv).fit(Xs[:, keep], y)
                out[h] = m.predict(xs[:, keep])[0]
        return np.sinh(out) * mad + med


class GBM(Model):
    """Gradient-boosted trees (LightGBM), one global model for all 24 hours.

    Same information set and inputs as ``LEAR``, but with hour-specific features
    in long format (one row per delivery day and hour), so that the trees can
    learn non-linear effects and interactions (e.g. wind matters more at night,
    cold matters more on weekdays). Target: asinh-standardised price, as in LEAR.
    Trees cannot extrapolate beyond the training range, which is the main reason
    to combine them with the linear LEAR in an ensemble.
    """

    PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_jobs=1, verbose=-1)

    def __init__(self, window_days: int = 728, daily_exog: pd.DataFrame | None = None,
                 hourly_exog: dict[str, pd.DataFrame] | None = None,
                 price_exog: dict[str, pd.DataFrame] | None = None, name: str = "gbm",
                 horizon: int = 1):
        self.horizon = horizon      # see LEAR: newest known prices are D-h
        self.window_days = window_days
        self.daily_exog = daily_exog
        self.hourly_exog = hourly_exog or {}
        self.price_exog = price_exog or {}
        self.name = name

    def _features(self, z: np.ndarray, days: pd.DatetimeIndex, idx: np.ndarray,
                  med: float, mad: float) -> np.ndarray:
        """Return array (len(idx) * 24, n_features), row order day-major."""
        n = len(idx)
        hours = np.tile(np.arange(24), n)

        def per_hour(mat):  # (n, 24) -> (n*24,)
            return mat.reshape(-1)

        def daily(vec):     # (n,) -> (n*24,)
            return np.repeat(vec, 24)

        h = self.horizon
        cols = [hours, daily(days.dayofweek.to_numpy()[idx]).astype(float)]
        for lag in sorted({h, h + 1, 7}):
            cols.append(per_hour(z[idx - lag]))
        d1 = z[idx - h]   # newest known day
        cols += [daily(d1.mean(1)), daily(d1.min(1)), daily(d1.max(1)), daily(d1[:, -1])]
        if self.daily_exog is not None:
            de = self.daily_exog.reindex(days).to_numpy(dtype=float)[idx]
            cols += [daily(de[:, j]) for j in range(de.shape[1])]
        for frame in self.hourly_exog.values():
            x = frame.reindex(days).to_numpy(dtype=float)[idx]
            cols += [per_hour(x), daily(x.mean(1))]
        for frame in self.price_exog.values():
            x = np.arcsinh((frame.reindex(days).to_numpy(dtype=float) - med) / mad)[idx - h]  # D-h only
            cols += [per_hour(x), daily(x.mean(1))]
        return np.column_stack(cols)

    def predict(self, history, target_day):
        import lightgbm as lgb

        nph = self.horizon
        hist = history.iloc[-(self.window_days + 7):]
        if hist.index[-1] != target_day - pd.Timedelta(days=nph):
            raise ValueError(f"{self.name}: history must end {nph} day(s) before the target")
        raw = np.vstack([hist.to_numpy(), np.full((nph, 24), np.nan)])
        days = hist.index.append(pd.date_range(end=target_day, periods=nph, freq="D"))
        train = raw[:-nph]
        med = np.median(train)
        mad = np.median(np.abs(train - med)) * 1.4826 or 1.0
        z = np.arcsinh((raw - med) / mad)

        train_idx = np.arange(7 + nph - 1, len(raw) - nph)
        X = self._features(z, days, train_idx, med, mad)
        y = z[train_idx].reshape(-1)
        x_new = self._features(z, days, np.array([len(raw) - 1]), med, mad)
        model = lgb.LGBMRegressor(objective="l1", random_state=0, **self.PARAMS)
        model.fit(X, y)  # LightGBM handles missing exogenous values natively
        return np.sinh(model.predict(x_new)) * mad + med


class Ensemble(Model):
    """Simple average of member forecasts (equal weights: no weights fitted on test data)."""

    def __init__(self, members: list[Model], name: str):
        self.members = members
        self.name = name

    def predict(self, history, target_day):
        return np.mean([m.predict(history, target_day) for m in self.members], axis=0)


def default_models(calendar: pd.DataFrame | None = None,
                   weather: dict[str, pd.DataFrame] | None = None,
                   neighbours: dict[str, pd.DataFrame] | None = None) -> list[Model]:
    """Benchmarks, price-only LEAR and, when inputs are given, LEAR with exogenous data."""
    models: list[Model] = [NaiveDayBefore(), NaiveWeekBefore(), NaiveWeekday(), MeanLastWeek(),
                           LEAR(364), LEAR(728)]
    if calendar is not None:
        models.append(LEAR(728, daily_exog=calendar, name="lear_728d_cal"))
    if neighbours:
        models.append(LEAR(728, daily_exog=calendar, price_exog=neighbours, name="lear_728d_cal_nb"))
    if weather:
        models.append(LEAR(728, daily_exog=calendar, hourly_exog=weather, name="lear_728d_cal_wx"))
    if weather and neighbours:
        lear = LEAR(728, daily_exog=calendar, hourly_exog=weather, price_exog=neighbours,
                    name="lear_728d_cal_wx_nb")
        gbm = GBM(728, daily_exog=calendar, hourly_exog=weather, price_exog=neighbours,
                  name="gbm_cal_wx_nb")
        models += [lear, gbm, Ensemble([lear, gbm], name="ens_lear_gbm_cal_wx_nb")]
    return models
