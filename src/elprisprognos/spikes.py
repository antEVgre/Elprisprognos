"""Price-spike model: the probability that an hour clears far above recent prices.

The mean models (LEAR, LightGBM) are fitted to a median-like target and miss the
few hours a year when the system is tight. This module asks a different question,
hour by hour: *will this hour be a spike?*

Definition, known before gate closure: an hour of delivery day D is a spike when
its price exceeds the 95th percentile of all hourly SE3 prices of the last 90 known
days. The threshold moves with the price level, so a spike means "expensive compared
with the last three months", not "above X EUR/MWh".

Three ingredients, all point-in-time (issued on D-1 before 11:00 CET):

``implied_probability``  what the production forecast already says: its own errors
                         over the last 182 days, on the asinh scale, turned into
                         P(price > threshold). This is the benchmark to beat.
``spike_features``       tightness of the system in the hour (load, wind and solar,
                         German residual load, nuclear outages), *how much each has
                         changed since yesterday* (the level is already in yesterday's
                         price), yesterday's prices relative to the threshold, and the
                         production forecast relative to the threshold.
``walk_forward``         classifiers re-estimated every ``refit`` days on days < D only.

``spike_forecast`` puts them together. The probability is the plain average of the
implied probability, a LightGBM classifier on the fundamentals and a small logistic
regression that also sees the production forecast. The point forecast is then moved
towards the typical spike price in proportion to the probability; it is never lowered.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

WINDOW = 90             # days behind the threshold
LEVEL = 0.95            # quantile of the hourly prices in that window
ERROR_WINDOW = 182      # days of forecast errors behind the implied probability
EPS = 0.005             # probabilities are kept inside [EPS, 1 - EPS]


def spike_threshold(m: pd.DataFrame, days: pd.DatetimeIndex, window: int = WINDOW,
                    level: float = LEVEL) -> pd.Series:
    """Threshold (EUR/MWh) per delivery day D from the prices of D-window .. D-1."""
    one = pd.Timedelta(days=1)
    return pd.Series({d: np.nanquantile(m.loc[d - window * one:d - one].to_numpy(), level)
                      for d in days}, name="threshold")


def implied_probability(m: pd.DataFrame, point: pd.DataFrame, thr: pd.Series,
                        window: int = ERROR_WINDOW, min_days: int = 60) -> pd.DataFrame:
    """P(price > threshold) implied by the point forecast and its own past errors.

    Same method as the published quantiles (``empirical_asinh``): errors per hour on
    the asinh scale over the last ``window`` days before D. (k + 0.5) / (n + 1)
    keeps the empirical frequency away from exactly 0 and 1."""
    days = point.index
    y = m.reindex(days)
    y_, x_ = y.to_numpy(), point.to_numpy()
    out = np.full(x_.shape, np.nan)
    for i, d in enumerate(days):
        lo = max(0, i - window)
        if i - lo < min_days or d not in thr.index:
            continue
        a, x = y_[lo:i], x_[lo:i]
        s = max(float(np.nanmedian(np.abs(a - np.nanmedian(a)))), 1.0)
        err = np.arcsinh(a / s) - np.arcsinh(x / s)
        need = np.arcsinh(thr[d] / s) - np.arcsinh(x_[i] / s)   # error needed to pass the threshold
        out[i] = ((err > need).sum(0) + 0.5) / ((~np.isnan(err)).sum(0) + 1)
    return pd.DataFrame(out, index=days, columns=point.columns)


def spike_features(m: pd.DataFrame, thr: pd.Series, hourly: dict[str, pd.DataFrame],
                   daily: pd.DataFrame, neighbours: dict[str, pd.DataFrame],
                   members: dict[str, pd.DataFrame] | None = None,
                   implied: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (delivery_day, hour) for the days in ``thr``.

    Prices enter as D-1 and earlier only; ``hourly`` holds forecasts for D that are
    known on D-1. ``members`` are the production model's point forecasts for D."""
    days = thr.index
    t = thr.to_numpy()[:, None]
    full = pd.date_range(days.min() - pd.Timedelta(days=8), days.max(), freq="D")
    prices = m.reindex(full)

    def lag(frame: pd.DataFrame, k: int) -> np.ndarray:
        return frame.reindex(days - pd.Timedelta(days=k)).to_numpy(dtype=float)

    def rep(v: np.ndarray) -> np.ndarray:           # daily value -> 24 hours
        return np.repeat(np.asarray(v, dtype=float).reshape(-1, 1), 24, axis=1)

    f: dict[str, np.ndarray] = {
        "hour": np.tile(np.arange(24.0), (len(days), 1)),
        "dow": rep(days.dayofweek),
        "threshold": rep(thr),
    }
    d1 = lag(prices, 1) / t
    f |= {"price_d1": d1, "price_d2": lag(prices, 2) / t, "price_d7": lag(prices, 7) / t,
          "price_d1_mean": rep(d1.mean(1)), "price_d1_max": rep(d1.max(1)),
          "price_d1_last": rep(d1[:, -1]), "spike_share_d1": rep((d1 > 1).mean(1))}
    for a, frame in neighbours.items():
        x = lag(frame, 1) / t
        f |= {f"{a}_d1": x, f"{a}_d1_max": rep(x.max(1))}
    for c in daily:
        f[c] = rep(daily[c].reindex(days))

    # demand that hydro, imports and thermal plants must cover in SE3 and to the south
    tight = dict(hourly)
    if {"load_fc_SE_3", "vre_nordic_south"} <= set(hourly):
        res = hourly["load_fc_SE_3"] - hourly["vre_nordic_south"]
        if "nuclear_out_SE3" in daily:
            res = res.add(daily["nuclear_out_SE3"].reindex(res.index), axis=0)
        tight["res_load_SE3"] = res
    for name, frame in tight.items():
        x, y = frame.reindex(days).to_numpy(dtype=float), lag(frame, 1)
        f |= {name: x, f"{name}_max": rep(x.max(1)), f"{name}_chg": x - y,
              f"{name}_chg_mean": rep((x - y).mean(1))}

    if members:
        for name, frame in members.items():
            f[f"fc_{name}"] = frame.reindex(days).to_numpy(dtype=float) / t
        f["fc_mean"] = np.mean([f[f"fc_{n}"] for n in members], axis=0)
        f["fc_max"] = rep(f["fc_mean"].max(1))
    if implied is not None:
        p = implied.reindex(days).to_numpy(dtype=float)
        f["implied_logit"] = np.log(p / (1 - p))
    idx = pd.MultiIndex.from_product([days, range(24)], names=["delivery_day", "hour_"])
    return pd.DataFrame({k: v.reshape(-1) for k, v in f.items()}, index=idx)


# --------------------------------------------------------------------------- #
# Classifiers
# --------------------------------------------------------------------------- #
class GBMClassifier:
    """LightGBM on log loss. Strongly regularised: spikes come in a few dozen
    episodes, so the effective sample is far smaller than the number of hours."""

    PARAMS = dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0,
                  n_jobs=1, verbose=-1, random_state=0)

    def __init__(self, columns: list[str]):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        import lightgbm as lgb
        self.model = lgb.LGBMClassifier(objective="binary", **self.PARAMS)
        self.model.fit(X[self.columns].to_numpy(), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns].to_numpy())[:, 1]


class LogisticClassifier:
    """Ridge-penalised logistic regression on a handful of tightness inputs."""

    def __init__(self, columns: list[str], alpha: float = 10.0):
        self.columns, self.alpha = columns, alpha       # alpha = L2 penalty (1 / C)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        x = X[self.columns].to_numpy()
        ok = ~np.isnan(x).any(axis=1)
        self.mu, self.sd = x[ok].mean(0), x[ok].std(0)
        self.sd[self.sd == 0] = 1.0
        # scikit-learn 1.10 renamed the penalty from C to alpha = 1 / C
        new = "alpha" in inspect.signature(LogisticRegression).parameters
        penalty = {"alpha": self.alpha} if new else {"C": 1 / self.alpha}
        self.model = LogisticRegression(max_iter=1000, **penalty).fit((x[ok] - self.mu) / self.sd, y[ok])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x = (X[self.columns].to_numpy() - self.mu) / self.sd
        out = np.full(len(x), np.nan)
        ok = ~np.isnan(x).any(axis=1)
        out[ok] = self.model.predict_proba(x[ok])[:, 1]
        return out


def walk_forward(make, X: pd.DataFrame, y: pd.Series, start: str, end: str,
                 train_start: str | None = None, window: int = 728, refit: int = 1,
                 n_jobs: int = -1) -> pd.Series:
    """Out-of-sample predictions for [start, end]; every block of ``refit`` days is
    predicted by a model fitted on days strictly before the first day of the block."""
    day = X.index.get_level_values(0)
    days = pd.date_range(start, end, freq="D")
    blocks = [days[i:i + refit] for i in range(0, len(days), refit)]

    def one(block):
        lo = block[0] - pd.Timedelta(days=window)
        if train_start is not None:
            lo = max(lo, pd.Timestamp(train_start))
        tr = (day >= lo) & (day < block[0]) & y.notna().to_numpy()
        te = (day >= block[0]) & (day <= block[-1])
        model = make().fit(X[tr], y[tr].to_numpy(dtype=float))
        return pd.Series(model.predict(X[te]), index=X.index[te])

    return pd.concat(Parallel(n_jobs=n_jobs)(delayed(one)(b) for b in blocks))


# --------------------------------------------------------------------------- #
# The spike model
# --------------------------------------------------------------------------- #
LOGIT_COLUMNS = ["fc_mean", "fc_lear", "fc_gbm", "res_load_SE3", "res_load_SE3_chg", "res_load_DE",
                 "res_load_DE_chg", "load_fc_SE_3", "vre_nordic_south", "price_d1_max", "DE_d1",
                 "temp_se3"]


def spike_height(m: pd.DataFrame, thr: pd.Series, days: pd.DatetimeIndex,
                 window: int = 365, default: float = 1.25) -> pd.Series:
    """Typical spike price as a multiple of the threshold: the median of price /
    threshold over the spike hours of the last ``window`` days before D (median,
    because a handful of extreme hours would otherwise set the level)."""
    r = m.reindex(thr.index).div(thr, axis=0)
    r = r.where(r > 1)
    out = {}
    for d in days:
        past = r.loc[d - pd.Timedelta(days=window):d - pd.Timedelta(days=1)].to_numpy()
        out[d] = np.nanmedian(past) if (~np.isnan(past)).any() else default
    return pd.Series(out, name="height")


def corrected_point(point: pd.Series, p: pd.Series, spike_price: pd.Series) -> pd.Series:
    """Move the point forecast towards the spike price with weight ``p``; never down."""
    return point + p * (spike_price - point).clip(lower=0)


def spike_forecast(m: pd.DataFrame, hourly: dict[str, pd.DataFrame], daily: pd.DataFrame,
                   neighbours: dict[str, pd.DataFrame], members: dict[str, pd.DataFrame],
                   start: str, end: str, refit: int = 1, n_jobs: int = -1,
                   history: str = "2023-02-01") -> pd.DataFrame:
    """Spike probabilities and the corrected point forecast for [start, end].

    ``members`` = {"lear": ..., "gbm": ...}: the production model's own
    out-of-sample forecasts (day x hour), starting well before ``start``: they
    are both an input and the basis of the implied probability."""
    m = m.asfreq("D")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    point = sum(members.values()) / len(members)
    thr = spike_threshold(m, pd.date_range(history, end))
    implied = implied_probability(m, point.loc[:end], thr)
    args = (hourly, daily, neighbours)
    X = spike_features(m, thr, *args)
    Xf = spike_features(m, thr.loc[point.index.min():], *args, members=members)

    actual = m.reindex(thr.index)
    y = actual.gt(thr, axis=0).astype(float).where(actual.notna())
    y = pd.Series(y.to_numpy().ravel(), index=X.index)
    kw = dict(start=start, end=end, refit=refit, n_jobs=n_jobs)
    fundamentals = list(X.columns)
    p_gbm = walk_forward(lambda: GBMClassifier(fundamentals), X, y, **kw)
    p_logit = walk_forward(lambda: LogisticClassifier(LOGIT_COLUMNS), Xf, y.reindex(Xf.index), **kw)

    days = pd.date_range(start, end)
    flat = lambda f: f.loc[start:end].to_numpy().ravel()                   # noqa: E731
    daily_to_hourly = lambda v: np.repeat(v.loc[start:end].to_numpy(), 24)  # noqa: E731
    out = pd.DataFrame({"actual": flat(actual), "threshold": daily_to_hourly(thr),
                        "height": daily_to_hourly(spike_height(m, thr, days)),
                        "point": flat(point), "p_implied": flat(implied),
                        "p_gbm": p_gbm, "p_logit": p_logit}, index=p_gbm.index)
    out["spike"] = y.reindex(out.index)
    # mean over the members that exist (a missing input leaves the logistic model out)
    out["p_spike"] = out[["p_implied", "p_gbm", "p_logit"]].mean(axis=1)
    out["point_spike"] = corrected_point(out.point, out.p_spike, out.threshold * out.height)
    return out


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def brier(p: pd.Series, y: pd.Series) -> pd.Series:
    """Squared error of the probability, per hour (a proper score; lower is better)."""
    return (p.clip(EPS, 1 - EPS) - y) ** 2


def log_loss(p: pd.Series, y: pd.Series) -> pd.Series:
    p = p.clip(EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def dm_daily(loss_a: pd.Series, loss_b: pd.Series, lags: int = 7) -> tuple[float, float]:
    """Diebold-Mariano on daily mean losses (Newey-West, lag 7). Negative = a better."""
    d = (loss_a - loss_b).groupby(level=0).mean().dropna().to_numpy()
    dc, n = d - d.mean(), len(d)
    var = dc @ dc / n + sum(2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
                            for k in range(1, lags + 1))
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def spike_metrics(p: pd.Series, y: pd.Series, alarm: float = 0.5) -> dict:
    """Brier, skill against the base rate, log loss, ranking (AUC, average precision)
    and what an alarm at ``p > alarm`` catches."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    b, rate, hit = brier(p, y).mean(), y.mean(), p > alarm
    return {"brier": b, "skill": 1 - b / (rate * (1 - rate)), "logloss": log_loss(p, y).mean(),
            "auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "mean_p": p.mean(), "rate": rate,
            "precision": float(y[hit].mean()) if hit.any() else np.nan,
            "recall": float(hit[y == 1].mean()), "alarms": int(hit.sum())}
