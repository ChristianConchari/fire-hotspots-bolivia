# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Forecasting models. Each is a ``fit_forecast(train, h) -> Series`` on the log1p scale."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

WEEK = pd.Timedelta(days=7)


def future_index(train: pd.Series, h: int) -> pd.DatetimeIndex:
    """The h weekly Mondays that follow the last week of ``train``."""
    return pd.DatetimeIndex([train.index[-1] + WEEK * k for k in range(1, h + 1)])


def seasonal_naive(train: pd.Series, h: int) -> pd.Series:
    """y_hat(t+h) = y(t+h-52): the same ISO week one year earlier (364 days).

    If that week is NaN (sensor outage), fall back to lag 104. Needs h <= 52 so every
    source week is inside ``train``. Stays NaN if both lags are missing.
    """
    if h > 52:
        raise ValueError("seasonal_naive supports h <= 52")
    idx = future_index(train, h)
    out = []
    for t in idx:
        v = train.get(t - 52 * WEEK, np.nan)
        if pd.isna(v):
            v = train.get(t - 104 * WEEK, np.nan)
        out.append(v)
    return pd.Series(out, index=idx, name="y_pred", dtype=float)


# ---- Fourier-ARIMA (dynamic harmonic regression) ---------------------------------------
FOURIER_ORIGIN = pd.Timestamp("2012-01-02")  # a Monday; time zero of the harmonics
FOURIER_PERIOD = 365.25 / 7  # weeks per year (52.1775)


def fourier_terms(index: pd.DatetimeIndex, K: int) -> pd.DataFrame:
    """Annual harmonics sin_k, cos_k (k = 1..K) with period 52.1775 weeks.

    t = (week - 2012-01-02).days / 7, so the phase stays right across 53-week years.
    Deterministic, hence generating them for future weeks leaks nothing.
    """
    index = pd.DatetimeIndex(index)
    t = np.asarray((index - FOURIER_ORIGIN).days, dtype=float) / 7.0
    cols = {}
    for k in range(1, K + 1):
        angle = 2 * np.pi * k * t / FOURIER_PERIOD
        cols[f"sin_{k}"] = np.sin(angle)
        cols[f"cos_{k}"] = np.cos(angle)
    return pd.DataFrame(cols, index=index)


def regular_series(y: pd.Series) -> pd.Series:
    """Same values on an index with an explicit 7-day frequency (SARIMAX likes that)."""
    idx = pd.date_range(y.index[0], periods=len(y), freq="7D")
    return pd.Series(y.to_numpy(dtype=float), index=idx, name=y.name)


PUBLICATION_DELAY_WEEKS = 9  # ONI of a month is published ~1 month after it ends (~8-9 weeks)
MAX_H = 12
ONI_LAG_CANDIDATES = (21, 26, 34, 43)  # weeks (~5, 6, 8, 10 months); all >= MAX_H + delay
ONI_LAG_WEEKS = 34  # chosen on 2012-2020 only (results/oni_lag_selection.csv, lowest AIC)

# CHIRPS v2.0 final monthly is released ~3 weeks after month-end, and the month of a week's
# Thursday can end up to ~4 weeks after that week: 9 weeks is conservative.
PRECIP_PUBLICATION_DELAY_WEEKS = 9
PRECIP_FEATURES = ("precip_3m", "precip_6m")
PRECIP_LAG_CANDIDATES = (21, 26, 34, 43)
PRECIP_SCALE = 100.0  # mm per unit of the precipitation regressor (numerical stability)


def _lagged_exog(
    series: pd.Series,
    index: pd.DatetimeIndex,
    lag_weeks: int,
    delay_weeks: int,
    origin: pd.Timestamp | None,
    name: str,
) -> pd.Series:
    """series(week - lag_weeks) for each week in ``index``.

    With ``origin`` given, only values published by then count: series(w) is usable at origin
    t iff w <= t - delay_weeks. Anything later is treated as missing (NaN), so the caller
    cannot see it. Weeks whose lagged value is unavailable come back NaN.
    """
    src = pd.DatetimeIndex(index) - WEEK * lag_weeks
    vals = series.reindex(src).to_numpy(dtype=float)
    if origin is not None:
        vals = np.where(src <= origin - WEEK * delay_weeks, vals, np.nan)
    return pd.Series(vals, index=pd.DatetimeIndex(index), name=name)


def lagged_oni_exog(
    oni: pd.Series, index: pd.DatetimeIndex, lag_weeks: int, origin: pd.Timestamp | None = None
) -> pd.Series:
    """ONI used for each week in ``index``: oni(week - lag_weeks), see ``_lagged_exog``."""
    return _lagged_exog(oni, index, lag_weeks, PUBLICATION_DELAY_WEEKS, origin, "oni_lag")


def lagged_precip_exog(
    precip: pd.Series, index: pd.DatetimeIndex, lag_weeks: int, origin: pd.Timestamp | None = None
) -> pd.Series:
    """Precipitation regressor: precip(week - lag_weeks) / PRECIP_SCALE, see ``_lagged_exog``.

    ``precip`` is in mm, so coefficients of this regressor are per 100 mm.
    """
    return _lagged_exog(precip / PRECIP_SCALE, index, lag_weeks, PRECIP_PUBLICATION_DELAY_WEEKS,
                        origin, "precip_lag")


@dataclass(frozen=True)
class LaggedRegressor:
    column: str  # column of the processed weekly table
    lag_weeks: int
    delay_weeks: int  # publication delay
    build: Callable[..., pd.Series]  # lagged_oni_exog or lagged_precip_exog
    series: pd.Series | None = None  # None: read the column from the processed table


def _oni_regressor(lag_weeks: int, oni: pd.Series | None) -> LaggedRegressor:
    return LaggedRegressor("oni", lag_weeks, PUBLICATION_DELAY_WEEKS, lagged_oni_exog, oni)


def _exog_frames(
    regressors: tuple[LaggedRegressor, ...], train: pd.Series, idx: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training, forecast) regressor frames, using only values published at the origin."""
    origin, h = train.index[-1], len(idx)
    past, future = [], []
    for reg in regressors:
        if h + reg.delay_weeks > reg.lag_weeks:
            raise ValueError(f"{reg.column}: lag_weeks={reg.lag_weeks} too short for h={h}: "
                             f"needs >= {h + reg.delay_weeks}")
        series = reg.series
        if series is None:
            from fires.weekly import PROCESSED

            series = pd.read_parquet(PROCESSED)[reg.column]
        past.append(reg.build(series, train.index, reg.lag_weeks, origin))
        fc = reg.build(series, idx, reg.lag_weeks, origin)
        if fc.isna().any():
            raise ValueError(f"{reg.column} not yet published for a forecast week")
        future.append(fc)
    return pd.concat(past, axis=1), pd.concat(future, axis=1)


def fit_sarimax(y: pd.Series, K: int, order, trend: str, seasonal_order=(0, 0, 0, 0),
                extra_exog: pd.DataFrame | None = None):
    """SARIMAX on y (NaN allowed) with K Fourier harmonics (+ optional extra regressors).

    Rows where an extra regressor is NaN are dropped from the likelihood: y is set to NaN
    there and the regressor filled with 0 (a missing y adds no information).
    Returns the results.
    """
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = regular_series(y)
    parts = [fourier_terms(y.index, K)] if K > 0 else []
    if extra_exog is not None:
        ex = pd.DataFrame(extra_exog).copy()
        ex.index = y.index
        bad = ex.isna().any(axis=1).to_numpy()
        y = y.copy()
        y[bad] = np.nan
        parts.append(ex.fillna(0.0))
    exog = pd.concat(parts, axis=1) if parts else None
    mod = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order, trend=trend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mod.fit(disp=False, maxiter=200)


def one_step_residuals(res) -> pd.Series:
    """In-sample one-step residuals of a fit, burn-in and missing weeks dropped."""
    # Burn-in counts from the first OBSERVED week (the ONI model has a NaN prefix, where the
    # diffuse initial residual would otherwise slip in and blow up mean(exp(e))).
    first = int(np.argmax(np.isfinite(np.asarray(res.model.endog, dtype=float).ravel())))
    skip = first + res.loglikelihood_burn
    e = res.resid.iloc[skip:]
    return e[np.isfinite(e)]


def resid_stats(res) -> tuple[float, float]:
    """(Duan smearing factor, residual variance) of ``one_step_residuals``.

    Residuals come from the training sample only, so they are available at the origin. Both
    are on the log1p scale.
    """
    e = one_step_residuals(res).to_numpy()
    return float(np.mean(np.exp(e))), float(np.var(e))


def _make_factory(K: int, order, trend: str, regressors: tuple[LaggedRegressor, ...] = ()):
    fitlog: list[dict] = []

    def fit_forecast(train: pd.Series, h: int) -> pd.DataFrame:
        """Columns: y_log (log1p-scale mean), duan (smearing factor), sigma2 (resid variance)."""
        idx = future_index(train, h)
        entry = {"origin": train.index[-1], "converged": False, "error": ""}
        fitlog.append(entry)
        nan = np.full(h, np.nan)
        out = {"y_log": nan, "duan": nan, "sigma2": nan}
        try:
            extra = fexog = None
            if regressors:
                extra, fexog = _exog_frames(regressors, train, idx)
            res = fit_sarimax(train, K, order, trend, extra_exog=extra)
            entry["converged"] = bool(res.mle_retvals.get("converged", False))
            parts = [fourier_terms(idx, K)] if K > 0 else []
            if fexog is not None:
                parts.append(fexog)
            exog = pd.concat(parts, axis=1) if parts else None
            fc = res.forecast(h, exog=exog).to_numpy()
            duan, sigma2 = resid_stats(res)
            out = {"y_log": fc, "duan": np.full(h, duan), "sigma2": np.full(h, sigma2)}
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {e}"
        return pd.DataFrame(out, index=idx)

    fit_forecast.fitlog = fitlog
    return fit_forecast


def make_fourier_arima(K: int, order, trend: str):
    """Factory: fit_forecast(train, h) for Fourier terms + ARIMA(order) errors (log1p scale).

    Returns a DataFrame (y_log, duan, sigma2), see ``rolling_origin`` for the back-transforms.
    The returned function keeps ``fit_forecast.fitlog``: one dict per call with the origin,
    convergence flag and any exception. A non-converged fit is still used; a failed fit
    returns NaN forecasts.
    """
    return _make_factory(K, order, trend)


def _check_lag(lag_weeks: int, delay_weeks: int) -> None:
    if lag_weeks < MAX_H + delay_weeks:
        raise ValueError(f"lag_weeks must be >= {MAX_H + delay_weeks} (no leakage)")


def make_fourier_arima_oni(K: int, order, trend: str, lag_weeks: int, oni: pd.Series | None = None):
    """Like ``make_fourier_arima`` plus ONI lagged ``lag_weeks`` as an extra regressor.

    The ONI for target week s is oni(s - lag_weeks). It must have been published at the
    origin t: s - lag <= t - PUBLICATION_DELAY_WEEKS for every h <= 12, i.e. lag >= 21.
    Values after t - 9 weeks are masked and never reach the model. ``oni`` is a weekly
    series (default: the ``oni`` column of the processed weekly table).
    """
    _check_lag(lag_weeks, PUBLICATION_DELAY_WEEKS)
    return _make_factory(K, order, trend, (_oni_regressor(lag_weeks, oni),))


def make_fourier_arima_oni_precip(
    K: int,
    order,
    trend: str,
    feature: str,
    precip_lag_weeks: int,
    oni: pd.Series | None = None,
    precip: pd.Series | None = None,
):
    """B + ONI (lag ONI_LAG_WEEKS) + accumulated precipitation lagged ``precip_lag_weeks``.

    ``feature`` is one of PRECIP_FEATURES; the regressor enters the model divided by
    PRECIP_SCALE (units of 100 mm). Precipitation after origin - PRECIP_PUBLICATION_DELAY_WEEKS
    is masked, so the lag must be >= 21 for h <= 12. ``oni`` and ``precip`` (mm) are weekly
    series (default: the columns of the processed weekly table).
    """
    if feature not in PRECIP_FEATURES:
        raise ValueError(f"unknown precipitation feature {feature!r}")
    _check_lag(precip_lag_weeks, PRECIP_PUBLICATION_DELAY_WEEKS)
    rain = LaggedRegressor(feature, precip_lag_weeks, PRECIP_PUBLICATION_DELAY_WEEKS,
                           lagged_precip_exog, precip)
    return _make_factory(K, order, trend, (_oni_regressor(ONI_LAG_WEEKS, oni), rain))
