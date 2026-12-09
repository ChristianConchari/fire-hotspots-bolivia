# Author: Christian Ricardo Conchari Cabrera (a1504)
"""ETS on the STL-deseasonalised series and least-squares regression on lagged values.

Both work on y = log1p(hotspots) and follow the ``fit_forecast(train, h)`` interface of
``fires.backtest``: everything is estimated from ``train`` alone.

Missing weeks (sensor outages):
* ETS-STL needs a gap-free series, so gaps are linearly interpolated inside the training window.
* The lag regression drops every training row with a missing target or lag; to forecast, a
  missing lag is replaced by the model's own one-step prediction.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.stl import STLForecast

from fires.models import fourier_terms, future_index, regular_series

STL_PERIOD = 52
# Candidates for the deseasonalised series: (A,N,N), (A,A,N) and (A,Ad,N)
ETS_CANDIDATES = {
    "ANN": {"error": "add", "trend": None},
    "AAN": {"error": "add", "trend": "add"},
    "AAdN": {"error": "add", "trend": "add", "damped_trend": True},
}
ETS_SPEC = "ANN"  # lowest AIC on 2012-2020 only (results/ets_selection.csv)

SEASONAL_LAG = 52
LAG_ORDER_CANDIDATES = (1, 2, 3, 4, 6, 8)
LAG_ORDER = 4  # lowest BIC on 2012-2020 only (results/lag_order_selection.csv)
LAG_FOURIER_K = 2  # same annual harmonics as model B


# ---- ETS on the STL-deseasonalised series -----------------------------------------------
def fill_gaps(y: pd.Series) -> pd.Series:
    """Linear interpolation of missing weeks, on a regular 7-day index."""
    return regular_series(y).interpolate(limit_direction="both")


def fit_ets_stl(train: pd.Series, spec: str = ETS_SPEC):
    """STL (period 52) removes the seasonality, ETS models what is left."""
    model = STLForecast(
        fill_gaps(train), ETSModel, model_kwargs=ETS_CANDIDATES[spec], period=STL_PERIOD
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(fit_kwargs={"disp": False})


def ets_stl(train: pd.Series, h: int) -> pd.Series:
    """ETS forecast plus the last year of the STL seasonal component."""
    fc = fit_ets_stl(train).forecast(h)
    return pd.Series(np.asarray(fc), index=future_index(train, h), name="y_log")


# ---- Regression on lagged values (recursive multi-step) ---------------------------------
def _lags(p: int) -> list[int]:
    return [*range(1, p + 1), SEASONAL_LAG]


def lag_design(y: pd.Series, p: int) -> np.ndarray:
    """Row s: constant, y(s-1..s-p), y(s-52) and the annual harmonics of week s."""
    cols = [np.ones(len(y))]
    cols += [y.shift(k).to_numpy(dtype=float) for k in _lags(p)]
    cols += list(fourier_terms(y.index, LAG_FOURIER_K).to_numpy().T)
    return np.column_stack(cols)


def _least_squares(X: np.ndarray, target: np.ndarray, rows: np.ndarray):
    beta = np.linalg.lstsq(X[rows], target[rows], rcond=None)[0]
    return beta, target[rows] - X[rows] @ beta


def _complete_rows(y: pd.Series, p: int) -> np.ndarray:
    """Weeks from position 52 on whose target and lags are all observed."""
    ok = np.isfinite(y.to_numpy(dtype=float)) & np.isfinite(lag_design(y, p)).all(axis=1)
    ok[:SEASONAL_LAG] = False
    return ok


def fit_lag_regression(y: pd.Series, p: int = LAG_ORDER):
    """Least squares on the complete rows. Returns (coefficients, residuals)."""
    return _least_squares(lag_design(y, p), y.to_numpy(dtype=float), _complete_rows(y, p))


def recurse(
    y: np.ndarray, harmonics: np.ndarray, beta: np.ndarray, p: int, noise: np.ndarray
) -> np.ndarray:
    """Fill every NaN of ``y`` from position 52 onwards, in time order, with the one-step
    prediction plus ``noise``; observed values are kept."""
    out = y.copy()
    lags = _lags(p)
    for s in range(SEASONAL_LAG, len(out)):
        if np.isnan(out[s]):
            x = np.concatenate(([1.0], [out[s - k] for k in lags], harmonics[s]))
            out[s] = x @ beta + noise[s]
    return out


def lag_regression(train: pd.Series, h: int) -> pd.Series:
    """Recursive forecast: one one-step model, its predictions are fed back as lags."""
    beta, _ = fit_lag_regression(train)
    idx = future_index(train, h)
    index = train.index.append(idx)
    y = np.concatenate([train.to_numpy(dtype=float), np.full(h, np.nan)])
    harmonics = fourier_terms(index, LAG_FOURIER_K).to_numpy()
    path = recurse(y, harmonics, beta, LAG_ORDER, np.zeros(len(y)))
    if np.isnan(path[-h:]).any():
        raise ValueError("a lag needed by the forecast is missing in the first 52 weeks")
    return pd.Series(path[-h:], index=idx, name="y_log")


# ---- Order selection (identification sample only) ----------------------------------------
def select_ets(y: pd.Series) -> pd.DataFrame:
    """AIC of each ETS candidate on the same STL-deseasonalised series."""
    rows = []
    for spec in ETS_CANDIDATES:
        res = fit_ets_stl(y, spec).model_result
        rows.append({"spec": spec, "aic": res.aic, "bic": res.bic})
    return pd.DataFrame(rows)


def select_lag_order(y: pd.Series) -> pd.DataFrame:
    """Gaussian BIC of each lag order, all fitted on the same target weeks."""
    rows_used = _complete_rows(y, max(LAG_ORDER_CANDIDATES))
    rows = []
    for p in LAG_ORDER_CANDIDATES:
        beta, resid = _least_squares(lag_design(y, p), y.to_numpy(dtype=float), rows_used)
        n = len(resid)
        bic = n * np.log(np.mean(resid**2)) + len(beta) * np.log(n)
        rows.append({"p": p, "n": n, "bic": bic})
    return pd.DataFrame(rows)


# ---- Simulation from the full-sample fit -------------------------------------------------
def _frame(paths: list[np.ndarray], index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(np.column_stack(paths), index=index)


def simulate_sarimax(res, index: pd.DatetimeIndex, n_paths: int, rng) -> pd.DataFrame:
    """Unconditional paths of a fitted SARIMAX over its own sample (log1p scale).

    ``index`` is the index of the fitted series. Paths start at the first week that entered
    the fit (B+ONI has no lagged ONI before that), from the smoothed state of that week.
    """
    first = int(np.argmax(np.isfinite(np.asarray(res.model.endog).ravel())))
    paths = []
    for _ in range(n_paths):
        sim = res.simulate(
            len(index) - first,
            anchor=first,
            initial_state=res.smoothed_state[:, first],
            rng=rng,
        )
        paths.append(np.asarray(sim, dtype=float).ravel())
    return _frame(paths, index[first:])


def simulate_ets_stl(y: pd.Series, n_paths: int, rng) -> pd.DataFrame:
    """ETS paths of the deseasonalised series plus the STL seasonal component."""
    fit = fit_ets_stl(y)
    seasonal = np.asarray(fit.result.seasonal)
    sigma = np.sqrt(fit.model_result.scale)
    paths = [
        np.asarray(
            fit.model_result.simulate(
                len(y), anchor="start", random_errors=rng.normal(0.0, sigma, (len(y), 1))
            )
        )
        + seasonal
        for _ in range(n_paths)
    ]
    return _frame(paths, y.index)


def simulate_lag_regression(y: pd.Series, n_paths: int, rng) -> pd.DataFrame:
    """The fitted recursion driven by Gaussian noise, started from the first 52 weeks."""
    beta, resid = fit_lag_regression(y)
    start = y.to_numpy(dtype=float).copy()
    start[SEASONAL_LAG:] = np.nan
    start[:SEASONAL_LAG] = fill_gaps(y.iloc[:SEASONAL_LAG])
    harmonics = fourier_terms(y.index, LAG_FOURIER_K).to_numpy()
    sigma = resid.std()
    paths = [
        recurse(start, harmonics, beta, LAG_ORDER, rng.normal(0.0, sigma, len(y)))
        for _ in range(n_paths)
    ]
    return _frame(paths, y.index)
