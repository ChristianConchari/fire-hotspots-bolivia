# Author: Christian Ricardo Conchari Cabrera (a1504)
import numpy as np
import pandas as pd
import pytest

from fires.backtest import load_series, make_origins, rolling_origin
from fires.extra_models import (
    ets_stl,
    fit_lag_regression,
    lag_regression,
    simulate_ets_stl,
    simulate_lag_regression,
)

MODELS = (ets_stl, lag_regression)


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_series()


@pytest.mark.parametrize("model", MODELS)
def test_no_future_leakage(df, model) -> None:
    origins = make_origins(df.index)[[0, 40]]
    for origin in origins:
        changed = df.copy()
        changed.loc[changed.index > origin, ["y", "hotspots"]] = 99.0
        a = rolling_origin(model, df, origins=pd.DatetimeIndex([origin]))
        b = rolling_origin(model, changed, origins=pd.DatetimeIndex([origin]))
        np.testing.assert_array_equal(a["y_pred"], b["y_pred"])
        assert np.isfinite(a["y_pred"]).all()


@pytest.mark.parametrize("model", MODELS)
def test_missing_weeks_including_the_origin(df, model) -> None:
    train = df["y"].iloc[:400].copy()
    train.iloc[[200, 348, -2, -1]] = np.nan  # -52 from a target, and the last two weeks
    fc = model(train, 12)
    assert np.isfinite(fc).all()
    assert fc.index[0] == train.index[-1] + pd.Timedelta(weeks=1)


def test_lag_regression_drops_incomplete_rows(df) -> None:
    y = df["y"].iloc[:300].copy()
    _, full = fit_lag_regression(y)
    y.iloc[100] = np.nan
    _, gap = fit_lag_regression(y)
    # lost as target, as lags 1-4 of the next weeks and as the seasonal lag
    assert len(full) - len(gap) == 6


@pytest.mark.parametrize("simulate", (simulate_ets_stl, simulate_lag_regression))
def test_simulation_is_seeded(df, simulate) -> None:
    a = simulate(df["y"], 2, np.random.default_rng(1))
    b = simulate(df["y"], 2, np.random.default_rng(1))
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a.to_numpy()).all()
    assert not np.allclose(a[0], a[1])
