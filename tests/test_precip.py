# Author: Christian Ricardo Conchari Cabrera (a1504)
import numpy as np
import pandas as pd
import pytest

from fires import precip_select
from fires.backtest import load_series, make_origins
from fires.models import (
    MAX_H,
    PRECIP_LAG_CANDIDATES,
    PRECIP_PUBLICATION_DELAY_WEEKS,
    WEEK,
    lagged_precip_exog,
    make_fourier_arima_oni_precip,
)


def _fake(index: pd.DatetimeIndex, seed: int, scale: float = 0.3) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(np.cumsum(rng.normal(0, scale, len(index))), index=index)


def test_precip_exog_is_lagged_scaled_and_masked() -> None:
    idx = pd.date_range("2012-01-16", periods=200, freq="7D")
    mm = pd.Series(np.arange(200, dtype=float) * 100, index=idx)
    assert list(lagged_precip_exog(mm, idx[100:103], 30)) == [70.0, 71.0, 72.0]
    origin = idx[100]
    ex = lagged_precip_exog(mm, idx[100:130], 21, origin=origin)
    src = idx[100:130] - 21 * WEEK
    published = src <= origin - PRECIP_PUBLICATION_DELAY_WEEKS * WEEK
    assert ex.notna().to_numpy().tolist() == published.tolist()


def test_too_short_precip_lag_rejected() -> None:
    with pytest.raises(ValueError):
        make_fourier_arima_oni_precip(
            2, (0, 1, 2), "n", "precip_3m", MAX_H + PRECIP_PUBLICATION_DELAY_WEEKS - 1
        )


@pytest.mark.parametrize("lag", PRECIP_LAG_CANDIDATES)
def test_forecast_ignores_precip_published_after_origin(lag: int) -> None:
    df = load_series()
    origin = make_origins(df.index)[0]
    train = df["y"].loc[:origin]
    oni = _fake(df.index, seed=0)
    rain = 300 + _fake(df.index, seed=1, scale=20)

    def forecast(precip: pd.Series) -> pd.DataFrame:
        model = make_fourier_arima_oni_precip(
            2, (0, 1, 2), "n", "precip_3m", lag, oni=oni, precip=precip
        )
        return model(train, MAX_H)

    f = forecast(rain)
    assert np.isfinite(f["y_log"]).all()

    published = rain.index <= origin - PRECIP_PUBLICATION_DELAY_WEEKS * WEEK
    late = rain.copy()
    late[~published] += 10_000.0
    pd.testing.assert_frame_equal(f, forecast(late))

    early = rain.copy()
    early[published] += np.linspace(0, 500, published.sum())
    assert not np.allclose(f["y_log"], forecast(early)["y_log"])


def test_selection_fits_every_candidate_on_identical_rows(monkeypatch) -> None:
    used = []
    real_fit = precip_select.fit_sarimax

    def spy(y, *args, extra_exog=None, **kwargs):
        rows = y.notna()
        if extra_exog is not None:
            rows &= extra_exog.notna().all(axis=1)
        used.append(y.index[rows])
        return real_fit(y, *args, extra_exog=extra_exog, **kwargs)

    monkeypatch.setattr(precip_select, "fit_sarimax", spy)
    table = precip_select.run()
    assert len(used) == len(table) == 2 + 2 * len(PRECIP_LAG_CANDIDATES)
    assert all(rows.equals(used[0]) for rows in used)
    assert (table["n_rows"] == len(used[0])).all()
    assert used[0][-1] <= precip_select.IDENT_END
