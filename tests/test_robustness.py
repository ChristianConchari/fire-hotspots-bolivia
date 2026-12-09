# Author: Christian Ricardo Conchari Cabrera (a1504)
import numpy as np
import pandas as pd

from fires.backtest import load_series, make_origins, rolling_origin
from fires.models import make_fourier_arima
from fires.robustness import EXTREME_YEARS, exclude_years, mask_years


def test_mask_keeps_index_and_only_blanks_extreme_years() -> None:
    idx = pd.date_range("2018-01-01", "2025-12-29", freq="7D")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    out = mask_years(y)
    extreme = idx.year.isin(EXTREME_YEARS)
    assert out.index.equals(idx)
    assert out[extreme].isna().all()
    pd.testing.assert_series_equal(out[~extreme], y[~extreme])
    assert y.notna().all()  # input untouched


def test_wrapped_model_sees_neither_extreme_years_nor_the_future() -> None:
    df = load_series()
    origins = make_origins(df.index)[[0, -1]]
    seen = []

    def spy(train: pd.Series, h: int) -> pd.Series:
        seen.append(train)
        return pd.Series(0.0, index=pd.date_range(train.index[-1], periods=h + 1, freq="7D")[1:])

    rolling_origin(exclude_years(spy), df, origins=origins)
    for origin, train in zip(origins, seen, strict=True):
        assert train.index.equals(df.index[df.index <= origin])
        assert train[train.index.year.isin(EXTREME_YEARS)].isna().all()


def test_forecast_is_invariant_to_values_of_extreme_years() -> None:
    df = load_series()
    train = df["y"].loc[: make_origins(df.index)[0]]
    altered = train.where(train.index.year != 2019, train + 3.0)
    model = exclude_years(make_fourier_arima(2, (0, 1, 2), "n"))
    pd.testing.assert_frame_equal(model(train, 12), model(altered, 12))
    assert len(model.fitlog) == 2
