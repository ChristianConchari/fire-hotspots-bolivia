# Author: Christian Ricardo Conchari Cabrera (a1504)
import numpy as np
import pandas as pd

from fires.diagnostics import ARCH_LAGS, LB_LAGS, residual_tests


def _arch1(n: int, alpha: float, seed: int) -> pd.Series:
    z = np.random.default_rng(seed).standard_normal(n)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = z[t] * np.sqrt(1 - alpha + alpha * e[t - 1] ** 2)
    return pd.Series(e)


def test_white_noise_is_not_rejected() -> None:
    t = residual_tests(_arch1(1500, 0.0, seed=1), model_df=0)
    assert len(t) == 2 * len(LB_LAGS) + len(ARCH_LAGS)
    assert (t["pvalue"] > 0.01).all()


def test_arch1_shows_in_squares_and_arch_lm_but_not_in_levels() -> None:
    t = residual_tests(_arch1(1500, 0.5, seed=2), model_df=0).set_index(["test", "series", "lag"])
    assert t.loc[("arch_lm", "resid", 4), "pvalue"] < 1e-6
    assert t.loc[("ljung_box", "resid_sq", 12), "pvalue"] < 1e-6
    assert t.loc[("ljung_box", "resid", 52), "pvalue"] > 0.01
