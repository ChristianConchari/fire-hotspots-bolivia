# Author: Christian Ricardo Conchari Cabrera (a1504)
import numpy as np
import pandas as pd
import pytest

from fires import spectral


@pytest.mark.parametrize("estimate", [spectral.periodogram, spectral.welch_psd])
def test_recovers_a_52_week_sinusoid(estimate) -> None:
    n = 52 * 14
    noise = np.random.default_rng(0).normal(0, 0.3, n)
    y = pd.Series(np.sin(2 * np.pi * np.arange(n) / 52) + 0.001 * np.arange(n) + noise)
    top = spectral.top_peaks(estimate(y)).iloc[0]
    assert top["period_weeks"] == pytest.approx(52, rel=0.02)
    assert not top["in_enso_band"]
    assert 0 < top["variance_share"] <= 1


def test_enso_band_peak_is_reported_even_when_small() -> None:
    f = np.arange(1, 365) / 728
    psd = pd.Series(1e-6, index=f)
    for j in range(100, 200, 10):  # ten strong short-period peaks
        psd.iloc[j] = 10.0
    psd.iloc[3] = 0.5  # period 182 weeks
    t = spectral.top_peaks(psd, n=5)
    assert len(t) == 6
    assert t.iloc[-1]["in_enso_band"] and t.iloc[-1]["period_weeks"] == pytest.approx(182)
