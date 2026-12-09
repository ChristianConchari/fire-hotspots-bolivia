# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Spectral analysis of y = log1p(hotspots), 2012-2025: raw periodogram and Welch PSD.

The series is the 'full' sample of ``eda.identification_samples`` (interior outage weeks
linearly interpolated in log space, trailing partial week dropped). Both estimates remove a
linear trend and use fs = 1, so frequencies are cycles per week. The record is about 14 years:
a 2-7 year (ENSO) cycle repeats only 2-7 times, so that band has very coarse resolution.

Usage:
    uv run python -m fires.spectral   # spectral_peaks.csv + figure
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from fires import eda
from fires.backtest import RESULTS
from fires.models import FOURIER_PERIOD

# five annual cycles per segment: the annual frequency falls on a Welch bin
NPERSEG = round(5 * FOURIER_PERIOD)
ENSO_BAND = (104.0, 364.0)  # period in weeks (2-7 years)
BANDS = {"annual 48-57w": (48.0, 57.0), "semiannual 24-28w": (24.0, 28.0),
         "ENSO 104-364w": ENSO_BAND}
TOP_N = 8


def periodogram(y: pd.Series) -> pd.Series:
    """Raw periodogram (boxcar window, linear detrend), indexed by frequency without f = 0."""
    f, p = signal.periodogram(y.to_numpy(dtype=float), fs=1.0, detrend="linear")
    return pd.Series(p[1:], index=pd.Index(f[1:], name="frequency"))


def welch_psd(y: pd.Series, nperseg: int = NPERSEG) -> pd.Series:
    """Welch PSD (Hann window, 50 % overlap, linear detrend per segment), without f = 0."""
    f, p = signal.welch(y.to_numpy(dtype=float), fs=1.0, nperseg=nperseg, detrend="linear")
    return pd.Series(p[1:], index=pd.Index(f[1:], name="frequency"))


def in_band(frequency: np.ndarray, band=ENSO_BAND) -> np.ndarray:
    period = 1.0 / np.asarray(frequency, dtype=float)
    return (period >= band[0]) & (period <= band[1])


def band_share(psd: pd.Series, band) -> float:
    """Share of the total power in the bins whose period (weeks) lies in ``band``."""
    return float(psd[in_band(psd.index, band)].sum() / psd.sum())


def top_peaks(psd: pd.Series, n: int = TOP_N) -> pd.DataFrame:
    """The ``n`` highest local maxima, plus the highest one in the ENSO band if not among them.

    The first and last bins are never peaks (a spectrum still rising at the lowest frequency
    is not a resolved cycle). ``variance_share`` is the power of the peak bin over the total (leakage into the
    neighbouring bins is not added). A band with no local maximum contributes no extra row.
    """
    idx = signal.find_peaks(psd.to_numpy())[0]
    peaks = psd.iloc[idx].sort_values(ascending=False)
    t = pd.DataFrame({"rank": np.arange(1, len(peaks) + 1), "frequency": peaks.index,
                      "period_weeks": 1.0 / peaks.index, "power": peaks.to_numpy()})
    t["period_years"] = t["period_weeks"] / FOURIER_PERIOD
    t["variance_share"] = t["power"] / psd.sum()
    t["in_enso_band"] = in_band(t["frequency"])
    keep = t["rank"] <= n
    keep |= t.index.isin(t.index[t["in_enso_band"]][:1])
    return t[keep].reset_index(drop=True)


def peaks_table(y: pd.Series) -> pd.DataFrame:
    parts = []
    for method, psd in (("periodogram", periodogram(y)), ("welch", welch_psd(y))):
        t = top_peaks(psd)
        t.insert(0, "method", method)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def series() -> pd.Series:
    return eda.identification_samples()[0]["full"]


def plot_spectrum(y: pd.Series, path=None):
    path = path or RESULTS / "figures" / "spectral_periodogram.png"
    raw, smooth = periodogram(y), welch_psd(y)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.loglog(1 / raw.index, raw.values, color="tab:gray", lw=0.8, label="periodograma")
    ax.loglog(1 / smooth.index, smooth.values, color="tab:blue", lw=1.8,
              label=f"Welch (Hann, nperseg={NPERSEG}, 50 % solape)")
    ax.axvspan(*ENSO_BAND, color="tab:orange", alpha=0.15, lw=0, label="banda ENSO (2-7 años)")
    for weeks, ls in ((52, "--"), (26, ":")):
        ax.axvline(weeks, color="tab:red", ls=ls, lw=1, label=f"{weeks} semanas")
    ax.set_xticks([2, 4, 8, 13, 26, 52, 104, 208, 364, 728],
                  [str(v) for v in (2, 4, 8, 13, 26, 52, 104, 208, 364, 728)])
    ax.minorticks_off()
    ax.set_ylim(bottom=1e-3)
    ax.set_xlabel("periodo (semanas, escala log)")
    ax.set_ylabel("densidad de potencia (escala log)")
    ax.set_title("Espectro de y = log1p(hotspots), 2012-2025")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def main() -> None:
    y = series()
    t = peaks_table(y)
    t.to_csv(RESULTS / "spectral_peaks.csv", index=False)
    plot_spectrum(y)
    print(f"n = {len(y)}, {y.index[0]:%Y-%m-%d} -> {y.index[-1]:%Y-%m-%d}")
    print(t.to_string(index=False, float_format="%.4g"))
    for name, psd in (("periodogram", periodogram(y)), ("welch", welch_psd(y))):
        print(name, {k: round(band_share(psd, v), 4) for k, v in BANDS.items()})


if __name__ == "__main__":
    main()
