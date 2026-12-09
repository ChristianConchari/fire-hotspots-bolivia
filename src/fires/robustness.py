# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Sensitivity of B and B+ONI to the two extreme fire years, 2019 and 2024, in training.

At every rolling origin the weeks of those calendar years (year of the week's Monday) are set
to NaN in the training series: the weekly grid is kept and the state-space likelihood skips
them. The mask also removes them from the information the forecast conditions on, so for
origins in 2024 (and the first ones of 2025) the result mixes "parameters estimated without
extreme years" with "recent weeks unseen"; ``mae_by_origin_year`` separates both cases.

Usage (after ``run_baseline`` on the two ``*_excl_extreme`` models):
    uv run python -m fires.robustness   # gate3_extreme_years_comparison.csv + figure
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fires import compare_oni as co
from fires.backtest import RESULTS, FitForecast
from fires.metrics import EVAL_SETS, common_targets, mae

EXTREME_YEARS = (2019, 2024)
SUFFIX = "_excl_extreme"
PRIMARY = "median"
BASE_MODELS = (co.B, co.BONI)
MODELS = (co.B, co.B + SUFFIX, co.BONI, co.BONI + SUFFIX)
LABELS = {co.NAIVE: "seasonal naive", co.B: "B", co.B + SUFFIX: "B sin 2019/2024",
          co.BONI: "B+ONI", co.BONI + SUFFIX: "B+ONI sin 2019/2024"}


def mask_years(y: pd.Series, years=EXTREME_YEARS) -> pd.Series:
    """Copy of ``y`` with the weeks of ``years`` set to NaN; the index is unchanged."""
    return y.mask(y.index.year.isin(years))


def exclude_years(fit_forecast: FitForecast, years=EXTREME_YEARS) -> FitForecast:
    """``fit_forecast`` that never sees the target series in ``years`` (regressors are kept)."""

    def masked(train: pd.Series, h: int):
        return fit_forecast(mask_years(train, years), h)

    if hasattr(fit_forecast, "fitlog"):
        masked.fitlog = fit_forecast.fitlog
    return masked


def load() -> dict[str, pd.DataFrame]:
    return {m: pd.read_parquet(RESULTS / "forecasts" / f"{m}.parquet")
            for m in (co.NAIVE, *MODELS)}


def comparison(fcs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``compare_oni.comparison`` plus ``mae_ratio_vs_all_train`` (same model and
    back-transform trained on every year; < 1 means excluding 2019/2024 helps)."""
    t = co.comparison(fcs)
    keys = ["backtransform", "eval_set", "h", "base"]
    t["base"] = t["model"].str.removesuffix(SUFFIX)
    ref = t.loc[t["model"] == t["base"], [*keys, "mae"]].rename(columns={"mae": "mae_all"})
    t = t.merge(ref, on=keys, how="left")
    t["mae_ratio_vs_all_train"] = t["mae"] / t.pop("mae_all")
    return t.drop(columns="base")


def mae_by_origin_year(fcs: dict[str, pd.DataFrame], hs=(1, 4, 8, 12)) -> pd.DataFrame:
    """Median-forecast MAE ratio (excluded / all-train) by year of the origin, on common targets.

    Origins up to 2023 only differ through the masked 2019 (training effect); in 2024 and
    early 2025 the masked weeks are also the most recent history.
    """
    common = common_targets(fcs)
    rows = []
    for base in BASE_MODELS:
        for h in hs:
            a = common[base].query("h == @h")
            b = common[base + SUFFIX].query("h == @h")
            for year, g in a.groupby(a["origin"].dt.year):
                x = b[b["origin"].dt.year == year]
                rows.append({"model": LABELS[base], "origin_year": year, "h": h,
                             "ratio": mae(x["y_true"], x["y_pred"]) / mae(g["y_true"], g["y_pred"]),
                             "n": len(g)})
    return pd.DataFrame(rows)


def plot_mae(table: pd.DataFrame, path=None):
    path = path or RESULTS / "figures" / "gate3_extreme_years_mae.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    primary = table[table["backtransform"] == PRIMARY]
    colors = {co.NAIVE: "tab:gray", co.B: "tab:orange", co.BONI: "tab:green"}
    for ax, es in zip(axes, EVAL_SETS, strict=True):
        for m, label in LABELS.items():
            d = primary[(primary.eval_set == es) & (primary.model == m)]
            style = ":" if m == co.NAIVE else "--" if m.endswith(SUFFIX) else "-"
            ax.plot(d.h, d.mae, style, marker="o", ms=4, color=colors[m.removesuffix(SUFFIX)],
                    label=label)
        ax.set_title(f"eval_set = {es} (pronóstico mediana)")
        ax.set_xlabel("horizonte h (semanas)")
        ax.set_xticks(np.arange(1, 13))
    axes[0].set_ylabel("MAE (hotspots/semana)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def main() -> None:
    fcs = load()
    t = comparison(fcs)
    t.to_csv(RESULTS / "metrics" / "gate3_extreme_years_comparison.csv", index=False)
    plot_mae(t)
    pd.set_option("display.width", 200)
    s = t[(t.backtransform == PRIMARY) & t.h.isin([1, 4, 8, 12]) & (t.model != co.NAIVE)]
    print(s.set_index(["eval_set", "h", "model"])[["mae", "mae_ratio_vs_all_train", "bias", "n"]]
          .round(3).to_string())
    print(mae_by_origin_year(fcs).pivot_table(index=["model", "h"], columns="origin_year",
                                              values="ratio").round(3).to_string())


if __name__ == "__main__":
    main()
