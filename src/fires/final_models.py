# Author: Christian Ricardo Conchari Cabrera (a1504)
"""ETS-STL and lag regression: order selection, backtest, five-model comparison and
simulated series of every fitted model family.

Usage:
    uv run python -m fires.final_models   # results/ CSVs, forecasts and figures

Seasonal naive, B and B+ONI forecasts are read from results/forecasts (``run_baseline``).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fires import compare_oni as co
from fires import extra_models as em
from fires.backtest import FIRST_ORIGIN, RESULTS, load_series
from fires.metrics import EVAL_SETS, comparison_table
from fires.models import (
    ONI_LAG_WEEKS,
    fit_sarimax,
    lagged_oni_exog,
    regular_series,
)
from fires.run_baseline import main as run_backtest
from fires.weekly import PROCESSED

ETS, LAGREG = "ets_stl", "lag_regression"
LABELS = {
    co.NAIVE: "seasonal naive",
    co.B: "B",
    co.BONI: "B+ONI",
    ETS: "ETS-STL",
    LAGREG: "regresión en rezagos",
}
COLORS = {**co.COLORS, ETS: "tab:purple", LAGREG: "tab:red"}
SEED = 2026
N_PATHS = 5


def write_selection(y: pd.Series) -> None:
    """Order selection tables, on the weeks before the first backtest origin only."""
    ident = y[y.index < FIRST_ORIGIN]
    em.select_ets(ident).to_csv(RESULTS / "ets_selection.csv", index=False)
    em.select_lag_order(ident).to_csv(RESULTS / "lag_order_selection.csv", index=False)


def comparison() -> pd.DataFrame:
    """MAE, RMSE, bias and ratio vs naive (median forecast) on common targets."""
    fcs = {m: pd.read_parquet(RESULTS / "forecasts" / f"{m}.parquet") for m in LABELS}
    return comparison_table(fcs, baseline=co.NAIVE)


def plot_mae(table: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, es in zip(axes, EVAL_SETS, strict=True):
        for m, label in LABELS.items():
            d = table[(table["eval_set"] == es) & (table["model"] == m)]
            ax.plot(d["h"], d["mae"], ":" if m == co.NAIVE else "-", marker="o", ms=4,
                    color=COLORS[m], label=label)
        ax.set_title(f"eval_set = {es}")
        ax.set_xlabel("horizonte h (semanas)")
        ax.set_xticks(range(1, 13))
    axes[0].set_ylabel("MAE (hotspots/semana)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def simulate_all(y: pd.Series, oni: pd.Series) -> dict[str, pd.DataFrame]:
    """Paths (log1p scale) of each model family fitted on the full sample."""
    y = regular_series(y)
    oni_lag = lagged_oni_exog(oni, y.index, ONI_LAG_WEEKS)
    fits = {
        co.B: fit_sarimax(y, 2, (0, 1, 2), "n"),
        co.BONI: fit_sarimax(y, 2, (0, 1, 2), "n", extra_exog=oni_lag.to_frame()),
    }
    # one generator per model, so each figure is reproducible on its own
    sims = {
        m: em.simulate_sarimax(res, y.index, N_PATHS, np.random.default_rng(SEED))
        for m, res in fits.items()
    }
    sims[ETS] = em.simulate_ets_stl(y, N_PATHS, np.random.default_rng(SEED))
    sims[LAGREG] = em.simulate_lag_regression(y, N_PATHS, np.random.default_rng(SEED))
    return sims


def plot_simulation(y: pd.Series, paths: pd.DataFrame, label: str, color: str, path) -> None:
    """Original series against the simulated paths, on the log1p and count scales."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    scales = ((np.asarray, "log1p(hotspots)"), (np.expm1, "hotspots/semana"))
    for ax, (transform, ylabel) in zip(axes, scales, strict=True):
        for i in paths.columns:
            ax.plot(paths.index, transform(paths[i]), color=color, lw=0.7, alpha=0.5,
                    label=f"{N_PATHS} trayectorias simuladas" if i == 0 else None)
        ax.plot(y.index, transform(y), "k-", lw=1.1, label="original")
        ax.set_ylabel(ylabel)
    # integrated models drift far above anything observed and would flatten the original
    cap = 2 * np.expm1(y).max()
    above = float((np.expm1(paths) > cap).to_numpy().sum() / paths.notna().to_numpy().sum())
    axes[1].set_ylim(0, cap)
    axes[1].set_title(
        f"eje recortado en 2x el máximo observado; {above:.1%} de los puntos simulados "
        "quedan arriba", fontsize=9)
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"Serie original y simulada: {label} (semilla {SEED})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    df = load_series()
    write_selection(df["y"])
    for name in (ETS, LAGREG):
        run_backtest([name])
    table = comparison()
    table.to_csv(RESULTS / "metrics" / "models_comparison.csv", index=False)
    plot_mae(table, RESULTS / "figures" / "models_mae_by_horizon.png")
    # the whole processed table: lagged ONI may reach before the modelling sample
    oni = pd.read_parquet(PROCESSED)["oni"]
    for m, paths in simulate_all(df["y"], oni).items():
        plot_simulation(df["y"], paths, LABELS[m], COLORS[m],
                        RESULTS / "figures" / f"sim_{m}.png")
    mean = table.groupby(["eval_set", "model"])[["mae", "rmse", "mae_ratio_vs_naive"]].mean()
    print(mean.round(3).to_string())


if __name__ == "__main__":
    main()
