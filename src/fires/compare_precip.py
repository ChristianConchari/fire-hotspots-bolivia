# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Gate 3 (part 2): seasonal naive vs B vs B+ONI vs B+ONI+precip. Primary forecast: the median
back-transform (the metric is MAE); Duan and sigma2 are reported for the bias analysis.

Usage:
    uv run python -m fires.compare_precip   # gate3_precip_comparison.csv, gate3_precip_dm.csv, figure
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from fires import compare_oni as co
from fires.backtest import RESULTS
from fires.metrics import EVAL_SETS

PRECIP = "fourier_arima012_oni_precip"
PRIMARY = "median"
LABELS = {co.NAIVE: "seasonal naive", co.B: "B", co.BONI: "B+ONI", PRECIP: "B+ONI+precip"}
COLORS = {**co.COLORS, PRECIP: "tab:blue"}


def load() -> dict[str, pd.DataFrame]:
    return {**co.load(), PRECIP: pd.read_parquet(RESULTS / "forecasts" / f"{PRECIP}.parquet")}


def comparison(fcs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """``compare_oni.comparison`` on the four models plus ``mae_ratio_vs_BONI``."""
    t = co.comparison(fcs)
    keys = ["backtransform", "eval_set", "h"]
    ref = t.loc[t["model"] == co.BONI, [*keys, "mae"]].rename(columns={"mae": "mae_BONI"})
    # seasonal naive has a single (median) row: compare it with B+ONI's median
    t = t.merge(ref, on=keys, how="left")
    t["mae_ratio_vs_BONI"] = t["mae"] / t.pop("mae_BONI")
    return t


def dm_table(fcs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Diebold-Mariano of B+ONI+precip against B+ONI and against B; d > 0 favours precip."""
    parts = []
    for ref in (co.BONI, co.B):
        t = co.dm_table(fcs, ref=ref, new=PRECIP)
        t = t.rename(columns={"share_oni_better": "share_precip_better"})
        t.insert(0, "reference", LABELS[ref])
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def plot_mae(table: pd.DataFrame, path=None):
    path = path or RESULTS / "figures" / "gate3_precip_mae_by_horizon.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    primary = table[table["backtransform"] == PRIMARY]
    for ax, es in zip(axes, EVAL_SETS, strict=True):
        for m, label in LABELS.items():
            d = primary[(primary.eval_set == es) & (primary.model == m)]
            ax.plot(d.h, d.mae, ":" if m == co.NAIVE else "-", marker="o", ms=4,
                    color=COLORS[m], label=label)
        ax.set_title(f"eval_set = {es} (pronóstico mediana)")
        ax.set_xlabel("horizonte h (semanas)")
        ax.set_xticks(range(1, 13))
    axes[0].set_ylabel("MAE (hotspots/semana)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def main() -> None:
    fcs = load()
    t = comparison(fcs)
    t.to_csv(RESULTS / "metrics" / "gate3_precip_comparison.csv", index=False)
    dm = dm_table(fcs)
    dm.to_csv(RESULTS / "metrics" / "gate3_precip_dm.csv", index=False)
    plot_mae(t)
    pd.set_option("display.width", 200)
    s = t[(t.h.isin([1, 4, 8, 12])) & (t.model == PRECIP)]
    cols = ["mae", "mae_ratio_vs_B", "mae_ratio_vs_BONI", "mae_ratio_vs_naive", "bias"]
    print(s.set_index(["backtransform", "eval_set", "h"])[cols].round(3).to_string())
    print(dm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
