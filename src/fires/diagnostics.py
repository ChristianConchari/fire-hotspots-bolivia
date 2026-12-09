# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Residual diagnostics of B and B+ONI: Ljung-Box (residuals and squares) and Engle's ARCH LM.

Residuals are the one-step in-sample ones of ``models.one_step_residuals`` (burn-in and
missing weeks dropped, so the tests treat the observed weeks as consecutive). Ljung-Box on raw
residuals discounts the 2 MA coefficients; on squared residuals it discounts nothing.

Usage:
    uv run python -m fires.diagnostics   # gate3_residual_diagnostics.csv + figure
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from fires.backtest import RESULTS, SAMPLE_END, load_series
from fires.eda import IDENT_END
from fires.models import ONI_LAG_WEEKS, fit_sarimax, lagged_oni_exog, one_step_residuals
from fires.oni_select import ORDER, TREND, K
from fires.weekly import PROCESSED

LB_LAGS = (12, 26, 52, 104)
ARCH_LAGS = (4, 12, 26, 52)
MA_PARAMS = ORDER[0] + ORDER[2]
SAMPLES = {"ident": IDENT_END, "full": SAMPLE_END}
ALPHA = 0.05


def residual_tests(e: pd.Series, model_df: int = MA_PARAMS) -> pd.DataFrame:
    """Rows test, series, lag, stat, pvalue, model_df, reject_5pct for residuals ``e``."""
    rows = []
    for name, x, df in (("resid", e, model_df), ("resid_sq", e**2, 0)):
        lb = acorr_ljungbox(x, lags=list(LB_LAGS), model_df=df)
        for lag, r in lb.iterrows():
            rows.append({"test": "ljung_box", "series": name, "lag": lag, "stat": r["lb_stat"],
                         "pvalue": r["lb_pvalue"], "model_df": df})
    for lag in ARCH_LAGS:
        stat, p, *_ = het_arch(e, nlags=lag, result_object=False)
        rows.append({"test": "arch_lm", "series": "resid", "lag": lag, "stat": stat,
                     "pvalue": p, "model_df": 0})
    out = pd.DataFrame(rows)
    out["reject_5pct"] = out["pvalue"] < ALPHA
    return out


def fit_model(model: str, end: pd.Timestamp):
    """B or B+ONI fitted on the sample up to ``end``."""
    y = load_series()["y"].loc[:end]
    extra = None
    if model == "B+ONI":
        oni = pd.read_parquet(PROCESSED)["oni"]
        extra = lagged_oni_exog(oni, y.index, ONI_LAG_WEEKS).to_frame()
    return fit_sarimax(y, K, ORDER, TREND, extra_exog=extra)


def run() -> tuple[pd.DataFrame, dict[tuple[str, str], pd.Series]]:
    """Test table for both models on both samples, and their residuals."""
    tables, resids = [], {}
    for model in ("B", "B+ONI"):
        for sample, end in SAMPLES.items():
            res = fit_model(model, end)
            e = one_step_residuals(res)
            resids[model, sample] = e
            t = residual_tests(e)
            t.insert(0, "sample", sample)
            t.insert(0, "model", model)
            tables.append(t.assign(n=len(e), first_week=e.index[0], last_week=e.index[-1],
                                   converged=bool(res.mle_retvals.get("converged", False))))
    return pd.concat(tables, ignore_index=True), resids


def plot_diagnostics(e: pd.Series, title: str, path=None):
    """Standardized residuals, ACF of residuals and of their squares, normal Q-Q plot."""
    path = path or RESULTS / "figures" / "gate3_residual_diagnostics.png"
    z = (e - e.mean()) / e.std()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(z.index, z.values, lw=0.7)
    for level in (-2, 0, 2):
        ax.axhline(level, color="k", lw=0.5, ls="-" if level == 0 else "--")
    ax.set_title("residuos estandarizados")
    plot_acf(e, lags=104, zero=False, auto_ylims=True, ax=axes[0, 1], title="ACF de residuos")
    plot_acf(e**2, lags=104, zero=False, auto_ylims=True, ax=axes[1, 0],
             title="ACF de residuos al cuadrado")
    qqplot(z, line="45", ax=axes[1, 1])
    axes[1, 1].set_title("Q-Q normal (residuos estandarizados)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def main() -> None:
    table, resids = run()
    table.to_csv(RESULTS / "metrics" / "gate3_residual_diagnostics.csv", index=False)
    plot_diagnostics(resids["B+ONI", "full"], "B+ONI (lag 34), muestra completa 2012-2025")
    print(table[["model", "sample", "test", "series", "lag", "stat", "pvalue", "n", "converged"]]
          .to_string(index=False, float_format="%.4g"))


if __name__ == "__main__":
    main()
