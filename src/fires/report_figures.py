# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Figures and tables of the final report, all text in Spanish, one consistent style.

Figures are made for half-page width (6.5 in wide, 9 pt text, 220 dpi). Nothing is re-estimated
for the metrics: MAE, RMSE and bias are read from ``results/metrics`` and the forecasts from
``results/forecasts``. Only the simulated series (fixed seed, as in ``final_models``), the
residual diagnostics and the coefficient table refit the full-sample model.

Usage:
    uv run python -m fires.report_figures            # figures + tables
    uv run python -m fires.report_figures --only tables
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf

from fires import compare_oni as co
from fires import compare_precip as cp
from fires import diagnostics, eda, spectral
from fires import final_models as fm
from fires.backtest import RESULTS, SAMPLE_END, load_series
from fires.metrics import EVAL_SETS
from fires.models import ONI_LAG_WEEKS, one_step_residuals
from fires.plots import BLUE, GRID, INK, INK_2, MISSING, ORANGE
from fires.weekly import PROCESSED

FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
DPI = 220
WIDTH = 6.5  # inches; the figures are shown at about half a page

PRECIP = cp.PRECIP
MODELS = {  # order of the legend and of the tables
    co.NAIVE: "Naive estacional",
    co.B: "B",
    co.BONI: "B+ONI",
    PRECIP: "B+ONI+precipitación",
    fm.ETS: "ETS-STL",
    fm.LAGREG: "Regresión sobre rezagos",
}
COLORS = {
    co.NAIVE: "#8a8985",
    co.B: ORANGE,
    co.BONI: "#1a9e6a",
    PRECIP: BLUE,
    fm.ETS: "#7a4fb5",
    fm.LAGREG: "#b8312f",
}
EVAL_LABEL = {"all": "Todos los datos", "excl_2024": "Sin 2024"}

STYLE = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "savefig.dpi": DPI,
    "figure.dpi": 100,
}


def _style():
    return plt.rc_context(STYLE)


def _miles(ax: plt.Axes) -> None:
    """Counts axis in thousands; the label must say so."""
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}".replace(",", "."))


def _coma(ax: plt.Axes) -> None:
    """Decimal comma on the y axis."""
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---- figures ------------------------------------------------------------------------------


def fig_weekly_series(w: pd.DataFrame) -> None:
    """Figure 1: hotspots per week with sensor outages shaded, and ONI below."""
    with _style():
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.3})
        for week in w.index[w["hotspots"].isna()]:
            ax.axvspan(week, week + pd.Timedelta(days=7), color=MISSING, lw=0)
        ax.plot(w.index, w["hotspots"], color=BLUE, lw=1.1)
        ax.set_title("Focos de calor semanales en Bolivia (VIIRS S-NPP, 2012–2025)")
        ax.set_ylabel("focos por semana (miles)")
        _miles(ax)
        ax.annotate("sombreado: semanas sin dato\npor interrupciones del sensor",
                    xy=(0.01, 0.97), xycoords="axes fraction", va="top", fontsize=8, color=INK_2)
        ax2.axhline(0, color=INK_2, lw=0.8)
        for level in (-0.5, 0.5):
            ax2.axhline(level, color=GRID, lw=0.8, ls="--")
        ax2.plot(w.index, w["oni"], color=ORANGE, lw=1.1)
        ax2.set_title("Índice Oceánico de El Niño (ONI)", fontsize=9)
        ax2.set_ylabel("anomalía (°C)")
        ax2.annotate("El Niño > 0,5 · La Niña < −0,5", xy=(0.37, 0.97), xycoords="axes fraction",
                     va="top", fontsize=8, color=INK_2)
        ax2.set_xlabel("semana")
        _save(fig, "weekly_series")


def fig_acf_pacf(x: pd.Series) -> None:
    """Figure 2: ACF and PACF of y (identification sample), 95 % bands, seasonal lags marked."""
    with _style():
        a, p = eda.acf_pacf(x)
        band = 1.96 / np.sqrt(len(x))
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.4), sharex=True,
                                 gridspec_kw={"hspace": 0.18})
        for ax, vals, name in ((axes[0], a, "ACF"), (axes[1], p, "PACF")):
            ax.vlines(range(len(vals)), 0, vals, lw=1.0, color=BLUE)
            ax.plot(range(len(vals)), vals, "o", ms=2, color=BLUE)
            ax.axhline(0, color=INK, lw=0.6)
            ax.axhspan(-band, band, alpha=0.18, color=BLUE, lw=0)
            for k in (52, 104, 156):
                ax.axvline(k, color=ORANGE, ls=":", lw=0.9)
            ax.set_ylabel(name)
            _coma(ax)
        axes[0].set_title(f"ACF y PACF de y = log(1 + focos), 2012–2020 (n = {len(x)})")
        axes[0].plot([], [], color=ORANGE, ls=":", label="rezagos 52, 104 y 156")
        axes[0].fill_between([], [], color=BLUE, alpha=0.18, label="banda del 95 %")
        axes[0].legend(loc="upper right", ncols=2)
        axes[1].set_xlabel("rezago (semanas)")
        _save(fig, "acf_pacf_y")


def fig_spectrum(y: pd.Series) -> None:
    """Figure 4: periodogram and Welch spectrum, log-log, annual and ENSO bands marked."""
    with _style():
        raw, smooth = spectral.periodogram(y), spectral.welch_psd(y)
        fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
        ax.loglog(1 / raw.index, raw.values, color="#a7a6a0", lw=0.7, label="periodograma")
        ax.loglog(1 / smooth.index, smooth.values, color=BLUE, lw=1.6,
                  label=f"Welch (Hann, {spectral.NPERSEG} semanas por segmento, 50 % de solape)")
        ax.axvspan(*spectral.ENSO_BAND, color=ORANGE, alpha=0.15, lw=0,
                   label="banda ENSO (2–7 años)")
        for weeks, ls in ((52, "--"), (26, ":")):
            ax.axvline(weeks, color="#b8312f", ls=ls, lw=1, label=f"{weeks} semanas")
        ticks = [2, 4, 8, 13, 26, 52, 104, 208, 364, 728]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        ax.minorticks_off()
        ax.set_ylim(bottom=1e-3)
        ax.set_xlabel("periodo (semanas, escala logarítmica)")
        ax.set_ylabel("densidad de potencia")
        ax.set_title("Espectro de y = log(1 + focos), 2012–2025")
        ax.legend(loc="upper left", fontsize=7)
        _save(fig, "spectral_periodogram")


def fig_simulation(y: pd.Series, paths: pd.DataFrame, label: str, color: str, name: str) -> None:
    """Figures 5-8 (sim_*): original series against simulated paths, log and count scales."""
    n = paths.shape[1]
    with _style():
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.8), sharex=True,
                                 gridspec_kw={"hspace": 0.25})
        scales = ((np.asarray, "log(1 + focos)"), (np.expm1, "focos por semana (miles)"))
        for ax, (transform, ylabel) in zip(axes, scales, strict=True):
            for i in paths.columns:
                ax.plot(paths.index, transform(paths[i]), color=color, lw=0.6, alpha=0.55,
                        label=f"{n} trayectorias simuladas" if i == paths.columns[0] else None)
            ax.plot(y.index, transform(y), color=INK, lw=0.9, label="serie original")
            ax.set_ylabel(ylabel)
        _miles(axes[1])
        # integrated models drift far above anything observed and would flatten the original
        cap = 2 * np.expm1(y).max()
        above = float((np.expm1(paths) > cap).to_numpy().sum() / paths.notna().to_numpy().sum())
        axes[1].set_ylim(0, cap)
        axes[1].annotate(
            f"eje recortado a 2 veces el máximo observado;\n"
            f"{above:.1%} de los puntos simulados quedan por encima".replace(".", ",").replace("%", " %"),
            xy=(0.01, 0.97), xycoords="axes fraction", va="top", fontsize=7.5, color=INK_2)
        axes[0].legend(loc="lower right", ncols=2)
        axes[0].set_title(f"Serie original y simulada: {label}")
        axes[1].set_xlabel("semana")
        _save(fig, name)


def mae_table() -> pd.DataFrame:
    """Long table eval_set, h, model, mae, rmse, bias, n for the six models of the report.

    The five-model comparison is read from ``models_comparison.csv`` and the precipitation
    model from its own metrics file (same backtest, median forecast).
    """
    t = pd.read_csv(RESULTS / "metrics" / "models_comparison.csv")
    p = pd.read_csv(RESULTS / "metrics" / f"{PRECIP}.csv")
    t = pd.concat([t, p], ignore_index=True)
    t = t[t["model"].isin(MODELS)]
    base = t.loc[t["model"] == co.NAIVE, ["eval_set", "h", "mae"]].rename(
        columns={"mae": "mae_naive"})
    t = t.drop(columns="mae_ratio_vs_naive", errors="ignore").merge(base, on=["eval_set", "h"])
    t["mae_ratio_vs_naive"] = t["mae"] / t["mae_naive"]
    t["model"] = pd.Categorical(t["model"], list(MODELS), ordered=True)
    return t.drop(columns="mae_naive").sort_values(["eval_set", "model", "h"]).reset_index(
        drop=True)


def fig_mae_by_horizon(table: pd.DataFrame) -> None:
    """Figure 9 of the plan (models_mae_by_horizon): MAE by horizon, six models, two sets."""
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.5), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
        for ax, es in zip(axes, EVAL_SETS, strict=True):
            for m, label in MODELS.items():
                d = table[(table["eval_set"] == es) & (table["model"] == m)]
                ax.plot(d["h"], d["mae"], ":" if m == co.NAIVE else "-", marker="o", ms=3,
                        lw=1.2, color=COLORS[m], label=label)
            ax.set_title(EVAL_LABEL[es], loc="left")
            ax.set_xlabel("horizonte h (semanas)")
            ax.set_xticks(range(1, 13))
            _miles(ax)
        axes[0].set_ylabel("MAE (miles de focos por semana)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.17),
                   fontsize=7.5)
        _save(fig, "models_mae_by_horizon")


def fig_residuals(e: pd.Series) -> None:
    """Figure 10: residual diagnostics of B+ONI (full sample)."""
    with _style():
        z = (e - e.mean()) / e.std()
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.0), gridspec_kw={"hspace": 0.5,
                                                                           "wspace": 0.3})
        ax = axes[0, 0]
        ax.plot(z.index, z.values, lw=0.6, color=BLUE)
        for level in (-2, 0, 2):
            ax.axhline(level, color=INK, lw=0.5, ls="-" if level == 0 else "--")
        ax.set_title("Residuos estandarizados")
        ax.set_xlabel("semana")
        ax.set_ylabel("desvíos estándar")
        ax.tick_params(axis="x", labelrotation=30)
        for ax, x, title in ((axes[0, 1], e, "ACF de los residuos"),
                             (axes[1, 0], e**2, "ACF de los residuos al cuadrado")):
            plot_acf(x, lags=104, zero=False, auto_ylims=True, ax=ax, title=title,
                     color=BLUE, markersize=3, vlines_kwargs={"colors": BLUE, "linewidth": 0.9})
            ax.set_xlabel("rezago (semanas)")
            ax.set_ylabel("autocorrelación")
            _coma(ax)
        qqplot(z, line="45", ax=axes[1, 1], markersize=2,
               markerfacecolor=BLUE, markeredgecolor=BLUE)
        axes[1, 1].set_title("Gráfico Q-Q normal")
        axes[1, 1].set_xlabel("cuantiles teóricos")
        axes[1, 1].set_ylabel("cuantiles de la muestra")
        fig.suptitle("Residuos de B+ONI (muestra completa, 2012–2025)", fontsize=10, y=0.97)
        _save(fig, "gate3_residual_diagnostics")


def fig_forecasts_vs_observed(horizons=(1, 4), models=(co.NAIVE, co.BONI, fm.LAGREG)) -> None:
    """New figure: observed series against the h = 1 and h = 4 forecasts (median) of the best
    models. Each target week appears once per horizon (origins every 4 weeks, so the h = 1
    forecasts cover one week in four and the h = 4 ones another)."""
    fcs = {m: pd.read_parquet(RESULTS / "forecasts" / f"{m}.parquet") for m in models}
    with _style():
        fig, axes = plt.subplots(len(horizons), 1, figsize=(WIDTH, 2.7 * len(horizons)),
                                 sharex=True, gridspec_kw={"hspace": 0.2})
        for ax, h in zip(np.atleast_1d(axes), horizons, strict=True):
            obs = fcs[models[0]].drop_duplicates("target_week").set_index("target_week")["y_true"]
            full = load_series()["y"]
            ax.plot(full.loc[obs.index.min():].index, np.expm1(full.loc[obs.index.min():]),
                    color=INK, lw=1.0, label="observado")
            for m in models:
                d = fcs[m][fcs[m]["h"] == h].sort_values("target_week")
                ax.plot(d["target_week"], d["y_pred"], marker="o", ms=2.5, lw=0.9,
                        ls=":" if m == co.NAIVE else "-", color=COLORS[m], label=MODELS[m])
            ax.set_title(f"Pronóstico a h = {h} {'semana' if h == 1 else 'semanas'}", loc="left")
            ax.set_ylabel("focos por semana (miles)")
            _miles(ax)
        np.atleast_1d(axes)[0].legend(loc="upper left", ncols=2, fontsize=7.5)
        np.atleast_1d(axes)[-1].set_xlabel("semana objetivo")
        _save(fig, "pronosticos_vs_observados")


# ---- tables -------------------------------------------------------------------------------

PARAM_LABEL = {
    "sin_1": "Armónico 1, seno", "cos_1": "Armónico 1, coseno",
    "sin_2": "Armónico 2, seno", "cos_2": "Armónico 2, coseno",
    "oni_lag": f"ONI (rezago de {ONI_LAG_WEEKS} semanas)",
    "ma.L1": "MA(1), $\\theta_1$", "ma.L2": "MA(2), $\\theta_2$",
    "sigma2": "Varianza del error, $\\sigma^2$",
}


def _es(x: float, decimals: int) -> str:
    """Spanish number format: decimal comma, point as thousands separator."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "\0").replace(".", ",").replace("\0", ".").replace("-", "$-$")


def coefficient_table() -> pd.DataFrame:
    """Coefficients of B+ONI fitted on the full sample (2012-2025), Spanish headers."""
    res = diagnostics.fit_model("B+ONI", SAMPLE_END)
    ci = res.conf_int()
    t = pd.DataFrame({
        "parametro": res.params.index,
        "descripcion": [PARAM_LABEL[p].replace("$\\theta_", "theta").replace("$\\sigma^2$", "sigma2")
                        .replace("$", "") for p in res.params.index],
        "estimacion": res.params.to_numpy(),
        "error_estandar": res.bse.to_numpy(),
        "z": res.tvalues.to_numpy(),
        "valor_p": res.pvalues.to_numpy(),
        "ic95_inferior": ci[0].to_numpy(),
        "ic95_superior": ci[1].to_numpy(),
    })
    t.attrs["nobs"] = int(res.nobs)
    return t


def coefficient_latex(t: pd.DataFrame) -> str:
    rows = []
    for p, r in zip(t["parametro"], t.itertuples(), strict=True):
        pv = "< 0,001" if r.valor_p < 0.001 else _es(r.valor_p, 3)
        rows.append(f"{PARAM_LABEL[p]} & {_es(r.estimacion, 3)} & {_es(r.error_estandar, 3)} & "
                    f"{_es(r.z, 2)} & {pv} \\\\")
    return "\n".join([
        "% Generado por fires.report_figures; no editar a mano.",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Parámetro & Estimación & Error estándar & $z$ & Valor $p$ \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        ""])


def error_table(table: pd.DataFrame) -> pd.DataFrame:
    """RMSE and bias per model and horizon (focos por semana), Spanish headers."""
    t = table.assign(modelo=table["model"].map(MODELS).astype(str),
                     conjunto=table["eval_set"].map(EVAL_LABEL))
    t = t.rename(columns={"h": "horizonte", "rmse": "rmse", "bias": "sesgo"})
    return t[["conjunto", "modelo", "horizonte", "rmse", "sesgo", "mae", "n"]].reset_index(
        drop=True)


def error_latex(t: pd.DataFrame, horizons=(1, 4, 8, 12)) -> str:
    """Models as rows; per evaluation set, RMSE and bias at some horizons and the 1-12 mean."""
    cols = [*(f"$h={h}$" for h in horizons), "Media 1--12"]
    head = " & ".join(["Modelo", "Métrica", *cols]) + " \\\\"
    out = ["% Generado por fires.report_figures; no editar a mano. Focos por semana.",
           "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule", head]
    for label in EVAL_LABEL.values():
        out += ["\\midrule", f"\\multicolumn{{{len(cols) + 2}}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\"]
        for name in MODELS.values():
            d = t[(t["conjunto"] == label) & (t["modelo"] == name)].set_index("horizonte")
            for col, metric in (("rmse", "RMSE"), ("sesgo", "Sesgo")):
                vals = [_es(d.loc[h, col], 0) for h in horizons] + [_es(d[col].mean(), 0)]
                out.append(" & ".join([name if col == "rmse" else "", metric, *vals]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def write_tables(table: pd.DataFrame) -> list:
    TABLES.mkdir(parents=True, exist_ok=True)
    coef = coefficient_table()
    err = error_table(table)
    files = {
        "coeficientes_bONI.csv": coef.to_csv(index=False),
        "coeficientes_bONI.tex": coefficient_latex(coef),
        "rmse_sesgo_por_horizonte.csv": err.to_csv(index=False),
        "rmse_sesgo_por_horizonte.tex": error_latex(err),
    }
    for name, text in files.items():
        (TABLES / name).write_text(text, encoding="utf-8")
    return [TABLES / n for n in files]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["figures", "tables"])
    only = ap.parse_args(argv).only
    table = mae_table()
    if only != "figures":
        for f in write_tables(table):
            print("saved", f)
    if only == "tables":
        return
    w = pd.read_parquet(PROCESSED)
    fig_weekly_series(w)
    fig_acf_pacf(eda.identification_samples()[0]["ident"])
    fig_spectrum(spectral.series())
    df = load_series()
    for m, paths in fm.simulate_all(df["y"], w["oni"]).items():
        fig_simulation(df["y"], paths, MODELS.get(m, m), COLORS[m], f"sim_{m}")
    fig_mae_by_horizon(table)
    fig_residuals(one_step_residuals(diagnostics.fit_model("B+ONI", SAMPLE_END)))
    fig_forecasts_vs_observed()
    print("figures in", FIGURES)


if __name__ == "__main__":
    main()
