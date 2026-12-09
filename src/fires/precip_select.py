# Author: Christian Ricardo Conchari Cabrera (a1504)
"""Choose the precipitation feature and lag using only the identification sample (2012-2020).

B, B+ONI (lag fixed by ``oni_select``) and every B+ONI+precip candidate are fitted on the SAME
rows: weeks up to 2020-12-28, dropping for every model the first weeks where the longest
candidate lag has no data, so AIC/BIC and the likelihood ratios are comparable. Rule fixed
before looking at results: lowest AIC among the B+ONI+precip candidates wins (ties -> BIC);
the LR test and the z-value of the precipitation coefficient are reported, not used to select.
``beta_precip`` is per 100 mm.

Usage:
    uv run python -m fires.precip_select
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from fires.backtest import RESULTS, load_series
from fires.models import (
    ONI_LAG_WEEKS,
    PRECIP_FEATURES,
    PRECIP_LAG_CANDIDATES,
    fit_sarimax,
    lagged_oni_exog,
    lagged_precip_exog,
)
from fires.oni_select import IDENT_END, ORDER, TREND, K
from fires.weekly import PROCESSED

FULL = "B+ONI+precip"


def run() -> pd.DataFrame:
    df = load_series()
    y = df["y"].loc[:IDENT_END]
    weekly = pd.read_parquet(PROCESSED)  # same exogenous history as the backtest factory
    oni = lagged_oni_exog(weekly["oni"], y.index, ONI_LAG_WEEKS)
    rain = {(f, lag): lagged_precip_exog(weekly[f], y.index, lag)
            for f in PRECIP_FEATURES for lag in PRECIP_LAG_CANDIDATES}
    valid = pd.concat([oni, *rain.values()], axis=1).notna().all(axis=1)
    y = y.where(valid)  # identical rows for every model
    shared = {"n_rows": int(y.notna().sum()), "first_week": y.index[valid.to_numpy()][0]}

    specs = [("B", "", np.nan, None), ("B+ONI", "", np.nan, oni.to_frame())]
    specs += [(FULL, f, lag, pd.concat([oni, x], axis=1)) for (f, lag), x in rain.items()]
    rows, fits = [], {}
    for model, feature, lag, exog in specs:
        r = fit_sarimax(y, K, ORDER, TREND, extra_exog=exog)
        fits[model] = r
        row = {"model": model, "feature": feature, "lag_weeks": lag, **shared,
               "llf": r.llf, "aic": r.aic, "bic": r.bic,
               "beta_oni": float(r.params.get("oni_lag", np.nan)),
               "beta_precip": float(r.params.get("precip_lag", np.nan)),
               "z_precip": np.nan, "lr_stat_vs_BONI": np.nan, "lr_pvalue_vs_BONI": np.nan,
               "converged": bool(r.mle_retvals.get("converged", False))}
        if model == FULL:
            lr = 2 * (r.llf - fits["B+ONI"].llf)
            row |= {"z_precip": float(r.tvalues["precip_lag"]), "lr_stat_vs_BONI": lr,
                    "lr_pvalue_vs_BONI": float(stats.chi2.sf(lr, 1))}
        rows.append(row)
    out = pd.DataFrame(rows)
    b, boni = out.iloc[0], out.iloc[1]
    out["d_aic_vs_B"] = out["aic"] - b["aic"]
    out["d_aic_vs_BONI"] = out["aic"] - boni["aic"]
    out["d_bic_vs_BONI"] = out["bic"] - boni["bic"]
    return out


def choose(table: pd.DataFrame) -> tuple[str, int]:
    c = table[table["model"] == FULL].sort_values(["aic", "bic"])
    return str(c["feature"].iloc[0]), int(c["lag_weeks"].iloc[0])


def main() -> None:
    t = run()
    t.to_csv(RESULTS / "precip_lag_selection.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False, float_format="%.4f"))
    print("chosen feature and lag (lowest AIC):", choose(t))


if __name__ == "__main__":
    main()
