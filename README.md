# fire-hotspots-bolivia

Autor: Christian Ricardo Conchari Cabrera (a1504)

Weekly forecasting of satellite fire hotspots in Bolivia (**NASA FIRMS, VIIRS S-NPP 375 m**, 2012–2025), testing how much **ENSO (NOAA ONI)** and **precipitation (CHIRPS v2.0)** add to a seasonal model.

Built as the final project for *Time Series Analysis I* (Master of Artificial Intelligence, FIUBA / University of Buenos Aires). Models are dynamic harmonic regressions (Fourier terms + ARIMA errors) on `log1p(weekly hotspots)`, evaluated with a rolling-origin backtest of 63 origins (2021-01-04 → 2025-10-06) at horizons of 1–12 weeks.

**Short answer:** a Fourier-ARIMA model cuts mean MAE roughly in half against a seasonal naive baseline. Adding lagged ONI gives a further ~5 % that is consistent in sign but weakly supported statistically. Adding lagged precipitation on top does not help.

![Observed hotspots 2021–2025 against h=1 and h=4 forecasts](results/figures/gate2_forecasts_h1_h4.png)

*Observed weekly hotspots (black, log axis) against 1-week (top) and 4-week (bottom) forecasts: seasonal naive (grey), `fourier_arma101` (blue) and `fourier_arima012` (orange). Gaps are sensor outages. Plot labels are in Spanish.*

---

## Question & design principles

*How much does adding precipitation and ENSO to a seasonal model improve the weekly forecast of fire-hotspot counts in Bolivia, compared with a seasonal naive baseline?*

1. **Selection on 2012–2020, evaluation on 2021–2025.** Model orders, the ONI lag, and the precipitation feature and lag are chosen on data before the first backtest origin and then frozen. (The choice between the two Fourier-ARIMA baselines is the exception; see [limitations](#limitations--methodological-notes).)
2. **No look-ahead in covariates.** ONI and precipitation are treated as published 9 weeks late; any later value is masked at each origin, which forces lags of at least 21 weeks for a 12-week horizon.
3. **Outages are missing data, not zero fires.** A day with no detection of any kind counts as unobserved. Weeks with up to 2 missing days are rescaled; weeks with more are `NaN` and are excluded from scoring.
4. **Identical targets for every model.** Comparisons use only the (origin, target week, horizon) rows where all compared models have a forecast and the actual is observed.

---

## Data

| Series | Source | Processing | Raw location (git-ignored) |
|---|---|---|---|
| Hotspots | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/), VIIRS S-NPP 375 m yearly country archive for Bolivia, 2012–2025 (standard processing) | Keep `type == 0` (presumed vegetation fire), drop low confidence, sum by ISO week (Monday start) | `data/raw/firms/` |
| ENSO | [NOAA CPC Oceanic Niño Index](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt) (3-month running mean) | Assigned to the centre month; each week takes the month containing its Thursday | `data/raw/oni/` |
| Precipitation | [CHIRPS v2.0](https://data.chc.ucsb.edu/products/CHIRPS/v2.0/) monthly 0.05° rasters (CHC/UCSB), 2011-01 to 2026-01 | Mean over the [geoBoundaries](https://www.geoboundaries.org/) Bolivia ADM0 polygon (simplified, pinned snapshot), cells selected by centre and weighted by cos(latitude); trailing 3- and 6-month totals | `data/raw/chirps/` |

The modelling sample runs from the week of 2012-01-23 to the week of 2025-12-29 (728 weeks, 7 of them missing: 6 interior outage weeks in 2022 and 2024 plus the trailing partial week). The processed table [data/processed/weekly.parquet](data/processed/weekly.parquet) is committed, so models and tests run without downloading anything. [data/manifest.json](data/manifest.json) records the URL, size, SHA-256 and download date of every raw file.

![Weekly hotspots and the Oceanic Niño Index, 2012–2025](results/figures/weekly_series.png)

*Weekly hotspots with outage weeks shaded (top) and ONI (bottom).*

![Seasonal profile by week of year](results/figures/seasonal_profile.png)

*Each year by week of year (log scale), with the 2012–2025 median and the two extreme fire years, 2019 and 2024, highlighted.*

---

## Models

| Label | Name in code | Specification (on `log1p(hotspots)`) |
|---|---|---|
| Seasonal naive | `seasonal_naive` | Value 52 weeks earlier (104 if that week is missing) |
| A | `fourier_arma101` | 2 annual Fourier harmonics + ARMA(1,0,1), constant |
| **B** | `fourier_arima012` | 2 annual Fourier harmonics + ARIMA(0,1,2), no trend |
| **B+ONI** | `fourier_arima012_oni` | B + ONI lagged 34 weeks |
| B+ONI+precip | `fourier_arima012_oni_precip` | B+ONI + 3-month precipitation total (`precip_3m`) lagged 43 weeks |
| B, B+ONI without 2019/2024 | `*_excl_extreme` | Same models, with 2019 and 2024 masked from every training window |
| ETS-STL | `ets_stl` | STL (period 52) removes the seasonality; ETS(A,N,N) on the rest |
| Lag regression | `lag_regression` | Least squares on lags 1–4 and 52 + 2 annual Fourier harmonics, recursive multi-step |

### Identification

- **Stationarity:** on 2012–2020, ADF rejects a unit root and KPSS does not reject stationarity for `y`; OCSB and Canova-Hansen both give no seasonal difference, so the evidence points to d = 0, D = 0 ([results/stationarity.csv](results/stationarity.csv)).
- **Grid search:** Fourier + ARMA (d = 0), Fourier + ARIMA (d = 1) and seasonal ARIMA with s = 52 ([results/sarima_candidates.csv](results/sarima_candidates.csv)). Among converged fits with significant ARMA terms, the lowest BIC wins within each grid (simplest model within 2 BIC points). That yields A (BIC 1035.4) and B (BIC 1023.0); BIC is not comparable across d = 0 and d = 1, so both went to the backtest.
- **ONI lag** (candidates 21, 26, 34, 43): lag 34 has the lowest AIC (ΔAIC −4.2 against B, LR p = 0.013, about 0.05 after Bonferroni over the 4 lags).
- **Precipitation** (`precip_3m` / `precip_6m`, same 4 lags): `precip_3m` at lag 43 has the lowest AIC, but only ΔAIC −0.28 against B+ONI, with ΔBIC +3.9 and LR p = 0.13.

![ACF and PACF of the log series](results/figures/acf_pacf_y.png)

*ACF and PACF of `y = log1p(hotspots)` on the 2012–2020 identification sample; dotted lines mark multiples of 52 weeks.*

---

## Evaluation & key results

Expanding window, refit at every origin, one origin every 4 weeks. The primary forecast is the **median** back-transform `expm1(f)`, matching the primary metric (MAE, in hotspots per week). `all` scores every target; `excl_2024` drops targets in ISO year 2024. Sample sizes at h = 1/4/8/12 are 60–63 targets (`all`) and 49–50 (`excl_2024`).

### All targets (2021–2025)

| Model | MAE h=1 | MAE h=4 | MAE h=8 | MAE h=12 | Mean MAE, h=1–12 | Mean MAE ratio vs naive |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 7,958 | 7,604 | 7,599 | 7,693 | 8,543 | 1.000 |
| A | 3,823 | 3,976 | 4,559 | 4,730 | 4,635 | 0.548 |
| B | 3,758 | 3,935 | 4,456 | 4,710 | 4,404 | 0.521 |
| **B+ONI** | **3,579** | **3,803** | **4,229** | **4,396** | **4,202** | **0.497** |
| B+ONI+precip | 3,638 | 4,029 | 4,340 | 4,498 | 4,285 | 0.507 |
| B without 2019/2024 | 4,201 | 4,544 | 4,765 | 4,931 | 4,640 | 0.548 |
| B+ONI without 2019/2024 | 3,980 | 4,201 | 4,381 | 4,521 | 4,343 | 0.513 |

### Excluding 2024 targets

| Model | MAE h=1 | MAE h=4 | MAE h=8 | MAE h=12 | Mean MAE, h=1–12 | Mean MAE ratio vs naive |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 6,453 | 5,875 | 5,868 | 5,953 | 6,798 | 1.000 |
| A | 3,569 | 2,956 | **2,864** | **2,844** | 2,934 | 0.442 |
| B | 3,495 | 2,997 | 3,237 | 3,381 | 2,862 | 0.433 |
| **B+ONI** | 3,480 | 2,913 | 3,063 | 3,190 | **2,749** | **0.417** |
| B+ONI+precip | 3,570 | 2,995 | 3,093 | 3,216 | 2,787 | 0.423 |
| B without 2019/2024 | 3,469 | 2,968 | 3,242 | 3,412 | 2,842 | 0.430 |
| B+ONI without 2019/2024 | **3,457** | **2,911** | 3,134 | 3,277 | 2,768 | 0.419 |

"Mean MAE ratio" is the average over the 12 horizons of `MAE_model / MAE_naive` (below 1 beats the baseline). Sources: [gate2_comparison.csv](results/metrics/gate2_comparison.csv), [gate3_precip_comparison.csv](results/metrics/gate3_precip_comparison.csv), [gate3_extreme_years_comparison.csv](results/metrics/gate3_extreme_years_comparison.csv).

### Against the seasonal naive baseline

![MAE ratio against seasonal naive by horizon](results/figures/gate2_ratio_by_h.png)

*MAE of A and B relative to seasonal naive, by horizon. On all targets B ranges from 0.43 to 0.61; without 2024, from 0.27 to 0.65.*

B is at least as good as A at all 12 horizons on all targets. Without 2024 the two are close on average, and A is clearly better at h = 8 and h = 12.

### What ONI adds

![MAE by horizon for B and B+ONI](results/figures/gate3_oni_mae_by_horizon.png)

*MAE of seasonal naive, B and B+ONI with the median and Duan back-transforms.*

With the median forecast, B+ONI's MAE relative to B on all targets is 0.95 / 0.97 / 0.95 / 0.93 at h = 1/4/8/12 (excluding 2024: 1.00 / 0.97 / 0.95 / 0.94). Diebold-Mariano tests on absolute error at h = 4 and 12 do **not** reject equal accuracy for the median forecast (p = 0.09–0.36). With the Duan back-transform only h = 4 without 2024 falls below 0.05 (p = 0.038); the other three have p = 0.06–0.21 ([gate3_oni_dm.csv](results/metrics/gate3_oni_dm.csv)). The reasonable reading is a small, consistent improvement that is not firmly demonstrated.

### Median vs bias-corrected back-transform

The median forecast under-predicts: B's mean bias on all targets is −1.1k to −1.7k hotspots/week at h = 1/4/8/12. Duan smearing and the σ²/2 correction bring it close to zero (about −0.1k to +0.6k), but raise MAE (up to 17 % without 2024) and over-correct in the August–October peak (B at h = 4: −1.9k becomes +3.2k, over only 15 weeks). Use the median when the criterion is MAE, and a corrected mean when the expected total matters.

---

## Other model families: ETS-STL and lag regression

- **ETS-STL:** the ETS form was chosen by AIC on 2012–2020 among (A,N,N), (A,A,N) and (A,Ad,N) ([results/ets_selection.csv](results/ets_selection.csv)). STL needs a gap-free series, so missing weeks are linearly interpolated inside each training window.
- **Lag regression:** the number of recent lags (1, 2, 3, 4, 6 or 8) was chosen by BIC on 2012–2020 ([results/lag_order_selection.csv](results/lag_order_selection.csv)). Multi-step forecasts are **recursive**. Training rows with a missing target or lag are dropped; a missing lag at forecast time is replaced by the model's own one-step prediction.

Both were added after the B and B+ONI results were known, and run through the same 63 origins.

| All targets | MAE h=1 | MAE h=4 | MAE h=8 | MAE h=12 | Mean MAE | Mean RMSE | Mean MAE ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 7,958 | 7,604 | 7,599 | 7,693 | 8,543 | 20,659 | 1.000 |
| B | 3,758 | 3,935 | 4,456 | 4,710 | 4,404 | 10,866 | 0.521 |
| **B+ONI** | **3,579** | **3,803** | **4,229** | **4,396** | **4,202** | **10,762** | **0.497** |
| ETS-STL | 5,756 | 5,547 | 6,129 | 5,949 | 6,029 | 15,420 | 0.716 |
| Lag regression | 3,591 | 4,530 | 5,030 | 5,061 | 4,883 | 13,236 | 0.577 |

| Excluding 2024 | MAE h=1 | MAE h=4 | MAE h=8 | MAE h=12 | Mean MAE | Mean RMSE | Mean MAE ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal naive | 6,453 | 5,875 | 5,868 | 5,953 | 6,798 | 17,221 | 1.000 |
| B | 3,495 | 2,997 | 3,237 | 3,381 | 2,862 | 5,586 | 0.433 |
| B+ONI | 3,480 | **2,913** | 3,063 | 3,190 | **2,749** | **5,448** | **0.417** |
| ETS-STL | 4,082 | 3,013 | 3,072 | 3,137 | 3,349 | 6,391 | 0.501 |
| Lag regression | **3,465** | 3,035 | **3,048** | **2,963** | 2,990 | 6,122 | 0.451 |

All five are scored on identical targets. Every model beats seasonal naive on average; B+ONI has the lowest mean error in both sets. Every horizon is in [models_comparison.csv](results/metrics/models_comparison.csv). No Diebold-Mariano tests were run for the two new models.

![MAE by horizon for the five models](results/figures/models_mae_by_horizon.png)

### Simulated series

Each family is fitted on the full 2012–2025 sample and simulated 5 times with Gaussian innovations and seed 2026. The paths are unconditional: they do not see the observed series after their starting point (the first week for B and ETS-STL, week 35 for B+ONI, which needs lagged ONI, and the first 52 weeks for the lag regression).

- The **lag regression** paths stay in the observed range and reproduce the annual cycle.
- **B, B+ONI and ETS-STL** have a unit root (d = 1, or a random-walk level), so the variance of a free-running path grows with time. They keep the seasonal shape but their level wanders far from the data, and the count scale explodes. This is a property of these specifications: they are usable for short-horizon forecasts, not as generators of 14-year histories.

![Original and simulated series, B](results/figures/sim_fourier_arima012.png)

![Original and simulated series, B+ONI](results/figures/sim_fourier_arima012_oni.png)

![Original and simulated series, ETS-STL](results/figures/sim_ets_stl.png)

![Original and simulated series, lag regression](results/figures/sim_lag_regression.png)

---

## Documented negative results

> [!IMPORTANT]
> These did not work, or support less than one might expect. They are reported as results.
>
> 1. **Precipitation does not improve on B+ONI.** With `precip_3m` at lag 43, the median forecast has **higher** out-of-sample MAE than B+ONI at all 12 horizons on all targets (ratio 1.01–1.06) and at 10 of 12 without 2024. Diebold-Mariano against B+ONI gives p = 0.11–0.87. The in-sample gain was already negligible (ΔAIC −0.28, BIC worse, coefficient 0.12 per 100 mm with z = 1.4).
> 2. **No GARCH model is justified here.** On the full sample, Engle's ARCH LM test rejects only at lag 4 (B p = 0.006, B+ONI p = 0.037), not at lags 12, 26 or 52, and at no lag on 2012–2020. This is weak, short-range conditional heteroskedasticity across many uncorrected tests, so GARCH was left out of scope.
> 3. **The ENSO spectral signal is weak.** The 2–7 year band holds about 4.7 % of variance in the periodogram and 1.8 % in the Welch estimate, against 71 % and 50 % in the single annual peak bin. The periodogram's largest in-band peak is at 3.5 years; Welch shows no in-band maximum. Fourteen years cover only 2–7 repetitions of such a cycle, and no red-noise significance test was run.

![MAE by horizon with precipitation](results/figures/gate3_precip_mae_by_horizon.png)

*Median-forecast MAE: B+ONI+precip (blue) against seasonal naive, B and B+ONI.*

![CHIRPS precipitation against weekly hotspots](results/figures/chirps_precip_weekly.png)

*Weekly hotspots, CHIRPS national precipitation (monthly and 3-month total) and the 3-month departure from the usual value for that calendar month.*

![Periodogram and Welch spectrum](results/figures/spectral_periodogram.png)

*Periodogram (grey) and Welch PSD (blue) of `log1p(hotspots)`, 727 weeks; the shaded band is 2–7 years ([results/spectral_peaks.csv](results/spectral_peaks.csv)).*

---

## Robustness

### Extreme fire years (2019 and 2024) in training

![MAE with and without extreme years in training](results/figures/gate3_extreme_years_mae.png)

*Solid: trained on all years. Dashed: 2019 and 2024 masked from training.*

| MAE ratio, masked / all-years (median) | h=1 | h=4 | h=8 | h=12 |
|---|---:|---:|---:|---:|
| B, all targets | 1.12 | 1.16 | 1.07 | 1.05 |
| B+ONI, all targets | 1.11 | 1.11 | 1.04 | 1.03 |
| B, excluding 2024 targets | 0.99 | 0.99 | 1.00 | 1.01 |
| B+ONI, excluding 2024 targets | 0.99 | 1.00 | 1.02 | 1.03 |

**The `all` rows are confounded.** Masking 2024 also removes the recent weeks that forecasts from 2024 origins condition on; for those origins the h = 1 ratio is 1.52 (B) and 1.58 (B+ONI). That is not an effect of training without extreme years. The `excl_2024` rows avoid most of it, and origins from 2021–2023, which differ only through the masked 2019, give ratios of 0.97–1.10 with no consistent sign. There is no basis for dropping extreme years from training.

### Residual diagnostics

![Residual diagnostics of B+ONI](results/figures/gate3_residual_diagnostics.png)

*B+ONI one-step in-sample residuals, 2012–2025: standardized series, ACF, ACF of squares and normal Q-Q plot.*

- Ljung-Box on residuals does not reject at lags 12, 26, 52 or 104 for B or B+ONI on either sample (p ≥ 0.17).
- On squared residuals, B rejects at 5 % at some lags (lag 12 on the full sample; lags 26 and 52 on 2012–2020); B+ONI at none.
- The left tail is heavier than normal, so Gaussian constant-variance intervals are an approximation. The point forecasts reported here do not depend on them.

Full table: [gate3_residual_diagnostics.csv](results/metrics/gate3_residual_diagnostics.csv).

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. All commands run from the repository root.

### 1. Install and test (no downloads needed)

```bash
uv sync
uv run pytest
uv run ruff check
```

### 2. Rebuild the data (optional)

```bash
uv run python -m fires.download      # FIRMS + ONI + boundary + CHIRPS (about 2.9 GB) into data/raw/
uv run python -m fires.weekly        # writes data/processed/weekly.parquet
```

Existing files are skipped; `--only firms|oni|chirps` limits the download and `--force` fetches again. Providers can revise their files, so compare new downloads with the hashes recorded in the committed manifest.

### 3. Reproduce the results

These commands overwrite the files under `results/`.

```bash
# Backtests (63 origins each)
for m in seasonal_naive fourier_arma101 fourier_arima012 fourier_arima012_oni \
         fourier_arima012_oni_precip fourier_arima012_excl_extreme \
         fourier_arima012_oni_excl_extreme; do
  uv run python -m fires.run_baseline "$m"
done

# Lag selection on 2012-2020
uv run python -m fires.oni_select
uv run python -m fires.precip_select

# Comparisons, Diebold-Mariano, robustness, diagnostics and figures
uv run python -m fires.compare
uv run python -m fires.compare_oni
uv run python -m fires.compare_precip
uv run python -m fires.robustness
uv run python -m fires.diagnostics
uv run python -m fires.spectral
uv run python -m fires.plots

# ETS-STL and lag regression: selection, backtests, five-model table and simulated series
# (reads the seasonal_naive, B and B+ONI forecasts produced above or committed)
uv run python -m fires.final_models
```

Stationarity tables, ACF/PACF figures, the model grids and the identification residual plots come from the notebooks (written in Spanish):

```bash
for nb in notebooks/*.ipynb; do
  uv run jupyter nbconvert --to notebook --execute --inplace "$nb"
done
```

| Notebook | Content |
|---|---|
| [01_eda](notebooks/01_eda.ipynb) | Stationarity tests, ACF/PACF, spectral analysis |
| [02_baselines](notebooks/02_baselines.ipynb) | Fourier-ARIMA and SARIMA grids, selection, residual checks |
| [02b_backtest](notebooks/02b_backtest.ipynb) | A and B against seasonal naive |
| [03_exogenous](notebooks/03_exogenous.ipynb) | ONI and precipitation: lag selection, back-transforms, Diebold-Mariano |
| [04_robustness](notebooks/04_robustness.ipynb) | Extreme-year masking and residual diagnostics |

---

## Repository structure

```text
fire-hotspots-bolivia/
├── data/
│   ├── manifest.json        # URL, size, SHA-256 and date of every raw download
│   ├── processed/           # weekly modelling table (committed)
│   └── raw/                 # downloads (git-ignored)
├── notebooks/               # 01_eda, 02_baselines, 02b_backtest, 03_exogenous, 04_robustness
├── results/
│   ├── figures/             # PNG figures
│   ├── forecasts/           # per-model backtest forecasts and fit logs
│   ├── metrics/             # per-model metrics, comparisons, DM tests, diagnostics
│   └── *.csv                # stationarity, grids, lag selection, spectral peaks
├── report/                  # placeholder for report and slides
├── src/fires/               # pipeline, models, backtest and analysis
├── tests/                   # automated tests (pytest)
├── pyproject.toml
└── uv.lock
```

<details>
<summary>Module breakdown (<code>src/fires/</code>)</summary>

| Module | Responsibility |
|---|---|
| `download.py` | FIRMS, ONI, boundary and CHIRPS downloads; manifest; ONI and CHIRPS readers |
| `chirps.py` | cos(latitude)-weighted area mean of CHIRPS rasters over a polygon |
| `weekly.py` | Daily filtering, outage handling, weekly aggregation, ONI and precipitation joins |
| `backtest.py` | Rolling-origin harness and back-transforms |
| `metrics.py` | MAE, RMSE, bias, evaluation sets and common-target comparison |
| `models.py` | Seasonal naive, Fourier terms, SARIMAX factories, lagged covariates with publication-delay masking |
| `extra_models.py` | ETS-STL, lag regression, order selection and path simulation |
| `final_models.py` | Five-model comparison and simulated-series figures |
| `run_baseline.py` | Command-line entry point: runs one model through the backtest |
| `eda.py` | Stationarity tests, seasonal-difference tests, ACF/PACF |
| `grids.py` | Fourier-ARIMA and SARIMA grids, selection rule and residual plots |
| `oni_select.py`, `precip_select.py` | Lag and feature selection on 2012–2020 |
| `compare.py`, `compare_oni.py`, `compare_precip.py` | Model comparisons, Diebold-Mariano tests and figures |
| `robustness.py` | Extreme-year masking and comparison |
| `diagnostics.py` | Ljung-Box and ARCH LM residual tests |
| `spectral.py` | Periodogram and Welch spectrum |
| `plots.py` | Exploratory figures from the weekly table |

</details>

---

## Limitations & methodological notes

- **A short, unusual test period.** The 63 origins span about five years, and forecast errors at long horizons from neighbouring origins overlap. Those years cover only about 2–3 ENSO episodes, so the effective sample is much smaller than the target count and Diebold-Mariano p-values are indicative at best.
- **2024 dominates the error.** It is by far the most extreme year in the series, hence the two evaluation sets. `excl_2024` removes targets only; 2024 stays in the training data of later origins.
- **Not every choice was blind to the test period.** A and B were each selected on 2012–2020, but B was carried forward over A using the backtest. The primary back-transform was fixed as Duan for the ONI analysis and as the median (the MAE-consistent choice) from the precipitation analysis on; both are reported.
- **Orders and lags are frozen.** Parameters are re-estimated at every origin, but orders and lags are not re-selected.
- **Multiple comparisons are not systematically corrected** across lags, horizons, back-transforms and diagnostic tests.
- **Covariates are coarse.** Precipitation is a national monthly average and lags are at least 21 weeks. The negative result says nothing about short-lag or regional rainfall effects.
- **Archive data, not real-time vintages.** Publication delays are simulated by masking, but the values used are those in the downloaded archives, including any later revisions. FIRMS data are the standard-processing archive, not the near-real-time feed.
- **Hotspots are detections, not fires or burned area.** One fire can produce many detections, and the type and confidence filters affect the counts.
- **Point forecasts only.** Prediction intervals were not evaluated in the backtest.

---

## Data attribution

Raw data are not redistributed in this repository, apart from the derived weekly table, and remain subject to their providers' terms: NASA FIRMS (VIIRS S-NPP active fire archive), NOAA Climate Prediction Center (ONI), the Climate Hazards Center, UC Santa Barbara (CHIRPS v2.0) and geoBoundaries (Bolivia ADM0).
