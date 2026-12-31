# Forecasting weekly US retail gasoline prices using asymmetric transfer function and machine learning hybrids: Does the crude oil information set matter?

- Raden Ajeng Aninditha Tazkia Ariniputri
- Dewa Putu Wisnu S. A.
- Mohammad Imam Mahmudin
- Kartika Melati Putri Wahyu
- Ganindra Muhammad I. B.
- Aditya Rasyiid Ariant

Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya

## Data

| File in `data/raw/` | Series | Content | Use |
|---|---|---|---|
| `GASREGW_2026-12-20.csv` | GASREGW | US regular all-formulations retail gasoline price, weekly (Monday), US$/gal | Target |
| `WCOILWTICO_2026-12-20.csv` | WCOILWTICO | WTI spot price, Cushing, weekly average (week ending Friday), US$/bbl | Input up to its last value, 4 Sep 2026 |
| `DCOILWTICO_2026-12-20.csv` | DCOILWTICO | WTI spot price, daily, US$/bbl | Friday close and Monday to Thursday average |
| `RWTC_weekly_2026-12-23.csv` | RWTC (EIA) | WTI spot price, Cushing, weekly average (week ending Friday), US$/bbl | Input for the last 14 weeks, 11 Sep to 11 Dec 2026 |

The GASREGW, WCOILWTICO and DCOILWTICO files were downloaded from FRED (Federal Reserve Bank of St. Louis) on 20 December 2026, and the RWTC file from the U.S. Energy Information Administration (EIA) on 25 December 2026. The EIA is the source of all four series. WCOILWTICO and RWTC have the same value in all 2,102 weeks that they share. WTI is divided by 42 to give US$ per gallon.

Sample split (targets):

| Period | Dates | Weeks |
|---|---|---|
| Training | 21 Jan 1991 to 5 Sep 2022 | 1,651 |
| Validation | 12 Sep 2022 to 2 Sep 2024 | 104 |
| Test | 9 Sep 2024 to 14 Dec 2026 | 119 |

## Running

The whole analysis is in one notebook, and its sections must run in order.

1. Clone the repository and open its root folder: `git clone https://github.com/anindtz/asymmetric-tf-gasoline.git`
2. Open `main.ipynb` with a Python 3.13 kernel, with the repository root as the working directory.
3. Run all cells from top to bottom. The first code cell installs the packages pinned in `requirements.txt`. The notebook reads `data/raw/`, builds `data/weekly.csv` and writes every result file to `results/`.

An internet connection is needed to install the packages and to download the Chronos-2 weights. A GPU is optional: NBEATSx and Chronos-2 also run on a CPU, more slowly.

The stored outputs of Sections 1 to 14 come from a run on one NVIDIA Tesla T4 GPU (Python 3.13.16, PyTorch 2.11.0), which took about 44 minutes. The stored outputs of Section 15 were computed afterwards from the result files of that run, with the same Python and package versions.

## Notebook sections

| Section | Content | Output |
|---|---|---|
| 1 | Libraries | |
| 2 | Raw FRED and EIA files | |
| 3 | Preprocessing: weekly WTI (FRED, extended with EIA), data checks, weekly data, sample split | `data/weekly.csv`, `results/data_checks.json` |
| 4 | Preliminary analysis: plots, unit roots, cointegration, Granger causality, prewhitened CCF, PACF | `results/unitroot.json` |
| 5 | Transfer-function model: order identification, estimation and residual tests | `results/identification.json`, `results/tf_train_bds.json` |
| 6 | Forecasting setup: horizons, recalibration, information sets | |
| 7 | NBEATSx (validation grid and test runs) and Chronos-2 | `results/nbx_tuning*.{csv,json}`, `results/nbeatsx_test.csv`, `results/chronos2_test.csv`, `results/neural_info.json` |
| 8 | Statistical and machine-learning models | `results/fc_core.parquet`, `results/tuning.csv`, `results/learner_choice.json` |
| 9 | Long pseudo-out-of-sample run and moving windows | `results/fc_long.parquet`, `results/stability.csv`, `results/link*` |
| 10 | Crisis episodes | `results/crisis_accuracy.csv`, `results/fc_crisis.parquet` |
| 11 | Error-correction versions of TF and ATF | `results/ec_check.json`, `results/fc_ec.parquet` |
| 12 | Evaluation: accuracy, primary hypotheses, CW, DM-HLN, MCS, rise and fall phases, Thursday set, long-run subperiods | `results/fc_all.parquet`, `results/accuracy.csv`, `results/primary.json` and the test files |
| 13 | Diagnostics: fitted ATF, CCFs, bootstrap gains, Friday against Monday, naive baselines | `results/diagnostics.json`, `results/gain_boot.csv` |
| 14 | Pulse dummies and shuffled-input placebo | `results/robustness.json` |
| 15 | Additional results reported in the paper: test RMSE, moving-window summary, realised price direction, targets after the Chronos-2 release | `results/window_summary.csv`, `results/direction.csv`, `results/chronos2_post_release.csv` |

## Where to find the results in the paper

| Paper | Notebook section | Result file |
|---|---|---|
| Table 2 (selected settings) | 5, 7, 8 | `results/identification.json`, `results/nbx_tuning.json`, `results/tuning.csv`, `results/learner_choice.json` |
| Table 4 (transfer functions) | 5, 13 | `results/tf_train_bds.json`, `results/diagnostics.json` |
| Table 5 (accuracy) | 12, 15 | `results/accuracy.csv`, `results/mcs.csv` |
| Table 6 (key tests) | 12 | `results/primary.json`, `results/cw.csv`, `results/dm.csv` |
| Table 7 (ablations) | 12 | `results/accuracy.csv`, `results/dm.csv` |
| Table 8 (crisis episodes) | 10 | `results/crisis_accuracy.csv` |
| Table 9 (after the Chronos-2 release) | 15 | `results/chronos2_post_release.csv` |
| Fig. 2 | 4 | |
| Fig. 3 | 13 | `results/diagnostics.json` |
| Fig. 4 | 12 | `results/fc_all.parquet` |
| Figs. 5 and 6 | 9, 15 | `results/stability.csv`, `results/link*`, `results/window_summary.csv` |

Tables 1 and 3 and Fig. 1 describe the literature and the design and are not computed.

The notebook and the result files use these model names:

| Paper | Notebook |
|---|---|
| Proposed hybrid (C2) | `C2-ATF` |
| LightGBM alone | `ML-alone nonlinear` |
| C3 (equal weights) | `C3 (w=0.5)`. `C3` has weights selected on validation |
| A1, A2, A3 | `C2-ATF linear`, `C2-TF`, `Chronos-2-univariate` |

## Models

- Benchmarks: no-change forecast, ARIMA(3,1,0) with drift.
- Transfer functions estimated by conditional least squares with AR(3) noise: TF with (r, s) = (1, 0), and ATF with (1, 0) for WTI rises and (1, 1) for falls. Future WTI changes are set to zero.
- ML alone: LightGBM (selected on validation over a random forest) and the elastic net (selected over ridge), direct strategy with 12 lags.
- Proposed hybrid (C2): the ATF forecast plus LightGBM fitted to the ATF's in-sample errors.
- Other hybrids: C1 (LightGBM with ATF-selected inputs), C3 (equal-weight average of the ATF and LightGBM) and C4 (stacking). Ablations: A1 (elastic net instead of LightGBM), A2 (symmetric TF) and A3 (Chronos-2 without WTI).
- NBEATSx (neuralforecast) and Chronos-2 (zero-shot).

Both information sets have the same target, the Monday gasoline price at week t + h. In the **Monday** set, the forecast is made on Monday t and WTI is known up to the week that ended on the previous Friday. In the **Friday** set, the forecast is made on the Friday after Monday t, when the WTI average of that week is also known.

## Seeds

- LightGBM: `random_state=0`, deterministic on one thread.
- Random forest: 5 seeds (0 to 4), forecasts averaged.
- NBEATSx: seeds 1 and 2 for tuning, seeds 1 to 5 for the test forecasts, averaged.
- Model confidence set: seed 7. Moving-block bootstraps: seed 11 for the phase intervals (Section 12) and seed 21 for the gain intervals (Section 13).
- Parametric bands of the cumulative response: seed 3. Shuffled-input placebo: seed 5.

## Folder layout

```
main.ipynb       the whole analysis
data/raw/        FRED and EIA downloads
data/            weekly data built by the notebook
results/         result files and forecasts
```
