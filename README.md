# Forecasting Customer Water Consumption Using Hybrid ARIMA–TCN

Code and derived results for the article *"Forecasting Customer Water Consumption Using Hybrid ARIMA–TCN"* by Zaydan Arief Athallah, Trimono, and Muhammad Nasrudin (submitted to bit-Tech).

The study evaluates horizon-specific Temporal Convolutional Network (TCN) correction of ARIMA forecasts for daily customer water consumption in Surabaya, Indonesia. Forecasts for 1–7 days ahead are evaluated retrospectively on 2025. The comparison covers ARIMA, a standalone TCN, naïve, seasonal naïve, moving-average, and exponential-smoothing benchmarks, together with Diebold–Mariano tests and block-bootstrap intervals.

## Data availability

The daily consumption data were obtained from PERUMDA Air Minum Surya Sembada Kota Surabaya. The utility restricts data sharing, so **the raw data are not included in this repository**. They are available from the corresponding author on reasonable request, subject to the utility's permission.

To run the code, place the data file `Volume_Pemakaian_Air_Harian_2021-2025.xlsx` in the same folder as the notebooks. The file has two columns: date and daily consumption (m³).

## Repository contents

| Path | Content |
|---|---|
| `notebooks/01_Hybrid_ARIMA_TCN_main_pipeline.ipynb` | Main pipeline: data audit, ADF test, ARIMA selection and diagnostics, standalone TCN, residual TCN configuration search, correction-weight calibration, and 2025 evaluation |
| `notebooks/02_Revision_additional_experiments.ipynb` | Additional experiments for the revision: hybrid with the ARIMA(2,0,0) baseline, five training seeds, exclusion of 2021, standalone TCN with matched inputs, and correction-weight stability |
| `scripts/revisi_pipeline.py` | Parameterised version of the full hybrid pipeline used by notebook 02 |
| `scripts/analysis.py` | Benchmarks (naïve, seasonal naïve, 7-day moving average, SES, ETS(A,N,A)), MAE/RMSE/ME/MAPE/MASE, Diebold–Mariano tests, moving-block bootstrap, peak-demand errors, prediction-interval coverage, and shrinkage sensitivity |
| `scripts/dm_all.py` | Diebold–Mariano tests of every model against the hybrid |
| `scripts/boundary.py` | Error decomposition for forecasts that cross month boundaries |
| `scripts/sens2022.py` | ARIMA re-estimated without the 2021 observations |
| `scripts/css.py`, `scripts/common.py` | Helper functions (ARMA estimation, data loading, metrics) |
| `scripts/fig6.py` | Generates Figure 6 |
| `results/` | Aggregate results behind the tables and figures (no raw data) |
| `figures/Fig6_horizon_MAPE.png` | Figure 6 of the article |

## How to reproduce

Requirements: Python 3.10+, numpy, pandas, scipy, statsmodels, matplotlib, openpyxl, and PyTorch (CPU is sufficient).

1. Run `notebooks/01_Hybrid_ARIMA_TCN_main_pipeline.ipynb`. It writes the origin-level forecasts to `Optimasi_Hybrid_ARIMA_TCN_Hasil_2025.csv`.
2. Copy that CSV next to the scripts and run, in order: `python analysis.py`, `python dm_all.py`, `python boundary.py`, `python sens2022.py`, `python fig6.py`. These scripts do not need PyTorch.
3. Run `notebooks/02_Revision_additional_experiments.ipynb` (about 30 minutes on a CPU).

### Chronological design

| Block | Forecast origins | Target dates | Origins |
|---|---|---|---|
| Residual training | 2 Mar 2022 – 24 Aug 2024 | up to 31 Aug 2024 | 907 |
| Configuration selection | 31 Aug – 24 Oct 2024 | 1 Sep – 31 Oct 2024 | 55 |
| Weight calibration | 31 Oct – 24 Dec 2024 | 1 Nov – 31 Dec 2024 | 55 |
| Test (retrospective) | 31 Dec 2024 – 24 Dec 2025 | 1 Jan – 31 Dec 2025 | 359 |

Each block ends seven days before the next one starts, so no seven-day target window crosses a block boundary.

Random seeds: 42 in the main pipeline, and 1, 7, 123, and 2024 in the seed experiments.

## License

The code is released under the MIT License (see `LICENSE`).
