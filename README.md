# ServiceCast

**Hard-drive failure forecasting with survival analysis, a monthly failure forecast, and Monte Carlo planning for service cost, parts demand and proactive replacement.** Built on Backblaze Drive Stats via the Kaggle dataset [`backblaze/hard-drive-test-data`](https://www.kaggle.com/datasets/backblaze/hard-drive-test-data), served through a FastAPI dashboard.

A data center with tens of thousands of drives loses some every day. The naive plan is a flat rate ("we lost 1.2% last year, so plan for 1.2%"). That ignores that hardware models differ, that an aging fleet fails faster, and that a drive reporting pending sectors is not the same as a clean one. ServiceCast models each drive's **time to failure**, turns the curves into **per-drive probabilities for the next month**, and simulates the fleet thousands of times to give planners a **range** ("90% chance it is under 69, stock 69 spares") instead of a number.

The full analysis, with every step explained, is in **[`notebooks/ServiceCast.ipynb`](notebooks/ServiceCast.ipynb)**.

## Results on the Kaggle snapshot

The snapshot holds 3.06M drive-day rows (after removing duplicated days) from 50 days of 2016: January 1-21 and April 1-29. 65,993 drives, 69 hardware models, 205 failures, 7.0M drive-days of exposure, an annualized failure rate of 1.06%.

Everything is fitted on **January** and judged on **April**: a forecast made on April 1 from that morning's fleet snapshot (62,952 drives), scored against the failures of the next four weeks, in hardware-model x week cells.

| Forecaster | 4-week total (actual 122) | MAE per model-week | MAE per model (4-week) | C-index |
|---|---:|---:|---:|---:|
| Pooled flat rate (January failures per drive-day) | 113.8 | 1.46 | 5.33 | |
| Per-model flat rate | 115.1 | 0.80 | 2.37 | |
| Weibull per model, age only | 128.5 | 0.93 | 2.92 | 0.771 |
| **ServiceCast**: Weibull per model x Cox SMART hazard ratio | 128.7 | 0.94 | 2.96 | **0.827** |
| SMART hazard ratio alone | | | | 0.703 |

* **Against the pooled flat rate, the survival forecast cuts error by 36% per model-week and 45% per model.** The flat rate predicts 13 HGST 4 TB failures (there were 0) and 63 Seagate 4 TB failures (there were 78).
* **Honest caveat:** over a 50-day snapshot fleet aging barely moves, so a *per-model* flat rate is as good on counts as the survival models. The Weibull curves earn their keep as the horizon lengthens and the fleet ages. The same code runs on the full Backblaze year (25M+ rows) for a twelve-month backtest; see *Scaling up*.
* **The SMART signal is in the ranking, not the totals.** The concordance index asks: of the drives that failed, did the model rank them above the survivors? 0.83 with age + SMART flags, 0.77 with age alone, 0.70 with SMART alone. On April 1 the riskiest 1% of the fleet (629 drives) held 47 of April's 122 failures, against 25 for the age-only ranking; the riskiest 10% held 69.
* **Calibration.** By risk decile, predicted and actual failures agree in the middle of the distribution; at the very top the model is conservative (the top 1% was predicted 12.6 failures and had 47), because flags cap how extreme a hazard ratio can get. The Monte Carlo band for the April 1 fleet was P05 110 to P95 148 with P50 128, and the actual 122 fell inside it.
* **Cox hazard ratios** (stratified by model, L2 penalty chosen by 5-fold cross-validation inside the training window): pending sectors x2.8 (95% CI 1.9-4.2), offline-uncorrectable sectors x5.2 (3.0-9.1), reported uncorrectable x1.3, reallocated sectors x1.1, command timeouts x1.0, temperature x1.0 per 10 C. Ratios multiply.
* **Live forecast** for the 64,562 drives running on April 29, 2016, next 30 days: expected 59.2 failures, P50 59, P90 69, service cost at P90 $21,045 at $260 per drive + $45 labor. 860 drives sit above a 0.4% monthly risk; the dashboard lets you move that threshold and see what it costs to pre-empt what.

| | |
|---|---|
| ![Kaplan-Meier by model](docs/figures/km_by_model.png) | ![Weibull hazard](docs/figures/weibull_hazard.png) |
| ![Backtest](docs/figures/backtest_weekly.png) | ![Lift curve](docs/figures/lift_curve.png) |

![Monte Carlo](docs/figures/montecarlo_hist.png)

## How it works

```
raw drive-day CSVs (Kaggle / Backblaze)  ->  polars scan: dedupe, NA, capacity fix
      -> one record per drive: entry age, exit age, failed-or-censored, first-day SMART
      -> Kaplan-Meier by model | Weibull by model | Cox (SMART flags, stratified by model)
      -> per-drive p = 1 - exp(-HR [H_m(a+h) - H_m(a)])
      -> monthly forecast (sum of p) + Monte Carlo (fleet-wide draws)
      -> service cost, parts demand to P90, proactive-replacement list
      -> artifacts/  ->  FastAPI  ->  dashboard at /
```

1. **Drive-days to drives.** One row per drive on the **age** scale (SMART 9 power-on hours / 24). Most drives were installed before the data begins, so the records are *left-truncated*: a drive first seen at age 900 joins the risk set at 900. Drives still running at the end are *right-censored*. Covariates come from a drive's first day in the window so nothing from its future leaks into its own record.
2. **Kaplan-Meier** per hardware model, with entry times, over the age range where at least 100 drives are under observation (the risk set is not monotone in age when batches are installed at once).
3. **Weibull** per model by maximum likelihood with left truncation. Shape `k` separates infant mortality (`k<1`), constant hazard (`k=1`, the flat-rate assumption) and wear-out (`k>1`). Models with fewer than 8 failures borrow the pooled shape and get their own scale in closed form.
4. **Cox proportional hazards**, stratified by model so each model keeps its own baseline hazard, with SMART *flags* as covariates. Flags, not log-counts: on a three-week window the counts were near-separable and gave a drive with 100 pending sectors a hazard ratio of 10^13, which wrecked the baseline for every other drive. The notebook reproduces that failure.
5. **Forecast.** Each model's Weibull scale is re-estimated with the hazard ratios as offsets, so the SMART ratios redistribute risk among drives without inflating the total. `p = 1 - S(a+h)/S(a)` per drive; sums give expected failures per model per week.
6. **Monte Carlo.** Every drive's fate is a Bernoulli draw; 5,000 fleet-wide draws give P50/P90 overall and per model, the cost at P90, and the proactive candidates above a risk threshold with the expected failures they carry.
7. **Serving.** `python -m servicecast.pipeline` writes `artifacts/`; `servicecast.api` serves them with a dashboard whose sliders (horizon, runs, part and labor cost, threshold) recompute every drive's probability from its stored age, model curve and hazard ratio.

## Repository layout

```
servicecast/
  data.py         download (kagglehub or Backblaze), scan, dedupe, aggregate to per-drive records, SMART features
  survival.py     Kaplan-Meier, Weibull MLE with truncation and offsets, Cox, concordance index
  forecast.py     ServiceCastModel (Weibull x Cox), baselines, cross-validated penalty, time-based backtest
  montecarlo.py   vectorised fleet simulation and the planning summary
  pipeline.py     end-to-end run that writes artifacts/
  api.py          FastAPI service; static/dashboard.html is served at /
notebooks/ServiceCast.ipynb   the full analysis, executed, with figures
scripts/build_notebook.py     regenerates the notebook source from cells
artifacts/        pipeline outputs: summary.json, backtest tables, Weibull and Cox tables, fleet_risk.parquet, montecarlo.json
data/processed/   per-drive tables and fleet snapshots (small parquet files, committed); data/raw is not committed
tests/            pytest suite: synthetic survival data, Monte Carlo, data aggregation, API round trip
docs/figures/     figures used above
```

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Run the pipeline (downloads the 202 MB Kaggle archive once with `kagglehub`, no credentials needed; about a minute end to end):

```bash
python -m servicecast.pipeline --source kaggle
```

Serve the API and dashboard at http://127.0.0.1:8000 (interactive docs at `/docs`):

```bash
uvicorn servicecast.api:app --reload
```

Endpoints: `GET /api/summary`, `/api/models`, `/api/survival/{model}`, `/api/forecast?horizon=30`, `/api/drives/top?n=50`, `/api/backtest`, `/api/cox`, `POST /api/simulate` with `{horizon_days, n_sims, unit_cost, labor_cost, threshold}`.

Rebuild and execute the notebook, and run the tests:

```bash
python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/ServiceCast.ipynb
```

```bash
pytest
```

## Data notes

The Kaggle file is one `harddrive.csv` (1.26 GB). Three quirks are handled in `servicecast/data.py`: missing SMART values are the string `NA`; the first day of each block is duplicated row-for-row (120,497 extra rows, including 10 duplicated failures); and `capacity_bytes` was exported as the bit pattern of an int64 read as a double, so 4 TB appears as `1.98e-311` and is recovered by reinterpreting the bits.

### Scaling up

Backblaze publishes every quarter since 2016 at a fixed URL pattern. The loader accepts any set of those archives, tolerates schema drift between quarters, and streams them with Polars, so the full 2016 year (four quarterly zips, 25M+ drive-days) runs through the same pipeline:

```bash
python -m servicecast.pipeline --source backblaze --names data_Q1_2016 data_Q2_2016 data_Q3_2016 data_Q4_2016
```

Adjust `train_end` / `test_start` in `servicecast/pipeline.py` (`DEFAULTS`) for a longer training window and a multi-month backtest.

## Limitations and next steps

Fifty days is a short window; the full-year run is the natural next step. SMART semantics differ by manufacturer, so flags are coarse: per-manufacturer thresholds and time-varying covariates (the counters' trajectories rather than their level on the forecast date) are the obvious upgrade. Proportional hazards does not hold across models (the Weibull shapes differ), hence the stratified Cox fit; `lifelines` cannot run the Schoenfeld test on left-truncated data, so the notebook runs it on the calendar clock instead. Calibration at the very top of the risk list rests on a handful of drives per month and should be re-checked as data accumulates.

## Acknowledgements

Data: [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data), cited as the source per Backblaze's terms, via the Kaggle mirror by Backblaze. Survival models: [lifelines](https://lifelines.readthedocs.io/). Code is MIT licensed; the data itself remains Backblaze's and may not be sold.
