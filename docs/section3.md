# Section 3 · Next-hour yellow taxi forecasts

**Initial 2023 comparison.** See the [follow-up study](section3-study.md) for the reverse forecast, single-parameter comparisons and updated validation forecasts. These results cover 965,473 zone-hours across 263 zones. See the [2024 results](section3-final.md) for the final comparison. [Read the validation brief](section3-validation.pdf) or [inspect the six-model table](../results/section3/model_comparison.csv).

![Five-month comparison of six models and hourly tree errors](section3-comparison.png)

## Findings

- Full-window XGBoost with yellow and high-volume FHV history achieved 0.19048 mean log MAE and 2.522 pickup MAE. The weekly baseline averaged 4.244 pickups of error. Comparing the two averages gives a 40.6% reduction.
- Random Forest trained on 100,000 past rows per fold with all services achieved 0.19844 and 2.742 respectively. The two leading models used different training budgets. See the [matched 100,000-row comparisons](../results/section3/summary.csv) for a fairer comparison of algorithms.
- FHV history improved XGBoost count MAE in four months. Across all five months it changed MAE by only −0.0006 pickups versus yellow-only history. September offset most gains. This experiment predicts yellow trips only. The follow-up study covers the reverse direction.
- Busy hours had a mean signed XGBoost error of −2.28 pickups per zone. Busy means the realized citywide count reached the training window’s 95th percentile. Realized demand and busy flags are used only for retrospective analysis. See [subgroups](../results/section3/subgroups.csv).

## Using the forecasts

[Download the initial predicted pickup counts](../results/section3/demand_validation.parquet) to reproduce this comparison. Use the [updated forecasts](../results/study/demand_validation.parquet) for new operations work. The two forecast columns are **already in pickups**, in float32. No labels or busy flags are included. Each row has service, zone, forecast_origin, hour, fold, rf_pickups and xgb_pickups. The target interval starts at `hour` and lasts one hour. The forecast is issued at that boundary using only preceding observations. Times use New York local wall time. Include zero-demand zones.

```python
import numpy as np
import pandas as pd

trees = pd.read_parquet("results/section3/demand_validation.parquet")
baselines = pd.read_parquet("results/predictions_validation.parquet")
keys = ["zone", "hour", "fold"]
pred = trees.merge(baselines[keys + ["linear", "lasso", "historical_mean", "seasonal_naive"]],
                   on=keys, validate="one_to_one")
assert len(pred) == len(trees) == len(baselines) == 965473
for model in ["linear", "lasso", "historical_mean", "seasonal_naive"]:
    pred[model + "_pickups"] = np.expm1(pred[model].astype(float)).clip(lower=0)
```

Use `xgb_pickups` or `rf_pickups` for simulated deployment. Keep observed outcomes separate until evaluating decisions. For a spatial comparison, use the identical target, keys and five folds. The selected tree configuration IDs are in [selected.csv](../results/section3/selected.csv).

## Evaluation and model choice

1. Train January through June 2023 and validate July. Expand training by one month at a time through October and score November. Retain DST anomalies during training to match Section 2. Exclude the repeated hour on November 5 from scoring. December belongs to the later refit.
2. Predict log(1 + pickups). Clip negative log forecasts to zero and invert with `expm1` without rounding. This point estimate can underpredict counts when uncertainty is high.
3. Rank complete candidates in each family by the equally weighted mean of the five monthly log MAEs. Every eligible zone-hour receives equal weight within a month. [Recommended configurations](../results/section3/recommendation.json) are validation choices. These refer to the original grid only. The [frozen settings](../configs/section3_frozen.json) include the follow-up experiments.
4. Report MAE and RMSE on both scales. The project’s MASE uses MAE divided by the same-row seasonal forecast MAE on each scale, averaged across months. This differs from textbook training-denominator MASE and from the ratio of two five-month averages. Subgroups and sensitivity checks pool rows and leave undefined ratios blank.

Section 2 provides the shared folds, seasonal naive and historical mean baselines, plus yellow-only linear and Lasso results from [PR #7](https://github.com/Yassinekraiem08/nyc-taxi-demand-forecasting/pull/7). Seasonal naive repeats the same zone-hour one week earlier. Historical mean averages log demand by zone, weekday and hour. All four Section 2 forecasts were independently rerun on the five 2023 folds at their chosen settings. The maximum absolute difference from the published scores was below 1e-9.

## Inputs and experimental controls

Use 1, 2, 3, 24 and 168-hour lags, a three-hour mean to smooth short-term fluctuations and a 24-hour mean to capture the daily level. Include trends, neighboring history, earlier weather, recent drop-offs, calendar features, zone and borough. Nine bits encode zone IDs compactly but can group unrelated zones. Borough uses six indicators. Earlier aggregates are assumed available at the boundary. Actual publication delays are outside this historical study.

Duration and speed average the nonempty hourly means of trips completed in the three preceding hours, grouped by pickup zone. XGBoost accepts missing values. Random Forest uses medians fitted to each training subset plus missingness flags. The [paired traffic comparison](../results/section3/traffic_change.csv) uses the same model settings with and without those corrected fields. The historical reference excluded the fields entirely.

| Parameter | Forest A | Forest B | XGBoost A | XGBoost B |
|---|---:|---:|---:|---:|
| Trees | 40 | 72 | 100 | 180 |
| Maximum depth | 14 | 19 | 6 | 8 |
| Minimum leaf samples | 6 | 3 | — | — |
| Features per split | 0.40 | 0.30 | — | — |
| Learning rate | — | — | 0.10 | 0.065 |
| Minimum child weight | — | — | 10 | 25 |
| Row fraction per tree | — | — | 0.85 | 0.90 |
| Column fraction per tree | — | — | 0.85 | 0.75 |
| L1 / L2 leaf penalties | — | — | 0 / 1 | 0.05 / 5 |

Forest trees use bootstrap samples. Boosting adds a tree each round, with the learning rate shrinking its contribution. Greater depth allows more interactions. Child weight limits how little curvature can support a split, equivalent to a minimum row count with unit-weight squared error. Row and column fractions vary the data seen per tree. L1 can zero small leaf weights and L2 shrinks their magnitude. The two configurations changed multiple parameters together, so the comparison cannot isolate a single parameter’s effect. See [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html).

The paired runs use the same 100,000 rows sampled without replacement within each training window for both configurations and feature scopes. Full-window XGBoost B uses yellow only, yellow plus FHV, and all services. The [July scaling study](../results/section3/scaling_july.csv) uses nested yellow-only training samples with fixed settings. Timings exclude feature construction and file I/O. RSS samples every 50 ms include the loaded panel and retained allocations. Runs used seven workers on an AMD EPYC 9V74 CPU. Treat single-run times as approximate.

## Data checks and limits

- The [45 alignment checks](../results/section3/alignment.csv) cover targets, lags, rolling values and totals within the 2023 panel.
- [January yellow](audits/check_yellow.json) and [high-volume FHV](audits/check_fhv.json) speed and duration agreed with a raw-trip reconstruction for all 194,094 eligible zone-hours per service, including missing values. The first six hours can require December records. All 3,201 previously identified yellow cases involving unfinished trips disappeared. This check cannot establish completion timing for all months or green taxis.
- The [original September TLC file](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-09.parquet) has 15,178 trips on September 22–24 versus 323,430 one week earlier. Restricting pickup zones to 1–263, distances to (0, 100) miles and durations to (0, 3] hours yields 9,005 versus 307,017. [Every September zone-hour matched the panel](../results/section3/september.csv). The drop is present upstream. Its cause is unknown. [TLC describes limitations of the records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- Keep all dates for model selection. The [post-hoc sensitivity check](../results/section3/sensitivity.csv) removes September 21–24 and the corresponding week-later period only for rescoring. XGBoost still beats the seasonal baseline by 33.0% on pooled rows. Overlapping training windows and validation-based selection limit generalization claims.

## Reproduction

From the repository root, install the shared requirements. The [full-run manifest](../results/section3/full/manifest.json) records versions, inputs, hashes, seed 4525 and exact settings. Use the corrected 2023 panel with SHA-256 `f294c9de0e1449f5bede78932ba4010085a3017d769ed3acd0a4eb1c32ae6ee9`. Keep source data and intermediate predictions local. The published forecast and aggregate tables support the tests without raw data.

```bash
python -m ruff check src tests
python -m pytest -q
python -m src.tree_selection
python -m src.tree_plots

export TAXI_PANEL_DIR="/path/to/panels"
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
panel="$TAXI_PANEL_DIR/panel_2023-01_2023-12.parquet"
out=results/section3-reproduction
python -m src.tree_audit "$panel" --out "$out"
python -m src.tree_run full --out "$out"
python -m src.tree_run paired --out "$out"
python -m src.tree_run scaling --out "$out"
python -m src.tree_summary --out "$out"
python -m src.tree_comparison --out "$out"
python -m src.tree_selection --out "$out"
python -m src.tree_handoff --out "$out"
```

Use a fresh output directory for each reproduction. The original full run restarted after fold three. Identical manifests and all five saved folds were verified before scoring. Reproduction runs the full sequence directly.

Optional source checks require local copies of the [monthly TLC files](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). The yellow audit also uses the earlier panel to count previously affected examples.

```bash
python -m src.tree_coverage data/yellow_tripdata_2023-09.parquet "$panel" --out "$out/september.csv"
python docs/audits/check_yellow.py --raw data/yellow_tripdata_2023-01.parquet --old data/original_2023.parquet --new "$panel"
python docs/audits/check_fhv.py --raw data/fhvhv_tripdata_2023-01.parquet --panel "$panel" --out "$out/check_fhv.json"
```
