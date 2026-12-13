# Section 3 · Forecasting yellow taxi demand in 2024

**XGBoost had the lowest mean absolute error (MAE) in all 12 months** among the six forecasts compared. It missed by 2.736 pickups per zone-hour on average, a 37.0% reduction from repeating the same hour last week and a 13.8% reduction from yellow-only Lasso. The largest operational concern was underprediction during busy hours.

[2024 forecasts for Section 5](../results/final/demand_test/) · [Full scores](../results/final/comparison.csv) · [Monthly scores](../results/final/monthly.csv) · [Frozen settings](../configs/section3_frozen.json)

![Validation and test MAE by model on the pickup and log scales](section3-final.png)

## Test design

We forecast the number of yellow taxi pickups in each of 263 zones for the hour beginning at the forecast time. Both trees learned from 2023 data only. We selected settings by equally weighting the five monthly log MAEs from July through November 2023, then [recorded the settings before testing](https://github.com/Yassinekraiem08/nyc-taxi-demand-forecasting/commit/967c172cfb466ea5e56a1d8279db2de150a5d6ae). Neither model was updated during 2024. At each forecast time, we allowed earlier observations from that year, including pickup lags, observations from neighboring zones and recent completed trips. This is a rolling one-hour forecast. It assumes those inputs are available at the hour boundary.

The corrected 2024 panel contained 2,310,192 zone-hours. Following the shared rule, we excluded March 10 at 02:00 and November 3 at 01:00 local time because New York skipped or repeated those hours. We scored the same **2,309,666** remaining zone-hours for each model, including zeros. Each row gets equal weight for the annual test. The validation and test periods cover different seasons and use different aggregation rules.

## Results

| Model | Log MAE | Pickup MAE | Pickup RMSE | Relative MAE |
|---|---:|---:|---:|---:|
| XGBoost | **0.23087** | **2.736** | **9.172** | **0.630** |
| Random Forest | 0.24002 | 2.984 | 10.088 | 0.687 |
| Lasso | 0.25143 | 3.176 | 10.653 | 0.731 |
| Linear regression | 0.25144 | 3.176 | 10.653 | 0.731 |
| Historical mean | 0.26091 | 4.254 | 15.331 | 0.979 |
| Same hour last week | 0.28543 | 4.344 | 15.790 | 1.000 |

The log target is `log(1 + pickups)`. We clip negative predicted log values to zero and convert them with `expm1`. Relative MAE is the model’s pickup MAE divided by the same-hour-last-week MAE on the same test rows. The shared code calls this ratio `mase_pickups`. Its denominator uses test observations, which differs from conventional training-scaled MASE. RMSE gives more weight to large misses.

The four reference models come from [Section 2](../results/test_metrics.csv). Linear regression and Lasso use yellow-only features. The historical mean averages the training target by zone, weekday and hour. We checked the [published forecasts](../results/predictions_test.parquet) for matching keys and scores. The independent replay of Section 2 matched each published aggregate metric within 0.000000001 before float32 export. The [monthly](../results/final/monthly.csv) and [subgroup](../results/final/subgroups.csv) breakdowns use the exported reference forecasts, so small rounding differences are expected.

## Where the models missed demand

![Hourly MAE and signed bias during busy and other hours](section3-diagnostics.png)

- **Busy hours.** The 95th percentile of normal-length training hours was 7,655.3 citywide pickups. Across the 979 test hours with at least 7,656 pickups, XGBoost had the lowest pickup MAE (4.603). Its average forecast fell short by 2.254 pickups per zone, versus 0.337 outside those hours. Lasso had smaller busy-hour bias (−1.646) but higher MAE (4.720). An allocation study should measure unmet demand directly. Lower average error alone cannot establish better fleet performance.
- **Time and geography.** XGBoost’s MAE rose from 0.906 at 04:00 to 4.027 at 22:00. Manhattan contributed large absolute misses, with MAE of 8.193 versus 13.532 for last week. In low-volume Staten Island, the weekly forecast narrowly beat XGBoost (0.01625 versus 0.01632).
- **Demand level.** Zero pickups occurred in 56.2% of scored rows. In the 232,518 rows with 50 or more actual pickups, XGBoost’s MAE reached 18.58. Realized demand and busy-hour flags are retrospective diagnostics. A dispatcher cannot use them to choose a forecast in advance.

## Training cost and limits

| Model | Inputs | Training rows | Fit | Predict all test rows | Peak process RSS |
|---|---|---:|---:|---:|---:|
| XGBoost, 260 rounds | Yellow and high-volume FHV | 2,303,880 | 35.92 s | 2.67 s | 4,860 MiB |
| Random Forest, 72 trees, depth 14 | All services | 100,000 | 9.33 s | 3.47 s | 5,072 MiB |

Both fits used seven workers and seed 4525. The forest used a fixed sample from all of 2023 (seed 4531). The timing excludes preparation, while peak process memory includes loaded data during preparation, fitting and prediction. These are single-run measurements. The two models differ in training size and features, so their difference cannot be attributed solely to the algorithm. See the [matched experiments](section3-study.md) and [training-size measurements](../results/section3/scaling_july.csv) for the 2023 controls.

## Use the forecasts in Section 5

The four quarterly Parquet files form one dataset. Each row contains `service`, `zone`, `forecast_origin`, `hour`, `rf_pickups` and `xgb_pickups`. The column name identifies the model. Both forecasts are already in **pickup counts** and can be fractional. The origin equals the start of the target hour in New York local time. Join to Section 2 on zone and hour for yellow taxis. Keep observed values separate from optimization inputs.

```python
import pandas as pd

forecasts = pd.read_parquet("results/final/demand_test")
assert len(forecasts) == 2_309_666
assert not forecasts.duplicated(["zone", "hour"]).any()
# For a solver expecting one row per model and zone-hour
long = forecasts.melt(
    id_vars=["service", "zone", "forecast_origin", "hour"],
    value_vars=["rf_pickups", "xgb_pickups"],
    var_name="model",
    value_name="predicted_pickups",
)
long["model"] = long["model"].str.removesuffix("_pickups")
```

Use [out-of-fold 2023 counts](../results/study/demand_validation.parquet) to develop operational policies. Keep 2024 for comparing policies fixed in advance. Section 2 exports are on the log scale.

## Reproduction

From the repository root, install the dependencies in `requirements.txt`. The [manifest](../results/final/manifest.json) records the exact versions used, input configuration and output fingerprints. The tests check the release without raw panels.

```bash
python -m pytest -q
python -m src.tree_final_plot --input results/final/comparison.csv --out comparison.png
python -m src.tree_diagnostics --input results/final/subgroups.csv --out diagnostics.png
```

To reproduce the fixed run, set `TAXI_PANEL_DIR` to the folder with the corrected annual panels, named `panel_2023-01_2023-12.parquet` and `panel_2024-01_2024-12.parquet`. Use fresh output paths. The predictor reads no 2024 outcome columns. The scorer uses the saved predictions and the Section 2 export. It never trains a model.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=7
python -m src.tree_holdout --work results/replay-fit
python -m src.tree_final --work results/replay-fit --out results/replay-scores
```
