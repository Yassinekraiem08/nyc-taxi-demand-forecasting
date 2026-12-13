# Section 3 · Cross-service forecasting and tuning

The [initial comparison](section3.md) selected two tree models for yellow taxi demand. We kept the same corrected 2023 input and the same five monthly validation windows. Each month receives equal weight. The [2024 test](section3-final.md) used the selected settings below.

## Does adding a second service help?

![Monthly changes in pickup MAE for both targets](section3-transfer.png)

We trained XGBoost B on the full history available before each month. For each prediction target we compared history from that service alone with the same features plus the other service’s history. Both models share calendar, geography and prior weather features. Neither receives current pickups, future data, green taxi history or service totals.

| Prediction target | Own history MAE | Both histories MAE | Error reduction | Months improved |
|---|---:|---:|---:|---:|
| Yellow taxis | 2.5230 | 2.5224 | 0.025% | 4 of 5 |
| High-volume for-hire vehicles | 11.4527 | 11.3603 | 0.807% | 5 of 5 |

**The benefit depends on the target.** Yellow taxi history reduced ride-hailing pickup MAE by 0.0924 per zone-hour. Adding ride-hailing history to yellow taxi forecasts changed error by just 0.0006. The yellow model’s September penalty offset most of its four other monthly gains. On the assignment’s log scale, the corresponding improvements were 0.44% for ride-hailing and 0.70% for yellow. These results describe predictive value. They cannot establish that demand for one service causes changes in the other.

- **Source disruption.** We kept every eligible date in the headline results. Removing September 21–24 and September 28–October 1, one week later, changed the pickup MAE benefit to 0.0273 for yellow taxis and 0.0938 for ride-hailing. This check holds the forecasts fixed and recomputes each monthly error on the remaining rows.
- **Uncertainty.** Each resample keeps all zones together, draws paired circular seven-day blocks within each month and trims them to the month’s original length. Across 10,000 repeats with seed 4525, the middle 95% of changes in pickup MAE were −0.0318 to +0.0397 for yellow and −0.1405 to −0.0510 for ride-hailing. These intervals describe variation across scored dates, conditional on the fitted models. They exclude variation from training and model selection. Five months and overlapping training periods limit generalization.
- **Audit.** The two targets each cover the same 965,473 eligible zone-hours. Each uses its own actual counts, log labels and prior-week forecast. [Monthly scores](../results/study/cross_by_fold.csv) · [All comparisons](../results/study/cross_summary.csv) · [Daily absolute-error sums](../results/study/cross_daily.csv)

## Which settings matter?

![Single-parameter changes against B](section3-parameters.png)

The first study changed several settings together. This follow-up varies one at a time around configuration B. We evaluated ten XGBoost settings using yellow and high-volume FHV history and five Random Forest settings using all services. Each fit used the same 100,000 past rows within a fold. All eligible rows were scored. This isolates single changes at the tested settings, leaving interactions between settings unmeasured.

| Model and training rows per fold | Setting | Mean log MAE | Pickup MAE | Mean fit time |
|---|---|---:|---:|---:|
| XGBoost, all past rows | 180 trees | 0.19048 | 2.5224 | 18.8 s |
| XGBoost, all past rows | **260 trees** | **0.18948** | **2.4914** | 24.4 s |
| Random Forest, 100,000 | Depth 19 | 0.19844 | 2.7423 | 11.6 s |
| Random Forest, 100,000 | **Depth 14** | **0.19760** | 2.7457 | 9.6 s |

**XGBoost improved on both scales in all five months.** Increasing the tree count from 180 to 260 reduced mean log MAE by 0.52% and pickup MAE by 1.23%. It added about 5.7 seconds per fit. The pickup improvement persisted when we excluded September, averaging 0.0190 pickups per zone-hour over the other four months. For comparison, the weekly baseline averaged 4.244 pickups of error across all five months. The 260-tree model reduced that error by 41.3%.

**Random Forest showed a trade-off.** Limiting depth to 14 reduced mean log MAE by 0.43% and improved that metric in four months. Pickup MAE increased by 0.0034 on average. The paired weekly interval for this change spans zero. We recommend depth 14 under the log-error rule. [Paired changes and sensitivity checks](../results/study/selected_changes.csv)

**Decision rule.** Rank by the mean of the five monthly log MAEs. For the forest, retain the 100,000-row training budget. For XGBoost, take the best alternative from the sampled runs, train it again on the complete expanding windows and compare it with full-window B. The full-window comparison measures transfer to a larger training set on the same validation months. Its scores remain exploratory.

[Experiment plan](../results/study/provenance/protocol.json) · [Sampled settings](../results/study/screen_summary.csv) · [Training-budget comparison](../results/study/budget_summary.csv) · [Proposed settings](../results/study/recommended.json) · [Subgroups](../results/study/selected_subgroups.csv)

The settings above are recommendations for the yellow taxi target. The original `src.tree_selection --freeze` command covers the initial candidates only. We recorded the [updated settings](../configs/section3_frozen.json) separately before scoring 2024.

## Forecasts for operations

The [updated 2023 export](../results/study/demand_validation.parquet) contains **yellow taxi forecasts in pickup counts**. Use `rf_pickups` and `xgb_pickups` directly, without exponentiating them again. Both columns are float32. Service, zone, hour, forecast origin and fold identify each row. The forecast origin is the start of the next one-hour target interval. The original export remains available to reproduce the initial results. Use one export per comparison. The [2024 export](../results/final/demand_test/) omits the validation fold.

## Reproduction

Install the shared requirements and set `TAXI_PANEL_DIR` as in the [initial instructions](section3.md#reproduction). Point `original` to that run’s complete local output, including the five full-window prediction files. The following commands only access the 2023 panel. Use separate output directories so the committed summaries remain intact.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=7
original=results/section3-reproduction
work=results/study-reproduction
python -m src.tree_reverse --out "$work/reverse"
python -m src.tree_cross --original "$original" --reverse "$work/reverse" --out "$work/tables"
python -m src.tree_sweep --out "$work/sweep"
python -m src.tree_confirm --sweep "$work/sweep" --out "$work/confirm"
python -m src.tree_refine --original "$original" --sweep "$work/sweep" --confirm "$work/confirm" --out "$work/tables"
python -m src.tree_transfer_plot --results "$work/tables" --out "$work/transfer.png"
python -m src.tree_parameter_plot --results "$work/tables" --out "$work/parameters.png"
```

The [run manifests](../results/study/provenance/) record input, seed, setting and source fingerprints. The reverse script’s source fingerprint predates a formatting change to the checkpoint JSON dictionary. Model code, data and scores are unchanged. Training-time and memory measurements come from single runs and depend on hardware. The original five-month control used a full window for XGBoost and a 100,000-row sample for the forest.
