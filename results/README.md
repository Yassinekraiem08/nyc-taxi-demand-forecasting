# Reading the saved results

For the 2024 comparison on page 6 of the [report](https://nyc-taxi-jet.vercel.app/NYC-Taxi-Forecasting.pdf), use the six `test` rows in [final/comparison.csv](final/comparison.csv), the four rows in [gnn/test_metrics.csv](gnn/test_metrics.csv) and the median forecast in [quantile/test_metrics.csv](quantile/test_metrics.csv). These give 11 forecasts. The lower and upper quantiles describe the prediction interval.

The headline metric is mean absolute error in pickups per zone-hour. The columns called MASE here divide MAE by the weekly baseline's MAE on the same evaluation rows. The report labels this ratio **relative MAE** to distinguish it from scaling by training-period errors.

The [Poisson comparison](poisson/README.md) scores log forecasts on the full panel, including the two daylight-saving hours. Its ratios use its own weekly log error. No zone-level Poisson predictions were saved for the dispatch experiment.

## Which table answers which question?

| Question | Files |
| --- | --- |
| How did regularization affect the linear models? | [Validation sweep](validation_sweep.csv), [selected settings](selection.csv), [test errors](test_metrics.csv) |
| What did the trees gain from cross-service data? | [Cross-service results](study/cross_summary.csv), [sensitivity](study/selected_sensitivity.csv) |
| Where did forecasts fail? | [Monthly errors](final/monthly.csv), [subgroup errors](final/subgroups.csv) |
| Did graph connections help? | [Neural validation and testing](gnn/README.md) |
| How reliable were the demand intervals? | [Quantile coverage by group](quantile/test_by_group.csv) |
| Which fleet plan served more rides? | [Operating scenarios](repositioning/ops_summary.csv), [hourly outcomes](repositioning/ops_results.parquet) |

## Joining forecasts

`hour` marks the start of the predicted hour in New York local time. Join yellow taxi predictions on `zone` and `hour`. Include `fold` for the 2023 validation forecasts. For quantiles, select one quantile before joining.

| Forecast file | Stored units |
| --- | --- |
| [Baselines and linear models](predictions_test.parquet) | Forecast columns use `log1p(pickups)`. The observed `pickups` column is a count. |
| [Tree forecasts by quarter](final/demand_test/) | `rf_pickups` and `xgb_pickups` are counts. |
| [Weighted GraphSAGE](gnn.parquet) | `pred` uses `log1p(pickups)`. |
| [Quantile forecasts](quantile/demand_test_quantiles.parquet) | `pickups` is a count for the indicated quantile. |

Apply `max(0, expm1(pred))` once to a log forecast to recover counts. The GraphSAGE export contains 2,310,192 rows. For annual comparisons, keep the 2,309,666 keys in the baseline test file. That excludes 02:00 on March 10 and 01:00 on November 3 across all 263 zones.

The [fleet forecasts](repositioning/forecasts.parquet) cover only the four simulation weeks. Use [the dispatch guide](../src/repositioning/README.md) to reproduce that comparison.
