# Forecasts and vehicle repositioning

We replayed the weeks starting January 8, April 8, July 8 and October 7, 2024. Each hour starts with the previous hour's drop-offs in each zone as the estimate of available cars. A linear program chooses how many cars to keep or send elsewhere. We score the plan against recorded pickups.

The objective adds empty miles to a penalty for each missed pickup. The [main scenario](../../results/repositioning/ops_summary.csv) uses `rho = 5` and `supply_factor = 1`. The other scenarios vary the penalty to 2 or 10 miles, or multiply supply by 0.8 or 1.2. The `perfect` and `noisy_*` cases use observed pickups to study sensitivity to forecast error. They are simulation controls.

## Replay the four weeks

Start in the repository root with the [Python environment](../../README.md#run-the-dashboard) active. Save [taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) in `data/` and leave it zipped. Both [the dashboard](../../dashboard.py) and [the batch evaluator](run.py) use [distances between zone centers](costs.py). The fallback borough estimates produce different totals.

The [saved forecast file](../../results/repositioning/forecasts.parquet) already contains predictions for 672 hours. To recompute the operating results and figures, run the following in a working copy.

```bash
export PANEL_DIR="$PWD/data"
python -m src.repositioning.run evaluate
python -m src.repositioning.run plots
```

To regenerate only the figures from the saved hourly outcomes, run the second Python command. To explore a single hour, run `python -m streamlit run dashboard.py`.

## Rebuild the forecasts

This step requires the [annual panels](../../data/README.md). [The quantile model](../quantile.py) estimates the 10th, 50th and 90th percentiles. The simulator uses the median and the 90th percentile alongside the linear, tree and neural forecasts.

```bash
export TAXI_PANEL_DIR="$PWD/data"
export PANEL_DIR="$TAXI_PANEL_DIR"
python -m src.quantile validate
python -m src.quantile test
python -m src.repositioning.run forecasts
```

[The forecast loader](forecasts.py) reads the [baseline file](../../results/predictions_test.parquet), [tree predictions](../../results/final/demand_test/), [quantiles](../../results/quantile/demand_test_quantiles.parquet) and [GraphSAGE predictions](../../results/repositioning/extra_models/gnn.parquet). The two copies of `gnn.parquet` in this release are identical. After refitting GraphSAGE, copy the new `results/gnn.parquet` to `results/repositioning/extra_models/gnn.parquet` before running the forecasts command. Its columns are `zone`, `hour` and `pred`, with `pred` on the log scale.

Run `evaluate` and then `plots` again after rebuilding the forecasts.
