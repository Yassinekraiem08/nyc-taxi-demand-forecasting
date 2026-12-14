# Data for the forecasting experiments

The [NYC Taxi and Limousine Commission](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) publishes monthly trip records and zone boundaries. We aggregated yellow, green and high-volume for-hire trips by New York local hour and pickup zone. A zone with no recorded pickups still has a row.

The saved predictions and metrics are in [results](../results/README.md). The raw trips and the team's two prepared annual panels are separate. The training scripts start with those panels. Downloading a monthly TLC file alone will not produce the weather, neighboring-zone or completed-trip features they expect.

## Inspect results or run the map

The tests use small examples and saved results. For the map and the reported relocation distances, put [taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) here. Keep the ZIP intact. The code extracts the shapefile beside it, so the directory must be writable.

## Refit the models

Use a working copy because several training commands replace saved outputs. Place the corrected files below in this directory, or set the variables to the directory containing them.

- `panel_2023-01_2023-12.parquet` covers training and validation.
- `panel_2024-01_2024-12.parquet` covers the held-out test.

From the repository root, with the [Python environment](../README.md#run-the-dashboard) active, run

```bash
export TAXI_PANEL_DIR="$PWD/data"
export TAXI_DATA_DIR="$TAXI_PANEL_DIR"
export PANEL_DIR="$TAXI_PANEL_DIR"
```

[The panel reader](../src/data.py) lists the required columns. For each service, `target_*` is the log of one plus the pickup count. The current hour's targets and counts stay out of the predictor inputs. The [January checks](../docs/audits/) compare trip duration and speed features with the underlying trip records.

### Baselines and regularization

```bash
python -m src.run validate
python -m src.run test
python -m src.run predict
```

The commands select settings on 2023, score the annual test and write zone-hour predictions. The separate `monthly` command refits before each month and is a sensitivity analysis.

### Poisson regression

[Stephen's original script](../poisson.py) reads the prepared panels from `data/output/` relative to the working directory. Follow the [Poisson instructions](../results/poisson/README.md) to point it to the same inputs without duplicating them.

### Trees, networks and fleet decisions

- The [initial tree study](../docs/section3.md#reproduction) compares models and training budgets. The [follow-up study](../docs/section3-study.md#reproduction) varies inputs and hyperparameters. The [annual run](../docs/section3-final.md#reproduction) uses the frozen settings.
- The [neural experiments](../notebooks/README.md) use the same panels and require PyTorch for training.
- The [dispatch instructions](../src/repositioning/README.md) cover quantile models, forecast assembly, the hourly optimization and plots.
