# NYC Taxi Demand Forecasting

The OverFitters

Predict next-hour pickups by NYC taxi zone using historical trip records. Core scope: forecasting. Proposed extensions: vehicle repositioning (B) and simulation/visualization (C), subject to team agreement.

## 2024 yellow taxi test

[Section 3 results and reproduction](docs/section3-final.md) cover 2,309,666 eligible zone-hours. XGBoost averaged 2.736 pickups of absolute error, 37.0% below the weekly baseline. It underpredicted busy hours by 2.254 pickups per zone on average.

For Section 5, read the four quarters together with `pd.read_parquet("results/final/demand_test")`. The [test forecasts](results/final/demand_test/) are in pickup counts. Use `zone` and `hour` to join yellow taxi rows with the [Section 2 log forecasts](results/predictions_test.parquet).

## 2023 validation

The [updated tree study](docs/section3-study.md) covers both directions of cross-service prediction, one-parameter comparisons and the selected settings. The [initial tree experiments and reproduction steps](docs/section3.md) cover five chronological folds and 965,473 yellow taxi zone-hours. The [comparison](docs/section3-comparison.png) includes the four Section 2 forecasts and both trees.

For integration, [Section 3 forecasts](results/study/demand_validation.parquet) contain predicted **pickup counts**. [Section 2 forecasts](results/predictions_validation.parquet) contain **log1p** forecasts. Join on `zone`, `hour` and `fold` for yellow taxis.

## Team

- Yassine Kraiem (yk3214)
- Yaser Albaker (ya2616)
- Jeanne MacGregor (jm6290)
- Stephen Igbinosa (si2350)
- Derin Ercelebi (de2519)

## Setup
Python 3.11 or newer.
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Official data source

The professor specifies [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) as the primary source. Use its published monthly Parquet files, data dictionaries and geographic resources.

Proposed pilot downloads (January 2023):
- [Yellow taxi Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet)
- [High-volume for-hire vehicle Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2023-01.parquet)
- [Taxi zone lookup CSV](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- [Taxi zone geometry archive](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)

The TLC listing includes all months of 2023 and 2024 for both services. Pilot with yellow taxi, then expand to cross-service experiments. Record source URLs, months, schema, row counts and validation results when downloading. TLC does not guarantee accuracy or completeness; audit raw records. External weather must be obtained separately. The Section 3 checks cover January trip features and September yellow pickup counts.

Keep raw and processed data in data/ locally; never commit datasets or credentials.

## Structure
- src/: ingestion, features, models, evaluation and optional optimization
- tests/: unit and leakage tests
- configs/: experiment settings
- notebooks/: exploration
- results/: local outputs

## Research protocol
Start with a proposed one-month yellow taxi pilot. Aggregate pickups by service, zone and hourly timestamp; include zero-count zone-hours, document DST handling and exclude invalid zones. Target: log(1 + next-hour pickups). Features: historical lags (1, 2, 3, 24, 168 hours), calendar, rolling and neighboring demand, available weather, completed drop-offs and trip duration. No future information. Compare historical mean, linear regression, Lasso, random forest and XGBoost. Use expanding 2023 training/validation folds and hold 2024 out for final testing; report MAE, RMSE, MASE, subgroup errors and resource scaling. Compare service-specific versus cross-service features. Document target scale, inverse transform and baseline definition. Proposed OR extension: minimize repositioning cost and unmet demand with justified supply scenarios; compare operational outcomes using actual demand. Simulation/dashboard is a stretch goal.

## Collaboration
[Notion project hub](https://app.notion.com/p/42d8c088d7808187bf50d98c5acd5ff2)

Use feature branches and PRs into main; link the Notion task, request review and merge after checks pass. Project review is scheduled for December 14, 2026.
