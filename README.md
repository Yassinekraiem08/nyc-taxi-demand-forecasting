# NYC taxi demand forecasting and vehicle repositioning

Columbia University · IEOR 4525 · The OverFitters · December 2026

[Final report (PDF)](https://nyc-taxi-jet.vercel.app/NYC-Taxi-Forecasting.pdf) · [Interactive results and simulator](https://nyc-taxi-jet.vercel.app/)

At 8 a.m., how many yellow taxi pickups should we expect in each of New York City's 263 taxi zones by 9 a.m.? If we move empty cars based on that forecast, how many more rides can we serve, and how far do the cars have to travel?

## Forecast accuracy

We trained on 2023 trip records and tested on 2,309,666 zone-hours in 2024. **XGBoost missed by 2.736 pickups per zone-hour on average**, 37.0% less than repeating the same hour from the previous week. Its largest errors came when demand surged. During busy hours it underestimated pickups by 2.254 per zone on average.

| Selected forecasts | Mean absolute error in pickups | Full results |
| --- | ---: | --- |
| XGBoost | 2.736 | [Tree models and baselines](results/final/comparison.csv) |
| Quantile XGBoost, median | 2.927 | [Quantiles and interval coverage](results/quantile/test_metrics.csv) |
| Wide multilayer perceptron | 2.929 | [Neural models](results/gnn/test_metrics.csv) |
| Random forest | 2.984 | [Tree models and baselines](results/final/comparison.csv) |
| Weighted GraphSAGE | 3.002 | [Neural models](results/gnn/test_metrics.csv) |
| Same hour last week | 4.344 | [Weekly baseline](results/final/comparison.csv) |

Page 6 of the report compares 11 forecasts on the same zone-hours. The quantile model's median had the lowest reported log MAE in that table.

### A separate Poisson comparison

Stephen fit [Poisson regression](poisson.py) to pickup counts and scored the predicted median on the log scale. With yellow taxi history, the 2024 log MAE was 0.21935. Adding green, high-volume for-hire and total demand reduced it to 0.21744. That is 0.87% below yellow-only and 23.84% below the weekly baseline. [The Poisson results](results/poisson/README.md) use a different daylight-saving rule and contain no pickup-scale scores, so we report them separately.

## What changed when we moved cars?

In [four simulated weeks](results/repositioning/ops_summary.csv), cars that stayed in their zones could serve 74.55% of recorded pickups. Under the same supply assumptions, XGBoost served 82.62% and GraphSAGE served 82.91%. GraphSAGE covered about 8,661 more rides than XGBoost but added 87,211 empty miles. At a penalty of five miles per missed ride, XGBoost cost less.

We used the previous hour's drop-offs as a proxy for available cars and reset supply each hour. The trip records capture completed pickups, so the simulation cannot measure requests that never became trips.

## Run the dashboard

The saved forecasts are included. Use Python 3.11 and run these commands from the repository root. On macOS, if XGBoost cannot load `libomp.dylib`, install [OpenMP](https://formulae.brew.sh/formula/libomp) with `brew install libomp`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Download [taxi_zones.zip](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip) from the NYC Taxi and Limousine Commission and save it, still zipped, in `data/`. The dashboard uses that file for its map and distances. Without it, the dashboard falls back to borough estimates and the costs can differ from the report.

```bash
export PANEL_DIR="$PWD/data"
python -m streamlit run dashboard.py
```

To check the main comparison, select the five-mile penalty and normal supply. The [dispatch notes](src/repositioning/README.md) explain the scenarios and how to rerun them.

## Reproduce the analysis

The [results guide](results/README.md) identifies the saved tables, prediction units and join keys. The tests and saved-results view of the [neural notebook](notebooks/gnn/02_gnn_final_experiments.ipynb) run without the annual training panels. One integration test skips when those panels are absent.

For retraining, follow the [data and setup instructions](data/README.md). We used five expanding validation windows from July through November 2023. The annual test kept the fitted models fixed and updated lagged features as each new hour became available. We excluded the skipped and repeated New York daylight-saving hours from the 11-model comparison.

| Team member | Work | Code and analysis |
| --- | --- | --- |
| Stephen Igbinosa | Built the hourly panels and evaluated Poisson regression | [Panel checks](docs/audits/) and [Poisson results](results/poisson/README.md) |
| Yaser Albaker | Engineered features and compared historical, linear and Lasso forecasts | [Models](src/models.py) and [evaluation](src/run.py) |
| Yassine Kraiem | Tuned the tree models, compared services and combined results across models | [Validation](docs/section3-study.md) and [annual test](docs/section3-final.md) |
| Jeanne MacGregor | Compared graph-based forecasts with three multilayer perceptrons | [Neural experiments](notebooks/README.md) |
| Derin Ercelebi | Estimated demand quantiles and built the dispatch model, simulator and dashboard | [Quantile regression](src/quantile.py) and [vehicle repositioning](src/repositioning/README.md) |
