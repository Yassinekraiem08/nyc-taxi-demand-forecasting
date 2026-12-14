# Poisson regression for next-hour yellow taxi pickups

Stephen Igbinosa fit a Poisson model with a log link to observed counts. For scoring, he compared three forecasts on the log scale. The first takes the log of one plus the Poisson mean, the second estimates the expected log of one plus the count, and the third takes the log of one plus the Poisson median.

The [45 validation rows](poisson_cv.csv) cover July through November 2023. Each training window starts in January and ends before the validation month. The yellow-only model compared L2 penalties of 0.0001 and 0.01. The model using all services reused the selected penalty of 0.0001. The median minimized average relative log MAE for both feature sets.

| Demand history | Mean validation ratio | 2024 log MAE | 2024 log RMSE | 2024 relative log MAE |
| --- | ---: | ---: | ---: | ---: |
| Yellow only | 0.70331 | 0.21935 | 0.40995 | 0.76832 |
| All services | 0.69871 | 0.21744 | 0.40755 | 0.76162 |

[Annual scores](poisson_results.csv) · [Execution log and borough errors](poisson_log.txt) · [Source](../../poisson.py)

The CSV field `MASE` divides each log MAE by the log MAE of the same zone and hour one week earlier over the evaluation period. The all-services model reduced log MAE by 23.84% against that baseline and 0.87% against yellow-only. Green taxi, high-volume for-hire and total histories entered together, so this experiment cannot isolate a single service's effect.

The script keeps the two daylight-saving hours that the main comparison excludes. It does not export zone-level predictions or pickup-scale errors. The 11-model ranking and fleet simulation therefore remain separate.

## Reproduce the run

From the repository root, activate the [project environment](../../README.md#run-the-dashboard) and set `TAXI_PANEL_DIR` to the absolute path of the [two corrected panels](../../data/README.md). Run in a new directory so the saved results stay intact.

```bash
work=$(mktemp -d)
mkdir -p "$work/data/output"
ln -s "$TAXI_PANEL_DIR/panel_2023-01_2023-12.parquet" "$work/data/output/"
ln -s "$TAXI_PANEL_DIR/panel_2024-01_2024-12.parquet" "$work/data/output/"
script="$PWD/poisson.py"
(cd "$work" && python "$script" > poisson_log.txt)
```

The two CSVs are written to `$work/data/output/`. Wall times and memory depend on hardware. To check the saved results without refitting, run `python -m pytest -q tests/test_poisson.py` from the repository root.
