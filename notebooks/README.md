# Neural forecasting experiments

Start with [02_gnn_final_experiments.ipynb](gnn/02_gnn_final_experiments.ipynb). Open it in Jupyter or VS Code with the project's Python environment. Leave all five `RUN_*` switches off and run the cells in order to read the saved results. This mode uses [the validation tables](../results/gnn/cv_results.csv), [the annual scores](../results/gnn/test_metrics.csv) and [GraphSAGE predictions](../results/gnn.parquet).

## Retraining

Use a working copy of the [annual panels](../data/README.md) and results. From the repository root, install the training dependencies and set the data directory before starting the notebook kernel.

```bash
python -m pip install -r requirements-gnn.txt
export TAXI_DATA_DIR="$PWD/data"
```

The default results directory is `results/gnn/`. Keep [the geographic graph](../results/gnn/taxi_geographical_graph.npz) there. If you change `GNN_ARTIFACT_DIR`, copy the graph and any saved tables you intend to read to that directory.

| Switch | Experiment |
| --- | --- |
| `RUN_CV` | Compare four architectures and four feature sets over five expanding folds |
| `RUN_FINAL_GNN` | Fit weighted GraphSAGE and export the annual log forecasts |
| `RUN_FINAL_MLPS` | Fit the standard networks with and without neighborhood features |
| `RUN_WIDE_MLP` | Fit a wider network with a parameter count close to GraphSAGE |
| `RUN_EDA` | Inspect the spatial and temporal structure of demand |

Restart the kernel and run the cells in order after changing the switches. To use new predictions for dispatch, follow the [forecast assembly instructions](../src/repositioning/README.md#rebuild-the-forecasts).

[01_gnn_exploration.ipynb](gnn/01_gnn_exploration.ipynb) records the earlier July 2023 pilot. It needs the 2023 panel and extracted TLC zone files under `TAXI_DATA_DIR/taxi_zones/`. Use a separate `GNN_ARTIFACT_DIR` for that experiment to keep its outputs apart from the final study.
