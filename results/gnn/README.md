# GNN Experiments — NYC Taxi Demand Forecasting

## Overview

This experimental study investigates whether graph neural networks improve hourly yellow taxi demand forecasting beyond conventional feature engineering. We compare independent neural networks with graph-based architectures, exploring different spatial relationships, feature configurations and model capacities.

## Experimental design

The main study consists of 80 experiments combining:

- **Four architectures:** MLP, geographical GraphSAGE, residual correlation GraphSAGE and weighted residual correlation GraphSAGE.
- **Four feature configurations:** yellow-only and combined service features, each with and without handcrafted neighborhood aggregates.
- **Five expanding-window validation folds:** July–November 2023.

All primary models were trained for 50 epochs using a fixed random seed (42). Selected configurations were subsequently retrained on the full 2023 dataset and evaluated on the independent 2024 test set.

An additional parameter-matched MLP was evaluated to investigate the influence of model capacity.

## Results and artifacts

| File or directory | Description |
|---|---|
| `cv_results.csv` | Detailed results for all 80 primary experiments, including evaluation metrics, model settings, parameter counts and computational costs. |
| `cv_summary.csv` | Aggregated cross-validation performance across the five chronological folds. |
| `test_metrics.csv` | Final 2024 evaluation of the four selected neural models, including busy-hour error analysis. |
| `test_gnn_log_metrics.csv` | Additional evaluation of the selected GNN in log-transformed demand space. |
| `taxi_geographical_graph.npz` | Geographical adjacency matrix and corresponding taxi zone identifiers. |
| `figures/` | Visualizations of cross-validation performance and temporal variability. |
| `learning_curves/` | Training and validation loss histories. |
| `exploratory/` | Preliminary architecture comparisons and additional capacity-control experiments. |

## Main findings

- Weighted residual GraphSAGE achieves the best cross-validation performance, with a mean MAE of 2.688 and an average improvement of 12.67% over the corresponding standard MLP.
- The effectiveness of graph aggregation depends strongly on the availability of cross-service information and handcrafted neighborhood features.
- The GNN's advantage diminishes on the 2024 test set, where a parameter-matched MLP achieves lower forecasting errors.
- The results do not establish a consistent predictive advantage of graph-based architectures over similarly sized independent neural networks.

## Reproducibility and limitations

The experimental methodology and model implementations are available in `notebooks/gnn/`.

The primary cross-validation grid is complete. Additional wider MLP validation experiments are retained separately because their experimental grid is incomplete.

Experiments use a single random seed, and computational timings obtained on different hardware should not be compared directly. Unavailable timing measurements are left blank.

All reported primary forecasting metrics are computed in the original demand space, with MASE measured relative to the weekly seasonal baseline.