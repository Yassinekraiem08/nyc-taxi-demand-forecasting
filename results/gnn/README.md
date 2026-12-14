# Do connections between zones improve the forecast?

We compared a multilayer perceptron (MLP) that processes zones independently with three GraphSAGE variants. One graph connected geographic neighbors. The other two linked zones where demand moved together after removing the usual pattern for that weekday and hour. We used residual correlations as edge weights in the weighted graph.

## Validation and test results

Each of the 16 combinations of architecture and feature set ran on five expanding monthly folds from July through November 2023. We used seed 42 and 50 epochs for the main grid. [The 80 individual fits](cv_results.csv) and [their averages](cv_summary.csv) include both yellow-only and combined histories, with and without hand-built neighborhood features.

Weighted GraphSAGE had the lowest validation MAE, **2.688 pickups**, using combined histories without hand-built neighbor features. The standard MLP with the same inputs averaged 3.096.

The [2024 test](test_metrics.csv) gave a different picture. GraphSAGE scored 3.002 and the standard MLP scored 3.030. A wider MLP with a similar parameter count to GraphSAGE scored 2.929. The graph improved on the smaller network, but the wider network had the lowest test error of the four neural models.

The wider MLP's [partial validation runs](exploratory/) are separate from the 80-fit grid. We used one seed, and training times came from different hardware. Blank timing cells mean the measurement was unavailable.

## Files

- [Final notebook](../../notebooks/gnn/02_gnn_final_experiments.ipynb) and [run instructions](../../notebooks/README.md)
- [Annual GraphSAGE predictions](../gnn.parquet) and [log-scale metrics](test_gnn_log_metrics.csv)
- [Geographic graph](taxi_geographical_graph.npz), [learning curves](learning_curves/) and [figures](figures/)
