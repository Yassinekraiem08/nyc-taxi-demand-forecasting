# Section 5 (Derin)

Quantile regression (src/quantile.py) + vehicle repositioning LP, operational evaluation
and dashboard (this folder + dashboard.py).

Uses Section 2's results/predictions_test.parquet and Section 3's results/final/demand_test/.
GNN slot: save results/repositioning/extra_models/gnn.parquet (zone, hour, pred = log1p
forecast for 2024). Until then gnn_PLACEHOLDER is a copy of lasso, don't report it.

    export TAXI_PANEL_DIR=/path/to/panels   # new panel files + taxi_zones.zip
    export PANEL_DIR=$TAXI_PANEL_DIR
    python -m src.quantile validate
    python -m src.quantile test
    python -m src.repositioning.run forecasts
    python -m src.repositioning.run evaluate
    python -m src.repositioning.run plots
    streamlit run dashboard.py
