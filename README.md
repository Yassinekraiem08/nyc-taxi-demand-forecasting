# Intraday Volatility Forecasting

The OverFitters | Columbia University | IEOR 4525 | Fall 2026

Forecast short-horizon realized volatility across 17 assets using minute-level trade and quote data. Compare historical volatility, Ridge, Lasso and XGBoost at 5, 15 and 30 minute horizons.

## Setup
Use Python 3.11 or newer.
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Place approved course data locally under data/raw/. Never commit raw data, derived datasets or credentials.

## Structure
- src/: reusable data, feature, model and evaluation code
- tests/: unit and leakage tests
- configs/: experiment settings
- notebooks/: exploration
- results/: local outputs

## Research protocol
Align trade, bid and ask by asset and timestamp; audit missing minutes and duplicates. Use regular trading hours in Eastern Time. Construct forward realized volatility from future squared log returns and take log(RV + epsilon). Exclude targets crossing nontrading intervals. Use chronological validation with a gap of at least the horizon; fit transforms and tune only on training data. Keep final test untouched. Compare individual and pooled models, quote ablation and cross-asset generalization.

## Collaboration
[Notion project hub](https://app.notion.com/p/42d8c088d7808187bf50d98c5acd5ff2)

Use feature branches, open PRs into main, link the Notion task and request at least one teammate review. Merge after checks pass. No direct pushes to main after initial setup. Branch protection is not configured yet. Professor discussion: December 14, 2026.

Starter scaffold only; forecasting implementation pending.
