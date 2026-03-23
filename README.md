# C5 Extreme Predictor

**Champion Model:** CatBoost Augmented | **extreme_score: +0.126** | **hit_rate: 64.47%**

Production prediction system for C5 binary events (39 QVs, 5-of-39 active per event). Predicts Top-20 QVs for the next event using a CatBoost model trained on 29 augmented features (23 tabular + 6 deep-learning-derived).

## Quick Start

```bash
pip install -r requirements.txt

# Predict next event (interactive)
python scripts/run_daily_pipeline.py

# Predict specific date
python scripts/run_daily_pipeline.py --date 2026-03-23

# With confidence filter and CSV output
python scripts/run_daily_pipeline.py --date 2026-03-23 --threshold 0.75 --output today.csv
```

## Daily Workflow

### Step 1: Update Data (when new events arrive)
```bash
python scripts/update_daily_data.py
```

### Step 2: Make Prediction
```bash
python scripts/run_daily_pipeline.py
```

## Scripts

| Script | Purpose |
|---|---|
| `run_daily_pipeline.py` | Main prediction pipeline with interactive menu (PN/MD/Q) |
| `predict_next_event.py` | Standalone prediction (lighter, no drift monitor) |
| `update_daily_data.py` | Refresh upstream data (sibling pipeline + DL walk-forward) |
| `monitor_drift.py` | Rolling-window performance drift detection |

## Data Dependencies

This project reads from two sibling directories (must be co-located):

| Source | Path | Content |
|---|---|---|
| Tabular features | `../c5_LLN_AG/data/long_form.parquet` | 23 QV features per event |
| DL predictions | `exports/exp_preproc_multichannel_w28_predictions.parquet` | Phase 1 logits (500 events) |
| Raw data (single source) | `../c5_LLN_AG/data/raw/c5_Matrix_binary.csv` | Binary event matrix |

## Locked Configuration

- **Model:** CatBoost (iterations=500, depth=6, lr=0.05)
- **Retrain:** Every 25 events (walk-forward expanding window)
- **Features:** 23 tabular + 6 DL-derived = 29 total
- **Metric:** extreme_score = band_0_1 + band_4_5 - band_2_3

See [FINAL_RELEASE_DECISION.md](FINAL_RELEASE_DECISION.md) for full scorecard and robustness checks.
