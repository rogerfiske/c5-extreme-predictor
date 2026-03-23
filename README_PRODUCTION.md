# PRODUCTION README — c5_LLN_AG_extreme_dl

**Champion Model:** CatBoost Augmented (Epic 10)  
**extreme_score:** +0.126 | **hit_rate:** 64.47% | **band_0_1:** 47.3%  
**Locked retrain interval:** Every 25 events

This is the final production system. All research is complete.

---

## Single Source of Truth

All raw data lives in **one location only**:

**`c5_LLN_AG/data/raw/c5_Matrix_binary.csv`**

(The duplicate copy in this project was deleted.)

---

## Daily Production Workflow (Two Commands)

### Step 1: Update Data (run when new events arrive)

```bash
python scripts/update_daily_data.py
This automatically:

Refreshes sibling tabular features (long_form.parquet)
Runs DL walk-forward (Phase 1 model) for new events
Updates DL predictions parquet
Runs drift monitor

Step 2: Make Prediction
Bash
python scripts/run_daily_pipeline.py

Or with options Selective Prediction (Recommended):
Bash
python scripts/run_daily_pipeline.py --date 2026-03-23 --threshold 0.75 --output today.csv
Only shows predictions when average top-5 probability ≥ 0.75.

------------------------