"""Daily production pipeline: single entry point for C5 Extreme Predictor.

Orchestrates the full workflow:
  1. Verify sibling tabular features are current (long_form.parquet)
  2. Verify DL logits are current (predictions.parquet)
  3. Merge tabular + DL features
  4. Train CatBoost champion on all data before target date
  5. Predict Top-20 with confidence score
  6. Optionally run drift monitor
  7. Print clean summary

Usage:
    python scripts/run_daily_pipeline.py                          # interactive menu
    python scripts/run_daily_pipeline.py --date 2026-03-16
    python scripts/run_daily_pipeline.py --date 2026-03-16 --output today.csv --threshold 0.75
    python scripts/run_daily_pipeline.py --date 2026-03-16 --monitor
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

# ── Paths (locked) ───────────────────────────────────────────────────────
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
SIBLING_ROOT = PROJECT_ROOT.parent / "c5_LLN_AG"
DL_PREDICTIONS = PROJECT_ROOT / "exports" / "exp_preproc_multichannel_w28_predictions.parquet"
SIBLING_LONGFORM = SIBLING_ROOT / "data" / "long_form.parquet"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ── Locked features & model (do not change) ──────────────────────────────
TABULAR_FEATURES = [
    "CF", "CF_left", "CF_right", "skip", "CF_neigh_sum", "rank",
    "zone", "lln_bound", "recency_p",
    "cf_rmean5", "cf_rmean10", "cf_momentum",
    "skip_mean_hist", "skip_kurtosis", "neighbor_corr5",
    "top5_cf_sum", "cf_std", "max_skip", "due_count",
    "zone0_cf_mean", "zone1_cf_mean", "zone_cf_gap", "mean_lln_bound",
]

DL_FEATURES = ["dl_logit", "dl_prob", "dl_rank", "dl_in_top20", "dl_miss_count", "dl_band"]
AUG_FEATURES = TABULAR_FEATURES + DL_FEATURES

CATBOOST_PARAMS = dict(iterations=500, learning_rate=0.05, depth=6, verbose=0)


# ── Step 1 & 2: Verify data freshness ────────────────────────────────────
def check_data_sources():
    """Verify both data sources exist and report their freshness."""
    issues = []

    # Sibling long_form
    if SIBLING_LONGFORM.exists():
        lf = pd.read_parquet(SIBLING_LONGFORM)
        lf["date"] = pd.to_datetime(lf["date"]).dt.normalize()
        lf_latest = lf["date"].max()
        lf_events = lf["date"].nunique()
        print(f"  [OK] Sibling long_form: {lf_events} events, latest = {lf_latest.date()}")
    else:
        issues.append(f"MISSING: {SIBLING_LONGFORM}")
        print(f"  [FAIL] Sibling long_form NOT FOUND at {SIBLING_LONGFORM}")

    # DL predictions
    if DL_PREDICTIONS.exists():
        dl = pd.read_parquet(DL_PREDICTIONS)
        dl["date"] = pd.to_datetime(dl["date"]).dt.normalize()
        dl_latest = dl["date"].max()
        dl_events = len(dl)
        print(f"  [OK] DL predictions:    {dl_events} events, latest = {dl_latest.date()}")
    else:
        issues.append(f"MISSING: {DL_PREDICTIONS}")
        print(f"  [FAIL] DL predictions NOT FOUND at {DL_PREDICTIONS}")

    return issues


# ── Step 3: Merge data ────────────────────────────────────────────────────
def load_merged_data():
    """Load and merge DL predictions with sibling tabular features."""
    dl = pd.read_parquet(DL_PREDICTIONS)
    dl["date"] = pd.to_datetime(dl["date"]).dt.normalize()

    lf = pd.read_parquet(SIBLING_LONGFORM)
    lf["date"] = pd.to_datetime(lf["date"]).dt.normalize()

    overlap_dates = sorted(set(dl.date.unique()) & set(lf.date.unique()))

    # Reshape DL predictions to long-form: (date, qv_id) -> features
    dl_long_rows = []
    for _, row in dl.iterrows():
        dt = row["date"]
        miss_count = row["miss_count"]
        band = {"band_0_1": 0, "band_2_3": 1, "band_4_5": 2}.get(row["band_label"], 1)
        logits = np.array([row[f"logit_QV_{j}"] for j in range(1, 40)])
        ranks = np.argsort(np.argsort(-logits)) + 1
        probs = 1.0 / (1.0 + np.exp(-logits))
        top20 = (ranks <= 20).astype(float)
        for j in range(39):
            dl_long_rows.append({
                "date": dt, "qv_id": f"QV_{j+1}",
                "dl_logit": logits[j], "dl_prob": probs[j],
                "dl_rank": ranks[j], "dl_in_top20": top20[j],
                "dl_miss_count": miss_count, "dl_band": band,
            })
    dl_long = pd.DataFrame(dl_long_rows)

    lf_overlap = lf[lf.date.isin(overlap_dates)].copy()
    merged = lf_overlap.merge(dl_long, on=["date", "qv_id"], how="inner")

    # Clean inf values (sibling skip_kurtosis can have inf)
    merged[AUG_FEATURES] = merged[AUG_FEATURES].replace([np.inf, -np.inf], np.nan)

    return merged, sorted(merged.date.unique())


# ── Step 4 & 5: Train and predict ────────────────────────────────────────
def train_and_predict(merged, event_dates, target_date):
    """Train CatBoost on all events before target_date, predict Top-20.

    Returns (scores, qv_ids, targets, confidence) or None on error.
    """
    train_dates = [d for d in event_dates if d < target_date]
    if len(train_dates) < 25:
        print(f"  ERROR: Only {len(train_dates)} training events (need >= 25)")
        return None

    train_data = merged[merged.date.isin(train_dates)]
    X_train = train_data[AUG_FEATURES].values
    y_train = train_data["target"].values

    print(f"  Training CatBoost on {len(train_dates)} events ({len(train_data)} rows)...")
    model = CatBoostClassifier(**CATBOOST_PARAMS)
    model.fit(X_train, y_train)

    target_data = merged[merged.date == target_date].sort_values("qv_id")
    if len(target_data) == 0:
        print(f"  ERROR: No data for {target_date.date()}")
        return None

    X_target = target_data[AUG_FEATURES].values
    scores = model.predict_proba(X_target)[:, 1]
    qv_ids = target_data["qv_id"].values
    targets = target_data["target"].values

    # Confidence = avg of top-5 predicted probabilities
    top5_probs = np.sort(scores)[::-1][:5]
    confidence = float(top5_probs.mean())

    return scores, qv_ids, targets, confidence


# ── Step 6: Run drift monitor ─────────────────────────────────────────────
def run_drift_monitor():
    """Run monitor_drift.py as a subprocess."""
    monitor_script = SCRIPTS_DIR / "monitor_drift.py"
    if not monitor_script.exists():
        print("  [SKIP] monitor_drift.py not found")
        return
    print("\n  Running drift monitor...")
    result = subprocess.run(
        [sys.executable, str(monitor_script), "--window", "100", "--alert-threshold", "0.05"],
        cwd=str(SCRIPTS_DIR),
    )
    if result.returncode != 0:
        print("  [WARN] Drift monitor exited with non-zero status")


# ── Interactive menu ──────────────────────────────────────────────────────
def interactive_menu():
    """Show interactive menu when no arguments are provided."""
    print()
    print("=" * 50)
    print("  C5 EXTREME PREDICTOR — Daily Pipeline")
    print("=" * 50)
    print()
    print("  PN  = Predict Next (latest event)")
    print("  MD  = Monitor Drift (rolling 100-event check)")
    print("  Q   = Quit")
    print()
    choice = input("  Command: ").strip().upper()
    return choice


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="C5 Extreme Predictor — Daily Production Pipeline")
    parser.add_argument("--date", type=str, default=None,
                        help="Target date YYYY-MM-DD (default: latest event)")
    parser.add_argument("--output", type=str, default=None,
                        help="Save Top-20 to CSV file")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Min confidence to show prediction (default: 0.0)")
    parser.add_argument("--monitor", action="store_true",
                        help="Run drift monitor after prediction")
    args = parser.parse_args()

    # Interactive mode if no date provided
    run_monitor_only = False
    if not args.date:
        choice = interactive_menu()
        if choice == "PN":
            args.date = None  # will use latest
        elif choice == "MD":
            run_monitor_only = True
        else:
            print("  Goodbye.")
            return 0

    if run_monitor_only:
        run_drift_monitor()
        return 0

    # ── Pipeline execution ────────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  DAILY PIPELINE: CatBoost Augmented Champion")
    print(f"  Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    # Step 1 & 2: Check data sources
    print("\n[Step 1/5] Checking data sources...")
    issues = check_data_sources()
    if issues:
        for issue in issues:
            print(f"  FATAL: {issue}")
        print("\n  Pipeline cannot continue. Update data sources and retry.")
        return 1

    # Step 3: Merge data
    print("\n[Step 2/5] Loading and merging augmented features...")
    merged, event_dates = load_merged_data()
    print(f"  Merged: {len(event_dates)} events, {len(merged)} rows, "
          f"{len(AUG_FEATURES)} features (23 tab + 6 DL)")

    # Resolve target date
    if args.date:
        target_date = pd.Timestamp(args.date).normalize()
    else:
        target_date = event_dates[-1]
    print(f"  Target: {target_date.date()}")

    # Step 4: Train and predict
    print(f"\n[Step 3/5] Training and predicting...")
    result = train_and_predict(merged, event_dates, target_date)
    if result is None:
        return 1
    scores, qv_ids, targets, confidence = result

    # Step 5: Display results
    print(f"\n[Step 4/5] Results")

    # Threshold check
    if confidence < args.threshold:
        print(f"\n  Confidence: {confidence:.4f} (avg top-5 probs)")
        print(f"  WARNING: Below threshold {args.threshold}. Prediction suppressed.")
        return 0

    ranked_idx = np.argsort(scores)[::-1]

    print(f"\n  {'='*55}")
    print(f"  TOP-20 PREDICTION for {target_date.date()}")
    print(f"  {'='*55}")
    print(f"  {'Rank':<6} {'#':<6} {'Score':>8} {'Actual':>8}")
    print(f"  {'-'*32}")

    top20_nums = []
    for rank, idx in enumerate(ranked_idx[:20], 1):
        num = qv_ids[idx].replace("QV_", "")
        sc = scores[idx]
        actual = "HIT" if targets[idx] == 1 else "-"
        print(f"  {rank:<6} {num:<6} {sc:>8.4f} {actual:>8}")
        top20_nums.append(num)

    hits = sum(targets[ranked_idx[i]] for i in range(20))
    misses = 5 - int(hits)

    print(f"\n  Hits: {int(hits)}/5  |  Misses: {misses}  |  Hit rate: {hits/5*100:.0f}%")
    print(f"  Confidence: {confidence:.4f} (avg top-5 probs)")
    print(f"\n  Top-20_Ranked: {', '.join(top20_nums)}")
    sequenced = sorted(top20_nums, key=lambda x: int(x))
    print(f"  Top-20_sequenced: {','.join(sequenced)}")

    # Save CSV if requested
    if args.output:
        result_df = pd.DataFrame({
            "rank": range(1, 21),
            "QV": qv_ids[ranked_idx[:20]],
            "score": scores[ranked_idx[:20]],
        })
        result_df.to_csv(args.output, index=False)
        print(f"\n  CSV saved: {args.output}")

    # Step 6: Drift monitor (if requested)
    if args.monitor:
        print(f"\n[Step 5/5] Drift monitor")
        run_drift_monitor()
    else:
        print(f"\n[Step 5/5] Drift monitor skipped (use --monitor to enable)")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Date: {target_date.date()}  |  Hits: {int(hits)}/5  |  "
          f"Confidence: {confidence:.4f}")
    print(f"{'='*65}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
