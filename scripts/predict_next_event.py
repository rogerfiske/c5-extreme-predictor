"""Production prediction: CatBoost augmented champion (final locked version).

Features:
- --output CSV flag for batch use
- Confidence score = average of top-5 predicted probabilities
- --threshold for selective prediction (default 0.0, optional)
- Simple interactive menu when run with no arguments ('PN' = Predict Next)

Usage:
    python scripts/predict_next_event.py                    # interactive menu
    python scripts/predict_next_event.py --date 2026-03-16
    python scripts/predict_next_event.py --date 2026-03-16 --output today.csv --threshold 0.75
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

# ── Paths (locked) ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIBLING_ROOT = PROJECT_ROOT.parent / "c5_LLN_AG"
DL_PREDICTIONS = PROJECT_ROOT / "exports" / "exp_preproc_multichannel_w28_predictions.parquet"
SIBLING_LONGFORM = SIBLING_ROOT / "data" / "long_form.parquet"

# ── Locked features & model ──────────────────────────────────────────────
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


def load_merged_data():
    """Load and merge DL predictions with sibling tabular features."""
    dl = pd.read_parquet(DL_PREDICTIONS)
    dl["date"] = pd.to_datetime(dl["date"]).dt.normalize()

    lf = pd.read_parquet(SIBLING_LONGFORM)
    lf["date"] = pd.to_datetime(lf["date"]).dt.normalize()

    overlap_dates = sorted(set(dl.date.unique()) & set(lf.date.unique()))

    # Reshape DL predictions to long-form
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

    # Clean inf values
    merged[AUG_FEATURES] = merged[AUG_FEATURES].replace([np.inf, -np.inf], np.nan)

    return merged, sorted(merged.date.unique())


def main():
    parser = argparse.ArgumentParser(description="Predict Top-20 for next event")
    parser.add_argument("--date", type=str, default=None,
                        help="Target date (YYYY-MM-DD). Default: interactive menu.")
    parser.add_argument("--output", type=str, default=None,
                        help="Save Top-20 to CSV file")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="Min confidence to show prediction (default 0.0)")
    args = parser.parse_args()

    if not args.date:
        # Interactive menu mode
        print("\n=== C5 Extreme Predictor - Production Menu ===")
        print("PN = Predict Next (latest event)")
        print("Q  = Quit")
        choice = input("\nCommand: ").strip().upper()
        if choice == "PN":
            args.date = None  # use latest
        else:
            print("Goodbye.")
            return 0

    print("=" * 60)
    print("PRODUCTION PREDICTION: CatBoost Augmented Champion")
    print("=" * 60)

    merged, event_dates = load_merged_data()
    print(f"Loaded {len(event_dates)} events, {len(merged)} rows")

    if args.date:
        target_date = pd.Timestamp(args.date).normalize()
    else:
        target_date = event_dates[-1]

    print(f"Target event date: {target_date.date()}")

    # Train on all events BEFORE target date
    train_dates = [d for d in event_dates if d < target_date]
    if len(train_dates) < 25:
        print(f"ERROR: Only {len(train_dates)} training events available (need >= 25)")
        return 1

    train_data = merged[merged.date.isin(train_dates)]
    X_train = train_data[AUG_FEATURES].values
    y_train = train_data["target"].values

    print(f"Training on {len(train_dates)} events ({len(train_data)} rows)...")
    model = CatBoostClassifier(**CATBOOST_PARAMS)
    model.fit(X_train, y_train)

    # Predict for target event
    target_data = merged[merged.date == target_date].sort_values("qv_id")
    if len(target_data) == 0:
        print(f"ERROR: No data found for date {target_date.date()}")
        return 1

    X_target = target_data[AUG_FEATURES].values
    scores = model.predict_proba(X_target)[:, 1]

    # Build results
    qv_ids = target_data["qv_id"].values
    targets = target_data["target"].values
    ranked_idx = np.argsort(scores)[::-1]

    # Confidence score = avg of top-5 probabilities
    top5_probs = np.sort(scores)[::-1][:5]
    confidence = float(top5_probs.mean())

    # Threshold check
    if confidence < args.threshold:
        print(f"\nConfidence: {confidence:.4f} (avg top-5 probs)")
        print(f"WARNING: Confidence {confidence:.4f} below threshold {args.threshold}. Skipping output.")
        return 0

    print(f"\n{'='*60}")
    print(f"TOP-20 PREDICTION for {target_date.date()}")
    print(f"{'='*60}")
    print(f"{'Rank':<6} {'#':<6} {'Score':>8} {'Actual':>8}")
    print("-" * 32)

    top20_nums = []
    for rank, idx in enumerate(ranked_idx[:20], 1):
        num = qv_ids[idx].replace("QV_", "")
        sc = scores[idx]
        actual = "HIT" if targets[idx] == 1 else "-"
        print(f"{rank:<6} {num:<6} {sc:>8.4f} {actual:>8}")
        top20_nums.append(num)

    # Compute miss count if actuals are available
    hits = sum(targets[ranked_idx[i]] for i in range(20))
    misses = 5 - int(hits)
    print(f"\nHits: {int(hits)}/5  |  Misses: {misses}  |  Hit rate: {hits/5*100:.0f}%")
    print(f"Confidence: {confidence:.4f} (avg top-5 probs)")

    print(f"\nTop-20_Ranked: {', '.join(top20_nums)}")
    sequenced = sorted(top20_nums, key=lambda x: int(x))
    print(f"Top-20_sequenced: {','.join(sequenced)}")

    # Save CSV if requested
    if args.output:
        result_df = pd.DataFrame({
            "rank": range(1, 21),
            "QV": qv_ids[ranked_idx[:20]],
            "score": scores[ranked_idx[:20]],
        })
        result_df.to_csv(args.output, index=False)
        print(f"Saved to {args.output}")

    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
