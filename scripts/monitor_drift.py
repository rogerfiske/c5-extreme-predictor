"""Production drift monitor for CatBoost augmented champion.

Runs the full CatBoost walk-forward on the overlap window, then computes
rolling metrics over a sliding window to detect performance drift.

Alerts if extreme_score on the most recent window drops below a threshold.

Usage:
    python scripts/monitor_drift.py                     # default: window=100, threshold=0.05
    python scripts/monitor_drift.py --window 50
    python scripts/monitor_drift.py --window 100 --alert-threshold 0.0
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from tqdm import tqdm

# ── Paths (locked) ───────────────────────────────────────────────────────
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
SIBLING_ROOT = PROJECT_ROOT.parent / "c5_LLN_AG"
DL_PREDICTIONS = PROJECT_ROOT / "exports" / "exp_preproc_multichannel_w28_predictions.parquet"
SIBLING_LONGFORM = SIBLING_ROOT / "data" / "long_form.parquet"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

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
WARMUP_EVENTS = 100
RETRAIN_INTERVAL = 25


# ── Data loading (self-contained, no external imports) ────────────────────
def load_and_merge():
    """Load DL predictions + sibling tabular features, merge by date."""
    print("Loading DL predictions...")
    dl = pd.read_parquet(DL_PREDICTIONS)
    dl["date"] = pd.to_datetime(dl["date"]).dt.normalize()
    print(f"  DL predictions: {len(dl)} events, dates {dl.date.min().date()}..{dl.date.max().date()}")

    print("Loading sibling long_form...")
    lf = pd.read_parquet(SIBLING_LONGFORM)
    lf["date"] = pd.to_datetime(lf["date"]).dt.normalize()
    print(f"  Sibling long_form: {len(lf)} rows, {lf.date.nunique()} events")

    overlap_dates = sorted(set(dl.date.unique()) & set(lf.date.unique()))
    print(f"  Overlapping events: {len(overlap_dates)}")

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
    print(f"  DL long-form: {len(dl_long)} rows")

    lf_overlap = lf[lf.date.isin(overlap_dates)].copy()
    merged = lf_overlap.merge(dl_long, on=["date", "qv_id"], how="inner")
    print(f"  Merged: {len(merged)} rows, {merged.date.nunique()} events")

    # Clean inf values
    inf_mask = np.isinf(merged[AUG_FEATURES].values).any(axis=1)
    n_inf = inf_mask.sum()
    if n_inf > 0:
        print(f"  Replacing inf values in {n_inf} rows with NaN")
        merged[AUG_FEATURES] = merged[AUG_FEATURES].replace([np.inf, -np.inf], np.nan)

    event_dates = sorted(merged.date.unique())
    return merged, event_dates


# ── Metrics ──────────────────────────────────────────────────────────────
def compute_event_metrics(event_logits, event_targets, k=20):
    """Compute hit rate and miss count for one event."""
    top_k = np.argsort(event_logits)[::-1][:k]
    predicted = np.zeros(39)
    predicted[top_k] = 1.0
    hits = (predicted * event_targets).sum()
    miss = int(event_targets.sum() - hits)
    return {"hits": hits, "miss": miss, "hr": hits / 5.0}


def compute_all_metrics(all_misses):
    """Compute band distribution and extreme score from miss counts."""
    n = len(all_misses)
    b01 = sum(1 for m in all_misses if m <= 1) / n
    b23 = sum(1 for m in all_misses if m in (2, 3)) / n
    b45 = sum(1 for m in all_misses if m >= 4) / n
    extreme = b01 + b45 - b23
    hr = sum(5 - m for m in all_misses) / (5 * n)
    return {
        "hit_rate": round(hr, 4),
        "band_0_1": round(b01, 4),
        "band_2_3": round(b23, 4),
        "band_4_5": round(b45, 4),
        "extreme_score": round(extreme, 4),
        "num_events": n,
        "mean_miss": round(np.mean(all_misses), 2),
    }


# ── Walk-forward to collect per-event miss counts ─────────────────────────
def collect_event_misses(merged, event_dates):
    """Run CatBoost walk-forward and return (dates, miss_counts) for each
    evaluated event (after warmup)."""
    n_events = len(event_dates)
    eval_dates = []
    all_misses = []
    steps_since_retrain = RETRAIN_INTERVAL
    model = None

    for i in tqdm(range(WARMUP_EVENTS, n_events), desc="  Walk-forward"):
        if steps_since_retrain >= RETRAIN_INTERVAL:
            train_data = merged[merged.date.isin(event_dates[:i])]
            model = CatBoostClassifier(**CATBOOST_PARAMS)
            model.fit(train_data[AUG_FEATURES].values,
                      train_data["target"].values)
            steps_since_retrain = 0

        evt = merged[merged.date == event_dates[i]].sort_values("qv_id")
        scores = model.predict_proba(evt[AUG_FEATURES].values)[:, 1]
        m = compute_event_metrics(scores, evt["target"].values, k=20)
        eval_dates.append(event_dates[i])
        all_misses.append(m["miss"])
        steps_since_retrain += 1

    return eval_dates, all_misses


# ── Rolling window metrics ────────────────────────────────────────────────
def compute_rolling(misses, window):
    """Compute rolling metrics over a sliding window."""
    results = []
    for end in range(window, len(misses) + 1):
        chunk = misses[end - window:end]
        m = compute_all_metrics(chunk)
        m["end_index"] = end - 1
        results.append(m)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Monitor CatBoost augmented champion for performance drift")
    parser.add_argument("--window", type=int, default=100,
                        help="Rolling window size in events (default: 100)")
    parser.add_argument("--alert-threshold", type=float, default=0.05,
                        help="Alert if latest window extreme_score drops below this (default: 0.05)")
    args = parser.parse_args()

    print("=" * 70)
    print("DRIFT MONITOR: CatBoost Augmented Champion")
    print(f"Rolling window: {args.window} events  |  Alert threshold: {args.alert_threshold:+.3f}")
    print("=" * 70)

    # Load data and run walk-forward
    merged, event_dates = load_and_merge()
    n_eval = len(event_dates) - WARMUP_EVENTS
    print(f"\nRunning walk-forward: {WARMUP_EVENTS} warmup + {n_eval} eval events\n")

    eval_dates, misses = collect_event_misses(merged, event_dates)

    if len(misses) < args.window:
        print(f"\nERROR: Only {len(misses)} evaluated events, need at least {args.window} for rolling window.")
        return 1

    # Compute rolling metrics
    rolling = compute_rolling(misses, args.window)

    # ── Print rolling summary table ───────────────────────────────────────
    print(f"\n{'='*85}")
    print(f"ROLLING {args.window}-EVENT METRICS (sampled every {max(1, len(rolling)//10)} steps)")
    print(f"{'='*85}")
    print(f"{'Window End':<14} {'Date':<14} {'extreme':>8} {'hr':>8} {'b01':>8} {'b23':>8} {'b45':>8}")
    print("-" * 85)

    step = max(1, len(rolling) // 10)
    sample_indices = list(range(0, len(rolling), step))
    if (len(rolling) - 1) not in sample_indices:
        sample_indices.append(len(rolling) - 1)

    for idx in sample_indices:
        r = rolling[idx]
        end_i = r["end_index"]
        dt = eval_dates[end_i]
        date_str = str(dt.date()) if hasattr(dt, "date") else str(dt)[:10]
        print(f"  event {end_i:<6} {date_str:<14} {r['extreme_score']:>+8.3f} "
              f"{r['hit_rate']:>8.4f} {r['band_0_1']:>8.3f} {r['band_2_3']:>8.3f} "
              f"{r['band_4_5']:>8.3f}")

    print("=" * 85)

    # ── Latest window summary ─────────────────────────────────────────────
    latest = rolling[-1]
    latest_date = eval_dates[latest["end_index"]]
    date_str = str(latest_date.date()) if hasattr(latest_date, "date") else str(latest_date)[:10]

    print(f"\nLATEST {args.window}-EVENT WINDOW (ending {date_str}):")
    print(f"  extreme_score: {latest['extreme_score']:+.4f}")
    print(f"  hit_rate:      {latest['hit_rate']:.4f}")
    print(f"  band_0_1:      {latest['band_0_1']:.4f}")
    print(f"  band_2_3:      {latest['band_2_3']:.4f}")
    print(f"  band_4_5:      {latest['band_4_5']:.4f}")
    print(f"  mean_miss:     {latest['mean_miss']:.2f}")

    # ── Alert check ───────────────────────────────────────────────────────
    alert_fired = False
    if latest["extreme_score"] < args.alert_threshold:
        alert_fired = True
        print(f"\n  *** WARNING: extreme_score {latest['extreme_score']:+.4f} "
              f"is BELOW alert threshold {args.alert_threshold:+.3f} ***")
    else:
        print(f"\n  OK: extreme_score {latest['extreme_score']:+.4f} "
              f">= threshold {args.alert_threshold:+.3f}")

    # ── Overall summary ───────────────────────────────────────────────────
    overall = compute_all_metrics(misses)
    print(f"\nOVERALL ({len(misses)} events):")
    print(f"  extreme_score: {overall['extreme_score']:+.4f}")
    print(f"  hit_rate:      {overall['hit_rate']:.4f}")

    # ── Save log ──────────────────────────────────────────────────────────
    monitor_dir = ARTIFACTS_DIR / "monitoring"
    monitor_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    log_path = monitor_dir / f"rolling_drift_report_{today}.txt"

    with open(log_path, "w") as f:
        f.write(f"Drift Monitor Report — {today}\n")
        f.write(f"Rolling window: {args.window} events\n")
        f.write(f"Alert threshold: {args.alert_threshold:+.3f}\n")
        f.write(f"Evaluated events: {len(misses)}\n\n")

        f.write(f"LATEST {args.window}-EVENT WINDOW (ending {date_str}):\n")
        for k in ["extreme_score", "hit_rate", "band_0_1", "band_2_3", "band_4_5", "mean_miss"]:
            f.write(f"  {k}: {latest[k]}\n")

        if alert_fired:
            f.write(f"\n*** ALERT: extreme_score below {args.alert_threshold:+.3f} ***\n")
        else:
            f.write(f"\nStatus: OK\n")

        f.write(f"\nOVERALL ({len(misses)} events):\n")
        for k in ["extreme_score", "hit_rate", "band_0_1", "band_2_3", "band_4_5", "mean_miss"]:
            f.write(f"  {k}: {overall[k]}\n")

        f.write(f"\nROLLING {args.window}-EVENT HISTORY:\n")
        f.write(f"{'End':>6} {'Date':<12} {'extreme':>9} {'hr':>8} {'b01':>7} {'b23':>7} {'b45':>7}\n")
        for r in rolling:
            end_i = r["end_index"]
            dt = eval_dates[end_i]
            ds = str(dt.date()) if hasattr(dt, "date") else str(dt)[:10]
            f.write(f"{end_i:>6} {ds:<12} {r['extreme_score']:>+9.4f} "
                    f"{r['hit_rate']:>8.4f} {r['band_0_1']:>7.3f} "
                    f"{r['band_2_3']:>7.3f} {r['band_4_5']:>7.3f}\n")

    print(f"\nLog saved: {log_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
