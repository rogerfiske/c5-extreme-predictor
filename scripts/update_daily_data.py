"""Daily data update: refresh all upstream data sources for C5 Extreme Predictor.

Orchestrates:
  1. Refresh sibling tabular features (c5_LLN_AG pipeline -> long_form.parquet)
  2. Re-run DL walk-forward (Phase 1 model -> predictions.parquet in artifacts)
  3. Export DL predictions to exports/ directory
  4. Run drift monitor
  5. Print clean summary

Usage:
    python scripts/update_daily_data.py
    python scripts/update_daily_data.py --skip-sibling
    python scripts/update_daily_data.py --skip-dl
    python scripts/update_daily_data.py --skip-sibling --skip-dl  # monitor only
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Paths (locked) ───────────────────────────────────────────────────────
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
SIBLING_ROOT = PROJECT_ROOT.parent / "c5_LLN_AG"
DEV_ROOT = PROJECT_ROOT.parent / "c5_LLN_AG_extreme_dl"

SIBLING_MAIN = SIBLING_ROOT / "main.py"
SIBLING_LONGFORM = SIBLING_ROOT / "data" / "long_form.parquet"

DL_EXPERIMENT_CONFIG = DEV_ROOT / "configs" / "experiment" / "exp_preproc_multichannel_w28.yaml"
DL_EXPERIMENT_ID = "exp_preproc_multichannel_w28"
DL_PREDICTIONS_LOCAL = PROJECT_ROOT / "exports" / f"{DL_EXPERIMENT_ID}_predictions.parquet"
DL_PREDICTIONS_DEV = DEV_ROOT / "exports" / f"{DL_EXPERIMENT_ID}_predictions.parquet"

RUN_EXPERIMENT = DEV_ROOT / "scripts" / "run_experiment.py"
EXPORT_PREDICTIONS = DEV_ROOT / "scripts" / "export_predictions.py"
MONITOR_DRIFT = SCRIPTS_DIR / "monitor_drift.py"


def _run_step(label: str, cmd: list[str], cwd: str | Path) -> bool:
    """Run a subprocess step, return True on success."""
    print(f"\n  Running: {' '.join(str(c) for c in cmd)}")
    print(f"  Working dir: {cwd}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(cwd))
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"  [FAIL] {label} exited with code {result.returncode} ({elapsed:.1f}s)")
        return False
    print(f"  [OK] {label} completed ({elapsed:.1f}s)")
    return True


# ── Step 1: Refresh sibling tabular pipeline ─────────────────────────────
def refresh_sibling():
    """Run the sibling c5_LLN_AG pipeline to regenerate long_form.parquet."""
    if not SIBLING_MAIN.exists():
        print(f"  [FAIL] Sibling main.py not found: {SIBLING_MAIN}")
        return False

    old_mtime = SIBLING_LONGFORM.stat().st_mtime if SIBLING_LONGFORM.exists() else 0

    ok = _run_step(
        "Sibling pipeline (c5_LLN_AG)",
        [sys.executable, str(SIBLING_MAIN)],
        cwd=SIBLING_ROOT,
    )
    if not ok:
        return False

    if not SIBLING_LONGFORM.exists():
        print(f"  [FAIL] long_form.parquet was NOT created: {SIBLING_LONGFORM}")
        return False

    new_mtime = SIBLING_LONGFORM.stat().st_mtime
    if new_mtime > old_mtime:
        print(f"  [OK] long_form.parquet updated (mtime changed)")
    else:
        print(f"  [WARN] long_form.parquet mtime unchanged — data may already be current")

    return True


# ── Step 2: Re-run DL walk-forward ───────────────────────────────────────
def refresh_dl_walkforward():
    """Run the DL walk-forward experiment in the dev repo to regenerate predictions."""
    if not DL_EXPERIMENT_CONFIG.exists():
        print(f"  [FAIL] Experiment config not found: {DL_EXPERIMENT_CONFIG}")
        return False

    ok = _run_step(
        "DL walk-forward (Phase 1)",
        [sys.executable, str(RUN_EXPERIMENT), "--config", str(DL_EXPERIMENT_CONFIG)],
        cwd=DEV_ROOT,
    )
    if not ok:
        return False

    return True


# ── Step 3: Export DL predictions and copy to local exports/ ──────────────
def export_dl_predictions():
    """Export predictions from dev repo artifacts, then copy to local exports/."""
    if not EXPORT_PREDICTIONS.exists():
        print(f"  [FAIL] export_predictions.py not found: {EXPORT_PREDICTIONS}")
        return False

    ok = _run_step(
        "Export DL predictions",
        [
            sys.executable, str(EXPORT_PREDICTIONS),
            "--experiment_id", DL_EXPERIMENT_ID,
            "--output_path", str(DEV_ROOT / "exports"),
            "--format", "parquet",
        ],
        cwd=DEV_ROOT,
    )
    if not ok:
        return False

    # Copy exported parquet from dev repo to local exports/
    if DL_PREDICTIONS_DEV.exists():
        DL_PREDICTIONS_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(DL_PREDICTIONS_DEV), str(DL_PREDICTIONS_LOCAL))
        print(f"  [OK] Copied predictions to {DL_PREDICTIONS_LOCAL}")
    else:
        print(f"  [FAIL] Dev export not found: {DL_PREDICTIONS_DEV}")
        return False

    return True


# ── Step 4: Run drift monitor ────────────────────────────────────────────
def run_drift_monitor():
    """Run the drift monitor."""
    if not MONITOR_DRIFT.exists():
        print(f"  [SKIP] monitor_drift.py not found: {MONITOR_DRIFT}")
        return True  # non-fatal

    return _run_step(
        "Drift monitor",
        [sys.executable, str(MONITOR_DRIFT), "--window", "100", "--alert-threshold", "0.05"],
        cwd=SCRIPTS_DIR,
    )


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="C5 Extreme Predictor — Daily Data Update")
    parser.add_argument("--skip-sibling", action="store_true",
                        help="Skip sibling tabular pipeline refresh")
    parser.add_argument("--skip-dl", action="store_true",
                        help="Skip DL walk-forward re-run")
    parser.add_argument("--skip-monitor", action="store_true",
                        help="Skip drift monitor")
    args = parser.parse_args()

    t_start = time.time()

    print()
    print("=" * 65)
    print("  DAILY DATA UPDATE: C5 Extreme Predictor")
    print(f"  Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    results = {}

    # Step 1: Sibling tabular pipeline
    if args.skip_sibling:
        print("\n[Step 1/4] Sibling tabular pipeline — SKIPPED (--skip-sibling)")
        results["sibling"] = "skipped"
    else:
        print("\n[Step 1/4] Refreshing sibling tabular pipeline...")
        ok = refresh_sibling()
        results["sibling"] = "ok" if ok else "FAILED"
        if not ok:
            print("\n  WARNING: Sibling pipeline failed. Continuing with existing data.")

    # Step 2: DL walk-forward
    if args.skip_dl:
        print("\n[Step 2/4] DL walk-forward — SKIPPED (--skip-dl)")
        results["dl_walkforward"] = "skipped"
        results["dl_export"] = "skipped"
    else:
        print("\n[Step 2/4] Re-running DL walk-forward (Phase 1 model)...")
        ok = refresh_dl_walkforward()
        results["dl_walkforward"] = "ok" if ok else "FAILED"
        if not ok:
            print("\n  WARNING: DL walk-forward failed. Continuing with existing predictions.")
            results["dl_export"] = "skipped"
        else:
            # Step 3: Export predictions
            print("\n[Step 3/4] Exporting DL predictions to exports/...")
            ok = export_dl_predictions()
            results["dl_export"] = "ok" if ok else "FAILED"

    # Step 4: Drift monitor
    if args.skip_monitor:
        print("\n[Step 4/4] Drift monitor — SKIPPED (--skip-monitor)")
        results["monitor"] = "skipped"
    else:
        print("\n[Step 4/4] Running drift monitor...")
        ok = run_drift_monitor()
        results["monitor"] = "ok" if ok else "FAILED"

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    any_failed = any(v == "FAILED" for v in results.values())

    print()
    print("=" * 65)
    if any_failed:
        print("  DAILY UPDATE COMPLETE — WITH WARNINGS")
    else:
        print("  Daily update complete — ready for prediction")
    print(f"  Elapsed: {elapsed:.1f}s")
    print("=" * 65)

    print()
    print(f"  {'Step':<30} {'Status':>10}")
    print(f"  {'-'*42}")
    labels = {
        "sibling": "Sibling tabular pipeline",
        "dl_walkforward": "DL walk-forward",
        "dl_export": "Export DL predictions",
        "monitor": "Drift monitor",
    }
    for key, label in labels.items():
        status = results.get(key, "skipped")
        print(f"  {label:<30} {status:>10}")

    # Data freshness check
    print()
    if SIBLING_LONGFORM.exists():
        import pandas as pd
        lf = pd.read_parquet(SIBLING_LONGFORM, columns=["date"])
        lf["date"] = pd.to_datetime(lf["date"]).dt.normalize()
        print(f"  Sibling long_form latest: {lf['date'].max().date()}")
    if DL_PREDICTIONS_LOCAL.exists():
        import pandas as pd
        dl = pd.read_parquet(DL_PREDICTIONS_LOCAL, columns=["date"])
        dl["date"] = pd.to_datetime(dl["date"]).dt.normalize()
        print(f"  DL predictions latest:    {dl['date'].max().date()}")

    print()
    print(f"  Next: python scripts/run_daily_pipeline.py")
    print("=" * 65)

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
