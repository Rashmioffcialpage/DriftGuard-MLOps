"""Run the local synthetic drift demonstration and record its outcome."""

from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(module):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    print(f"\nRunning {module}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=env,
        check=True,
    )


def main():
    run("driftguard.monitor")

    drift = json.loads(
        (ROOT / "reports/drift_shifted.json").read_text()
    )
    if not drift["drift_detected"]:
        print("No drift detected. Retraining skipped.")
        return

    run("driftguard.label_demo_batch")
    run("driftguard.retrain")
    run("driftguard.track_retraining")
    run("driftguard.sync_registry")

    report = json.loads(
        (ROOT / "reports/retraining_latest.json").read_text()
    )

    print("\nDRIFT CYCLE COMPLETE")
    print("Drift detected: True")
    print("Labels: synthetic demo outcomes")
    print("Promotion approved:", report["promoted"])
    print("Final test evaluated:", report["final_test_evaluated"])


if __name__ == "__main__":
    main()
