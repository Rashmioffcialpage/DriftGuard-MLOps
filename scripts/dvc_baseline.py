"""Run baseline training in an isolated DVC output directory."""

from pathlib import Path
import json
import sys

from driftguard import pipeline

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "storage/dvc_baseline"
    pipeline.MODELS = output / "models"
    pipeline.REPORTS = output / "reports"
    pipeline.PROCESSED = output / "processed"

    sys.argv = ["pipeline", "--candidate", "dummy"]
    try:
        pipeline.main()
    except SystemExit as error:
        if error.code != 1:
            raise

    report = json.loads(
        (pipeline.REPORTS / "promotion_dummy.json").read_text()
    )
    if report["promoted"] is not False:
        raise SystemExit("Dummy challenger unexpectedly passed.")

    metrics = {
        **report["champion_validation"],
        "rejected_dummy": 1,
        "final_test_evaluated": 0,
    }
    destination = ROOT / "reports/dvc_baseline_metrics.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(metrics, indent=2) + "\n")
    print("PASS — Isolated baseline trained; dummy rejected.")


if __name__ == "__main__":
    main()
