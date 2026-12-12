"""Export a retrained candidate only after verifying its promotion."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

from driftguard.pipeline import promotion_allowed

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise SystemExit(f"BLOCKED — {message}")


def main():
    report = read_json(ROOT / "reports/retraining_latest.json")

    require(
        report.get("promoted") is True,
        "The challenger did not pass promotion."
    )

    comparisons = report.get("comparisons", {})
    required_splits = {
        "historical_validation",
        "incoming_validation",
    }
    require(
        required_splits.issubset(comparisons),
        "Required validation results are missing."
    )

    for split in sorted(required_splits):
        comparison = comparisons[split]
        require(
            comparison.get("gate_passed") is True,
            f"{split} gate failed."
        )
        require(
            promotion_allowed(
                comparison["candidate"],
                comparison["champion"],
            ),
            f"{split} metrics do not satisfy the promotion policy."
        )

    pointer_path = ROOT / "models/champion.json"
    pointer = read_json(pointer_path)

    require(
        pointer["artifact"] == report["candidate_artifact"],
        "The candidate is not the active local champion."
    )
    require(
        pointer.get("retraining_batch_sha256")
        == report["batch_sha256"],
        "Champion and retraining batch do not match."
    )

    artifact = ROOT / "models" / pointer["artifact"]
    actual_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    require(
        actual_hash == report["candidate_sha256"],
        "Candidate artifact checksum does not match."
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    subprocess.run(
        [sys.executable, "scripts/export_release.py"],
        cwd=ROOT,
        env=env,
        check=True,
    )

    exported = read_json(ROOT / "release/manifest.json")
    require(
        exported["model_sha256"] == actual_hash,
        "Exported model does not match the approved candidate."
    )

    print("PASS — Candidate promotion and artifact identity verified")
    print("PASS — Approved candidate exported for container build")


if __name__ == "__main__":
    main()
