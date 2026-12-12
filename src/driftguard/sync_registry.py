"""Synchronize an approved local champion with its MLflow version."""

from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys

import mlflow
from mlflow import MlflowClient

from driftguard.pipeline import write_json

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "driftguard-delivery-delay"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise SystemExit(f"BLOCKED — {message}")


def synchronize():
    report = read_json(ROOT / "reports/retraining_latest.json")

    if report.get("promoted") is not True:
        print("SKIPPED — Challenger rejected; champion alias unchanged.")
        return

    receipt_path = (
        ROOT / "reports"
        / f"mlflow_retraining_{report['candidate_sha256']}.json"
    )
    require(
        receipt_path.exists(),
        "Record the candidate with driftguard.track_retraining first."
    )
    receipt = read_json(receipt_path)

    require(
        receipt.get("gate_passed") is True,
        "MLflow tracking receipt does not show approval."
    )
    require(
        receipt["registered_model"] == MODEL_NAME,
        "Unexpected registered model."
    )

    mlflow.set_tracking_uri(
        f"sqlite:///{ROOT / 'storage/mlflow.db'}"
    )
    client = MlflowClient()

    version = client.get_model_version(
        MODEL_NAME, receipt["version"]
    )
    require(
        version.run_id == receipt["run_id"],
        "Registry version and tracking run do not match."
    )
    require(
        version.tags.get("gate_passed") == "true",
        "Registered version is not approved."
    )

    run = client.get_run(receipt["run_id"])
    require(
        run.info.status == "FINISHED",
        "Tracking run did not finish successfully."
    )
    require(
        run.data.params.get("candidate_sha256")
        == report["candidate_sha256"],
        "Registered run has a different candidate checksum."
    )
    require(
        run.data.params.get("batch_sha256")
        == report["batch_sha256"],
        "Registered run has a different training batch."
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    subprocess.run(
        [sys.executable, "scripts/release_candidate.py"],
        cwd=ROOT,
        env=env,
        check=True,
    )

    # Recheck the active artifact immediately before alias assignment.
    pointer = read_json(ROOT / "models/champion.json")
    artifact = ROOT / "models" / pointer["artifact"]
    require(
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        == report["candidate_sha256"],
        "Active champion changed during synchronization."
    )

    client.set_registered_model_alias(
        MODEL_NAME, "champion", receipt["version"]
    )
    confirmed = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    )
    require(
        str(confirmed.version) == str(receipt["version"]),
        "Champion alias verification failed."
    )

    write_json(
        ROOT / "reports/registry_sync.json",
        {
            "registered_model": MODEL_NAME,
            "champion_version": str(confirmed.version),
            "model_sha256": report["candidate_sha256"],
            "batch_sha256": report["batch_sha256"],
        },
    )
    print(f"PASS — Champion alias points to version {confirmed.version}")
    print("Saved: reports/registry_sync.json")


def main():
    lock_path = ROOT / "storage/retraining.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another model update is running.")
        synchronize()


if __name__ == "__main__":
    main()
