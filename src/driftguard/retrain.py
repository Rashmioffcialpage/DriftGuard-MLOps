"""Retrain once per labeled batch and gate local model promotion."""

from pathlib import Path
import fcntl
import hashlib
import json
import uuid

import joblib
import pandas as pd

from driftguard.pipeline import (
    FEATURES,
    build_model,
    evaluate,
    promotion_allowed,
    write_json,
)
from driftguard.validate_data import validate_data

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run():
    manifest = read_json(ROOT / "reports/labeled_batch_manifest.json")
    drift = read_json(ROOT / "reports/drift_shifted.json")

    batch_path = ROOT / "data/incoming/shifted_labeled.csv"
    feature_path = ROOT / "data/incoming/shifted.csv"
    batch_hash = sha256(batch_path)

    if batch_hash != manifest["labeled_batch_sha256"]:
        raise SystemExit("Labeled batch changed; recreate its manifest.")

    feature_hash = sha256(feature_path)
    if (
        feature_hash != manifest["feature_batch_sha256"]
        or feature_hash != drift["batch_sha256"]
    ):
        raise SystemExit("Drift report and labeled batch do not match.")

    if not drift["drift_detected"]:
        print("SKIPPED — No drift detected.")
        return

    if not manifest["ready_for_retraining"]:
        raise SystemExit("Batch is not ready for retraining.")

    receipt_path = ROOT / "reports" / f"retraining_{batch_hash}.json"
    if receipt_path.exists():
        previous = read_json(receipt_path)
        print("SKIPPED — This labeled batch was already evaluated.")
        print("Previous promotion:", previous["promoted"])
        return

    batch = pd.read_csv(batch_path)
    validation = validate_data(batch)
    if not validation["passed"]:
        raise SystemExit(f"Invalid batch: {validation['errors']}")

    train = pd.read_csv(ROOT / "data/processed/train.csv")
    historical_validation = pd.read_csv(
        ROOT / "data/processed/validation.csv"
    )
    source_path = ROOT / "data/raw/deliveries.csv"
    source = pd.read_csv(source_path)

    champion_path = ROOT / "models/champion.json"
    champion_bytes = champion_path.read_bytes()
    champion_info = json.loads(champion_bytes)

    if sha256(source_path) != champion_info["source_sha256"]:
        raise SystemExit("Baseline source does not match the champion.")

    # Check that historical splits still match the baseline source.
    ordered = source.assign(
        order_date=pd.to_datetime(source["order_date"], utc=True)
    ).sort_values(["order_date", "order_id"]).reset_index(drop=True)

    train_end = int(len(ordered) * 0.70)
    validation_end = int(len(ordered) * 0.85)

    for saved, expected in [
        (train, ordered.iloc[:train_end]),
        (
            historical_validation,
            ordered.iloc[train_end:validation_end],
        ),
    ]:
        saved = saved.copy()
        saved["order_date"] = pd.to_datetime(
            saved["order_date"], utc=True
        )
        pd.testing.assert_frame_equal(
            saved.reset_index(drop=True)[expected.columns],
            expected.reset_index(drop=True),
            check_dtype=False,
        )

    batch["order_date"] = pd.to_datetime(
        batch["order_date"], utc=True
    )
    batch = batch.sort_values(
        ["order_date", "order_id"]
    ).reset_index(drop=True)

    if batch["order_id"].isin(source["order_id"]).any():
        raise SystemExit("Incoming order IDs overlap the baseline.")

    if batch["order_date"].min() <= ordered["order_date"].max():
        raise SystemExit("Incoming data must follow the baseline period.")

    if len(batch) < 500:
        raise SystemExit("At least 500 labeled rows are required.")

    split = int(len(batch) * 0.70)
    incoming_train = batch.iloc[:split].copy()
    incoming_validation = batch.iloc[split:].copy()

    if (
        incoming_train["order_date"].max()
        >= incoming_validation["order_date"].min()
    ):
        raise SystemExit("Incoming time splits overlap.")

    for name, frame in [
        ("incoming training", incoming_train),
        ("incoming validation", incoming_validation),
        ("historical validation", historical_validation),
    ]:
        if frame["is_late"].nunique() != 2:
            raise SystemExit(f"{name} needs both target classes.")

    champion_artifact = ROOT / "models" / champion_info["artifact"]
    champion_hash = sha256(champion_artifact)
    champion = joblib.load(champion_artifact)

    training = pd.concat(
        [train, incoming_train], ignore_index=True
    )

    print("Drift confirmed; labeled batch validated.")
    print(f"Training challenger on {len(training):,} rows...")

    candidate = build_model("logistic")
    candidate.fit(training[FEATURES], training["is_late"])

    comparisons = {}
    for name, frame in [
        ("historical_validation", historical_validation),
        ("incoming_validation", incoming_validation),
    ]:
        champion_metrics = evaluate(champion, frame)
        candidate_metrics = evaluate(candidate, frame)
        comparisons[name] = {
            "rows": len(frame),
            "champion": champion_metrics,
            "candidate": candidate_metrics,
            "gate_passed": promotion_allowed(
                candidate_metrics, champion_metrics
            ),
        }

    approved = all(
        result["gate_passed"] for result in comparisons.values()
    )

    artifact_name = f"retrained-logistic-{uuid.uuid4().hex}.joblib"
    artifact_path = ROOT / "models" / artifact_name
    joblib.dump(candidate, artifact_path)

    # Refuse to overwrite a champion changed by another process.
    if (
        champion_path.read_bytes() != champion_bytes
        or sha256(champion_artifact) != champion_hash
    ):
        raise SystemExit("Champion changed during training; retry later.")

    report = {
        "batch_sha256": batch_hash,
        "synthetic_labels": manifest["synthetic"],
        "training_rows": len(training),
        "incoming_training_rows": len(incoming_train),
        "comparisons": comparisons,
        "candidate_artifact": artifact_name,
        "candidate_sha256": sha256(artifact_path),
        "champion_before_sha256": champion_hash,
        "promoted": approved,
        "final_test_evaluated": False,
        "promotion_target": "local_champion_pointer",
        "mlflow_registry_synchronized": False,
    }

    if approved:
        replacement = {
            **champion_info,
            "model_type": "logistic",
            "artifact": artifact_name,
            "retraining_batch_sha256": batch_hash,
        }
        write_json(
            ROOT / "models/previous_champion.json", champion_info
        )
        write_json(champion_path, replacement)

    write_json(receipt_path, report)
    write_json(ROOT / "reports/retraining_latest.json", report)

    print("\nRETRAINING RESULTS")
    print(json.dumps(comparisons, indent=2))
    print(
        "\nPROMOTED — Local champion updated"
        if approved
        else "\nBLOCKED — Existing champion retained"
    )
    print("Final test set untouched.")
    print("Saved: reports/retraining_latest.json")


def main():
    storage = ROOT / "storage"
    storage.mkdir(exist_ok=True)
    with (storage / "retraining.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another retraining process is running.")
        run()


if __name__ == "__main__":
    main()
