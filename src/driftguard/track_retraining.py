"""Record a completed retraining attempt without changing champion aliases."""

from pathlib import Path
import hashlib
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from driftguard.pipeline import FEATURES, write_json

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "driftguard-delivery-delay"


def main():
    report_path = ROOT / "reports/retraining_latest.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    artifact = ROOT / "models" / report["candidate_artifact"]
    actual_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if actual_hash != report["candidate_sha256"]:
        raise SystemExit("Candidate artifact does not match the report.")

    receipt = (
        ROOT / "reports"
        / f"mlflow_retraining_{report['candidate_sha256']}.json"
    )
    if receipt.exists():
        print("Already recorded in MLflow.")
        print(receipt.read_text(encoding="utf-8"))
        return

    tracking_uri = f"sqlite:///{ROOT / 'storage/mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    experiment_name = "driftguard-delivery"
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        client.create_experiment(
            experiment_name,
            artifact_location=(ROOT / "storage/mlartifacts").as_uri(),
        )
    mlflow.set_experiment(experiment_name)

    model = joblib.load(artifact)
    example = pd.read_csv(
        ROOT / "data/processed/train.csv"
    )[FEATURES].head(3)

    # Represent numeric inputs consistently in the logged signature.
    for column in example.select_dtypes(include="number").columns:
        example[column] = example[column].astype(float)

    with mlflow.start_run(run_name="drift-triggered-retraining") as run:
        mlflow.log_params({
            "model_type": "logistic",
            "training_rows": report["training_rows"],
            "incoming_training_rows": report["incoming_training_rows"],
            "batch_sha256": report["batch_sha256"],
            "candidate_sha256": report["candidate_sha256"],
            "decision_threshold": 0.5,
        })
        mlflow.set_tags({
            "trigger": "feature_drift_with_available_labels",
            "gate_passed": str(report["promoted"]).lower(),
            "synthetic_labels": str(report["synthetic_labels"]).lower(),
            "final_test_evaluated": "false",
            "logging_mode": "completed_local_retraining",
        })

        for split, comparison in report["comparisons"].items():
            for role in ("champion", "candidate"):
                for metric, value in comparison[role].items():
                    mlflow.log_metric(
                        f"{split}_{role}_{metric}", float(value)
                    )

        mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        mlflow.log_artifact(
            str(ROOT / "reports/labeled_batch_manifest.json"),
            artifact_path="data_provenance",
        )

        logged = mlflow.sklearn.log_model(
            sk_model=model,
            name="retrained-delivery-model",
            input_example=example,
        )
        version = mlflow.register_model(
            model_uri=logged.model_uri,
            name=MODEL_NAME,
        )
        client.set_model_version_tag(
            MODEL_NAME, version.version,
            "gate_passed", str(report["promoted"]).lower(),
        )
        client.set_model_version_tag(
            MODEL_NAME, version.version,
            "batch_sha256", report["batch_sha256"],
        )
        client.set_model_version_tag(
            MODEL_NAME, version.version,
            "promotion_status",
            "locally_approved" if report["promoted"] else "rejected",
        )

        result = {
            "run_id": run.info.run_id,
            "registered_model": MODEL_NAME,
            "version": str(version.version),
            "gate_passed": report["promoted"],
            "champion_alias_modified": False,
        }

    write_json(receipt, result)
    print("\nRETRAINING RECORDED IN MLFLOW")
    print(json.dumps(result, indent=2))
    print("Champion alias unchanged.")


if __name__ == "__main__":
    main()
