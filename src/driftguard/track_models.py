from pathlib import Path
import hashlib
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from driftguard.pipeline import FEATURES, evaluate, promotion_allowed

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "driftguard-delivery-delay"


def main():
    storage = ROOT / "storage"
    storage.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{storage / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment_name = "driftguard-delivery"

    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(
            experiment_name,
            artifact_location=(storage / "mlartifacts").as_uri(),
        )

    mlflow.set_experiment(experiment_name)

    source_hash = hashlib.sha256(
        (ROOT / "data/raw/deliveries.csv").read_bytes()
    ).hexdigest()

    champion_info = json.loads(
        (ROOT / "models/champion.json").read_text(encoding="utf-8")
    )

    if champion_info["source_sha256"] != source_hash:
        raise SystemExit("Dataset changed. Stop and review the splits.")

    validation = pd.read_csv(
        ROOT / "data/processed/validation.csv"
    )
    example = pd.read_csv(
        ROOT / "data/processed/train.csv",
        nrows=3,
    )[FEATURES]

    champion = joblib.load(
        ROOT / "models" / champion_info["artifact"]
    )
    champion_metrics = evaluate(champion, validation)

    if not promotion_allowed(champion_metrics):
        raise SystemExit("Champion fails minimum quality.")

    entries = [{
        "role": "champion",
        "model_type": champion_info["model_type"],
        "artifact": champion_info["artifact"],
        "metrics": champion_metrics,
        "gate_passed": True,
    }]

    for kind in ["forest", "dummy"]:
        report = json.loads(
            (ROOT / f"reports/promotion_{kind}.json").read_text(
                encoding="utf-8"
            )
        )

        if report["source_sha256"] != source_hash:
            raise SystemExit(f"Stale {kind} report.")

        model = joblib.load(
            ROOT / "models" / report["candidate_artifact"]
        )
        metrics = evaluate(model, validation)

        entries.append({
            "role": "candidate",
            "model_type": kind,
            "artifact": report["candidate_artifact"],
            "metrics": metrics,
            "gate_passed": promotion_allowed(
                metrics, champion_metrics
            ),
        })

    versions = []

    for entry in entries:
        model_path = ROOT / "models" / entry["artifact"]
        model = joblib.load(model_path)

        with mlflow.start_run(
            run_name=f"{entry['role']}-{entry['model_type']}"
        ) as run:
            mlflow.log_params({
                "model_type": entry["model_type"],
                "decision_threshold": 0.5,
                "source_sha256": source_hash,
                "artifact_sha256": hashlib.sha256(
                    model_path.read_bytes()
                ).hexdigest(),
            })
            mlflow.log_metrics(entry["metrics"])
            mlflow.set_tags({
                "role_at_logging": entry["role"],
                "gate_passed": str(entry["gate_passed"]).lower(),
                "evaluation_split": "validation",
                "synthetic_data": "true",
                "logging_mode": "existing_local_artifact",
            })

            mlflow.log_artifact(
                str(ROOT / "reports/dataset_manifest.json")
            )

            logged = mlflow.sklearn.log_model(
                sk_model=model,
                name="delivery-model",
                input_example=example,
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            version = mlflow.register_model(
                model_uri=logged.model_uri,
                name=MODEL_NAME,
            )

            client.set_model_version_tag(
                MODEL_NAME,
                version.version,
                "gate_passed",
                str(entry["gate_passed"]).lower(),
            )

            if entry["role"] == "champion":
                client.set_registered_model_alias(
                    MODEL_NAME,
                    "champion",
                    version.version,
                )

            versions.append({
                "model_type": entry["model_type"],
                "role": entry["role"],
                "version": version.version,
                "run_id": run.info.run_id,
                "gate_passed": entry["gate_passed"],
            })

    output = ROOT / "reports/registry_snapshot.json"
    output.write_text(
        json.dumps({
            "registered_model": MODEL_NAME,
            "versions": versions,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nMLFLOW REGISTRY")
    for entry in versions:
        print(
            f"Version {entry['version']}: "
            f"{entry['model_type']} | "
            f"{entry['role']} | "
            f"gate_passed={entry['gate_passed']}"
        )
    print("\nChampion alias points to the approved logistic model.")
    print("Saved: reports/registry_snapshot.json")


if __name__ == "__main__":
    main()
