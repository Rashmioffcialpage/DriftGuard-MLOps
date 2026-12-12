"""Export the current champion after checking its validation scores."""

from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import shutil

import joblib
import pandas as pd

from driftguard.pipeline import evaluate, promotion_allowed

ROOT = Path(__file__).resolve().parents[1]


def main():
    pointer_path = ROOT / "models/champion.json"
    pointer_bytes = pointer_path.read_bytes()
    pointer = json.loads(pointer_bytes)
    artifact = ROOT / "models" / pointer["artifact"]
    artifact_bytes = artifact.read_bytes()

    model = joblib.load(artifact)
    validation = pd.read_csv(
        ROOT / "data/processed/validation.csv"
    )
    metrics = evaluate(model, validation)

    if not promotion_allowed(metrics):
        raise SystemExit("BLOCKED — Champion fails minimum validation scores.")

    if (
        pointer_path.read_bytes() != pointer_bytes
        or artifact.read_bytes() != artifact_bytes
    ):
        raise SystemExit("Champion changed during export; retry.")

    release = ROOT / "release"
    if release.exists():
        shutil.rmtree(release)
    models = release / "models"
    models.mkdir(parents=True)

    (models / pointer["artifact"]).write_bytes(artifact_bytes)
    (models / "champion.json").write_bytes(pointer_bytes)

    manifest = {
        "artifact": pointer["artifact"],
        "model_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
        "validation_metrics": metrics,
        "validation_sha256": hashlib.sha256(
            (ROOT / "data/processed/validation.csv").read_bytes()
        ).hexdigest(),
        "minimum_quality_gate_passed": True,
        "final_test_evaluated": False,
    }
    (release / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    packages = [
        "fastapi", "uvicorn", "numpy", "pandas",
        "scikit-learn", "scipy", "joblib", "pydantic",
    ]
    (ROOT / "requirements-serving.txt").write_text(
        "\n".join(f"{name}=={version(name)}" for name in packages) + "\n"
    )

    print("PASS — Champion meets minimum validation scores")
    print("Exported model SHA256:", manifest["model_sha256"])
    print("Saved: release/models and release/manifest.json")


if __name__ == "__main__":
    main()
