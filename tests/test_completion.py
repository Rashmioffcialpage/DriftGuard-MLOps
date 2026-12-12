import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from driftguard.rollback import checkpoint, restore


def load_release_script():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/release_candidate.py"
    )
    spec = importlib.util.spec_from_file_location("release_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("scenario", [
    "approved",
    "rejected",
    "regression",
    "tampered",
])
def test_release_paths(tmp_path, monkeypatch, scenario):
    module = load_release_script()
    monkeypatch.setattr(module, "ROOT", tmp_path)

    models = tmp_path / "models"
    models.mkdir()
    artifact = models / "candidate.joblib"
    artifact.write_bytes(b"test-artifact-not-a-real-model")
    checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()

    champion = {"roc_auc": 0.94, "f1": 0.84, "accuracy": 0.85}
    candidate = {"roc_auc": 0.95, "f1": 0.85, "accuracy": 0.86}
    if scenario == "regression":
        candidate["roc_auc"] = 0.93

    comparison = {
        "champion": champion,
        "candidate": candidate,
        "gate_passed": True,
    }
    report = {
        "promoted": scenario != "rejected",
        "candidate_artifact": artifact.name,
        "candidate_sha256": checksum,
        "batch_sha256": "test-batch",
        "comparisons": {
            "historical_validation": comparison,
            "incoming_validation": comparison,
        },
    }
    write_json(tmp_path / "reports/retraining_latest.json", report)
    write_json(models / "champion.json", {
        "artifact": artifact.name,
        "retraining_batch_sha256": "test-batch",
    })

    if scenario == "tampered":
        artifact.write_bytes(b"modified-artifact")

    # Test gate control flow independently of model serialization.
    def fake_export(*args, **kwargs):
        write_json(
            tmp_path / "release/manifest.json",
            {"model_sha256": checksum},
        )

    exporter = Mock(side_effect=fake_export)
    monkeypatch.setattr(module.subprocess, "run", exporter)

    if scenario == "approved":
        module.main()
        exporter.assert_called_once()
    else:
        with pytest.raises(SystemExit, match="BLOCKED"):
            module.main()
        exporter.assert_not_called()
        assert not (tmp_path / "release").exists()


def test_local_rollback_round_trip(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "original.joblib").write_bytes(b"original-model")
    (models / "replacement.joblib").write_bytes(b"replacement-model")

    original = {"artifact": "original.joblib", "model_type": "logistic"}
    replacement = {"artifact": "replacement.joblib", "model_type": "forest"}
    write_json(models / "champion.json", original)

    saved = tmp_path / "checkpoint.json"
    checkpoint(models, saved)
    write_json(models / "champion.json", replacement)

    restore(models, saved)
    assert json.loads((models / "champion.json").read_text()) == original


def test_rollback_rejects_modified_artifact(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    artifact = models / "original.joblib"
    artifact.write_bytes(b"original")
    write_json(models / "champion.json", {"artifact": artifact.name})

    saved = tmp_path / "checkpoint.json"
    checkpoint(models, saved)
    artifact.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="checksum mismatch"):
        restore(models, saved)
