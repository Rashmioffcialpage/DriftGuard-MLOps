from pathlib import Path
import json
import subprocess
import sys

from fastapi.testclient import TestClient
from driftguard.api import app

ROOT = Path(__file__).resolve().parents[1]


def reject_dummy():
    result = subprocess.run(
        [sys.executable, "-m", "driftguard.pipeline", "--candidate", "dummy"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    if result.returncode != 1:
        raise RuntimeError(
            f"Expected gate rejection, got {result.returncode}.\n"
            f"{result.stdout}\n{result.stderr}"
        )

    report = json.loads(
        (ROOT / "reports/promotion_dummy.json").read_text()
    )
    if report["promoted"] is not False:
        raise RuntimeError("Weak candidate was promoted.")


def main():
    # On a clean CI runner, this also creates the initial champion.
    reject_dummy()

    pointer = ROOT / "models/champion.json"
    before = pointer.read_bytes()
    metadata = json.loads(before)
    artifact = ROOT / "models" / metadata["artifact"]
    artifact_before = artifact.read_bytes()

    reject_dummy()

    if pointer.read_bytes() != before:
        raise RuntimeError("Rejected candidate changed the champion pointer.")
    if artifact.read_bytes() != artifact_before:
        raise RuntimeError("Rejected candidate changed the champion model.")

    print("PASS — Rejected candidate leaves champion unchanged")

    payload = {
        "distance_km": 650,
        "package_weight_kg": 5,
        "warehouse_load": 0.7,
        "promised_delivery_days": 3,
        "carrier": "alpha",
        "shipping_mode": "standard",
    }

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert 0 <= response.json()["late_probability"] <= 1

        response = client.post(
            "/predict",
            json={**payload, "warehouse_load": 5},
        )
        assert response.status_code == 422

    print("PASS — API health, prediction and invalid-input checks")


if __name__ == "__main__":
    main()
