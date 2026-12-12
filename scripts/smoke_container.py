"""Check container readiness, prediction, artifact identity, and validation."""

from pathlib import Path
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8011"


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(
        BASE + path,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=5) as response:
        return json.load(response)


def main():
    for attempt in range(30):
        try:
            request("/health")
            break
        except (URLError, TimeoutError):
            if attempt == 29:
                raise SystemExit("Container did not become ready.")
            time.sleep(1)

    sample = {
        "distance_km": 650,
        "package_weight_kg": 5,
        "warehouse_load": 0.7,
        "promised_delivery_days": 3,
        "carrier": "alpha",
        "shipping_mode": "standard",
    }
    result = request("/predict", sample)
    manifest = json.loads(
        (ROOT / "release/manifest.json").read_text()
    )

    assert 0 <= result["late_probability"] <= 1
    assert isinstance(result["predicted_late"], bool)
    assert result["decision_threshold"] == 0.5
    assert result["predicted_late"] == (
        result["late_probability"] >= result["decision_threshold"]
    )
    assert result["model_sha256"] == manifest["model_sha256"]

    try:
        request("/predict", {**sample, "warehouse_load": 5})
    except HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError("Invalid input was accepted.")

    print("PASS — Container health")
    print("PASS — Prediction and threshold consistency")
    print("PASS — Served model matches exported champion")
    print("PASS — Invalid input rejected")


if __name__ == "__main__":
    main()
