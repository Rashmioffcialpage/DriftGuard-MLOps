"""Create synthetic outcomes for the demo batch, not real delivery labels."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from driftguard.validate_data import validate_data

ROOT = Path(__file__).resolve().parents[2]


def main():
    batch_path = ROOT / "data/incoming/shifted.csv"
    report_path = ROOT / "reports/drift_shifted.json"

    batch_bytes = batch_path.read_bytes()
    batch_hash = hashlib.sha256(batch_bytes).hexdigest()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    if batch_hash != report["batch_sha256"]:
        raise SystemExit("Batch changed. Run driftguard.monitor again.")

    if not report["drift_detected"]:
        raise SystemExit("No drift detected; retraining is not requested.")

    data = pd.read_csv(batch_path)
    rng = np.random.default_rng(900)

    # Apply the original simulation formula to the shifted features.
    carrier_effect = (
        data["carrier"].map({"alpha": 0.0, "beta": 0.4, "gamma": 0.8})
    )
    delivery_days = np.maximum(
        0.5,
        0.8
        + data["distance_km"] / 450
        + data["package_weight_kg"] * 0.025
        + data["warehouse_load"] * 1.8
        + carrier_effect
        - data["shipping_mode"].eq("express").astype(float)
        + rng.normal(0, 0.9, len(data)),
    )

    data["is_late"] = (
        delivery_days > data["promised_delivery_days"]
    ).astype(int)

    source = pd.read_csv(ROOT / "data/raw/deliveries.csv")
    last_date = pd.to_datetime(source["order_date"], utc=True).max()
    last_id = source["order_id"].str.extract(r"ORD-(\d+)")[0].astype(int).max()

    data.insert(
        0,
        "order_date",
        pd.date_range(
            last_date + pd.Timedelta(hours=1),
            periods=len(data),
            freq="h",
        ),
    )
    data.insert(
        0,
        "order_id",
        [f"ORD-{last_id + i + 1:06d}" for i in range(len(data))],
    )

    validation = validate_data(data)
    if not validation["passed"]:
        raise SystemExit(f"Validation failed: {validation['errors']}")

    output = ROOT / "data/incoming/shifted_labeled.csv"
    data.to_csv(output, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

    manifest = {
        "synthetic": True,
        "label_source": "simulated_delivery_outcomes",
        "label_seed": 900,
        "feature_batch_sha256": batch_hash,
        "labeled_batch_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "rows": len(data),
        "late_rate": float(data["is_late"].mean()),
        "ready_for_retraining": True,
    }
    manifest_path = ROOT / "reports/labeled_batch_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nLABELED DEMO BATCH")
    print(f"Rows: {len(data):,}")
    print(f"Late rate: {data['is_late'].mean():.1%}")
    print("PASS — Data validation")
    print("Saved: data/incoming/shifted_labeled.csv")
    print("Saved: reports/labeled_batch_manifest.json")
    print("Ready for challenger training; champion unchanged.")


if __name__ == "__main__":
    main()
