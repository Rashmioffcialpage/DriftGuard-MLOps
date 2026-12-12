from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/raw"
REPORTS = ROOT / "reports"

SEED = 42
ROWS = 10_000


def generate_data(rows: int = ROWS, seed: int = SEED) -> pd.DataFrame:
    if rows < 1:
        raise ValueError("rows must be positive.")

    rng = np.random.default_rng(seed)

    distance = rng.uniform(5, 1500, rows).round(2)
    weight = rng.uniform(0.1, 30, rows).round(2)
    warehouse_load = rng.uniform(0.1, 1.0, rows).round(3)
    promised_days = rng.choice([2, 3, 5, 7], size=rows)
    carrier = rng.choice(
        ["alpha", "beta", "gamma"],
        size=rows,
        p=[0.45, 0.35, 0.20],
    )
    shipping_mode = rng.choice(
        ["standard", "express"],
        size=rows,
        p=[0.75, 0.25],
    )

    # Simulate delivery duration. The random noise represents
    # influences unavailable when the prediction is made.
    carrier_effect = np.select(
        [carrier == "beta", carrier == "gamma"],
        [0.4, 0.8],
        default=0.0,
    )

    delivery_days = (
        0.8
        + distance / 450
        + weight * 0.025
        + warehouse_load * 1.8
        + carrier_effect
        - (shipping_mode == "express") * 1.0
        + rng.normal(0, 0.9, rows)
    )

    delivery_days = np.maximum(delivery_days, 0.5)
    late = (delivery_days > promised_days).astype(int)

    order_dates = pd.date_range(
        start="2025-01-01",
        periods=rows,
        freq="h",
    )

    return pd.DataFrame({
        "order_id": [
            f"ORD-{number:06d}"
            for number in range(1, rows + 1)
        ],
        "order_date": order_dates,
        "distance_km": distance,
        "package_weight_kg": weight,
        "warehouse_load": warehouse_load,
        "promised_delivery_days": promised_days,
        "carrier": carrier,
        "shipping_mode": shipping_mode,
        "is_late": late,
    })


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    data = generate_data()
    output = OUTPUT / "deliveries.csv"

    # Fixed formatting makes repeated runs reproducible.
    data.to_csv(
        output,
        index=False,
        date_format="%Y-%m-%dT%H:%M:%S",
        float_format="%.6f",
        lineterminator="\n",
    )

    report = {
        "dataset": "synthetic_deliveries_v1",
        "synthetic": True,
        "seed": SEED,
        "rows": len(data),
        "columns": data.columns.tolist(),
        "late_deliveries": int(data["is_late"].sum()),
        "late_rate": float(data["is_late"].mean()),
        "coverage_start": data["order_date"].min().isoformat(),
        "coverage_end": data["order_date"].max().isoformat(),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }

    (REPORTS / "dataset_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nSYNTHETIC DELIVERY DATA")
    print(f"Rows: {len(data):,}")
    print(f"Late deliveries: {report['late_deliveries']:,}")
    print(f"Late rate: {report['late_rate']:.1%}")
    print("\nPreview:")
    print(data.head().to_string(index=False))
    print("\nSaved: data/raw/deliveries.csv")
    print("Saved: reports/dataset_manifest.json")


if __name__ == "__main__":
    main()