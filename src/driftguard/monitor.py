from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp

from driftguard.api import DeliveryRequest
from driftguard.generate_data import generate_data
from driftguard.pipeline import FEATURES

ROOT = Path(__file__).resolve().parents[2]

CONTINUOUS = [
    "distance_km",
    "package_weight_kg",
    "warehouse_load",
]
CATEGORICAL = [
    "promised_delivery_days",
    "carrier",
    "shipping_mode",
]


def detect_drift(reference, current):
    if min(len(reference), len(current)) < 200:
        raise ValueError("At least 200 rows per dataset are required.")

    # Reject invalid inputs before computing distribution statistics.
    for frame in [reference, current]:
        for record in frame[FEATURES].to_dict(orient="records"):
            DeliveryRequest.model_validate(record)

    columns = {}

    for column in CONTINUOUS:
        statistic, p_value = ks_2samp(
            reference[column],
            current[column],
        )
        columns[column] = {
            "method": "KS with minimum effect size",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drift": bool(
                p_value < 0.05 / len(CONTINUOUS)
                and statistic >= 0.10
            ),
        }

    for column in CATEGORICAL:
        left = reference[column].value_counts(normalize=True)
        right = current[column].value_counts(normalize=True)
        categories = left.index.union(right.index)

        distance = 0.5 * (
            left.reindex(categories, fill_value=0)
            - right.reindex(categories, fill_value=0)
        ).abs().sum()

        columns[column] = {
            "method": "total variation distance",
            "statistic": float(distance),
            "drift": bool(distance >= 0.10),
        }

    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_detected": any(
            result["drift"] for result in columns.values()
        ),
        "columns": columns,
    }


def main():
    incoming = ROOT / "data/incoming"
    reports = ROOT / "reports"
    incoming.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    # Only training data is used as the reference.
    reference = pd.read_csv(
        ROOT / "data/processed/train.csv"
    )[FEATURES]

    normal = generate_data(rows=1000, seed=123)[FEATURES]
    shifted = generate_data(rows=1000, seed=456)[FEATURES]
    rng = np.random.default_rng(789)

    shifted["distance_km"] = rng.uniform(1000, 1500, len(shifted))
    shifted["warehouse_load"] = rng.uniform(0.85, 1.0, len(shifted))

    # These batches intentionally contain no target labels.
    # We cannot reuse labels generated before changing features.
    definition = DataDefinition(
        numerical_columns=CONTINUOUS,
        categorical_columns=CATEGORICAL,
    )
    reference_dataset = Dataset.from_pandas(
        reference,
        data_definition=definition,
    )

    summary = {}

    for name, frame in [("normal", normal), ("shifted", shifted)]:
        batch_path = incoming / f"{name}.csv"
        frame.to_csv(batch_path, index=False)

        # Read the saved bytes so the report matches the on-disk batch.
        frame = pd.read_csv(batch_path)
        result = detect_drift(reference, frame)
        result["batch_sha256"] = hashlib.sha256(
            batch_path.read_bytes()
        ).hexdigest()
        result["labels_available"] = False
        result["retraining_status"] = (
            "awaiting_labeled_data"
            if result["drift_detected"]
            else "not_requested"
        )

        current_dataset = Dataset.from_pandas(
            frame,
            data_definition=definition,
        )
        snapshot = Report([DataDriftPreset()]).run(
            current_dataset,
            reference_dataset,
        )
        snapshot.save_html(str(reports / f"drift_{name}.html"))

        (reports / f"drift_{name}.json").write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )

        summary[name] = result["drift_detected"]
        print(
            f"{name.upper()}: "
            f"drift_detected={result['drift_detected']}"
        )
        print("Retraining:", result["retraining_status"])

    print("\nSaved reports/drift_normal.html")
    print("Saved reports/drift_shifted.html")
    print(
        "JSON decisions use our explicit thresholds. "
        "Evidently HTML uses its default drift methods."
    )

    if summary["normal"] or not summary["shifted"]:
        raise SystemExit("Unexpected demo result. Review drift reports.")


if __name__ == "__main__":
    main()
