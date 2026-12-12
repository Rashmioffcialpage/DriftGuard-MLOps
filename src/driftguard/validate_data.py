from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

EXPECTED_COLUMNS = {
    "order_id",
    "order_date",
    "distance_km",
    "package_weight_kg",
    "warehouse_load",
    "promised_delivery_days",
    "carrier",
    "shipping_mode",
    "is_late",
}

NUMERIC_RANGES = {
    "distance_km": (0, 5000),
    "package_weight_kg": (0.01, 100),
    "warehouse_load": (0, 1),
}

ALLOWED_VALUES = {
    "promised_delivery_days": {2, 3, 5, 7},
    "carrier": {"alpha", "beta", "gamma"},
    "shipping_mode": {"standard", "express"},
    "is_late": {0, 1},
}


def validate_data(data: pd.DataFrame) -> dict:
    errors = []

    missing = EXPECTED_COLUMNS - set(data.columns)
    unexpected = set(data.columns) - EXPECTED_COLUMNS

    if missing:
        errors.append(f"Missing columns: {sorted(missing)}")

    if unexpected:
        errors.append(f"Unexpected columns: {sorted(unexpected)}")

    if data.empty:
        errors.append("Dataset is empty.")

    # Check column-dependent rules only when all columns exist.
    if not missing:
        null_counts = data.isna().sum()
        null_columns = null_counts[null_counts > 0].to_dict()

        if null_columns:
            errors.append(f"Missing values: {null_columns}")

        ids = data["order_id"].astype("string")
        valid_ids = ids.str.fullmatch(r"ORD-\d{6}", na=False)

        if not valid_ids.all():
            errors.append("Invalid order_id format.")

        if data["order_id"].duplicated().any():
            errors.append("Duplicate order IDs.")

        dates = pd.to_datetime(
            data["order_date"],
            errors="coerce",
            utc=True,
        )

        if dates.isna().any():
            errors.append("Invalid order dates.")

        for column, (minimum, maximum) in NUMERIC_RANGES.items():
            values = pd.to_numeric(
                data[column],
                errors="coerce",
            )

            valid = (
                values.notna()
                & np.isfinite(values)
                & values.between(minimum, maximum)
            )

            if not valid.all():
                errors.append(
                    f"{column} must contain finite numbers "
                    f"between {minimum} and {maximum}."
                )

        for column, allowed in ALLOWED_VALUES.items():
            if not data[column].isin(allowed).all():
                errors.append(
                    f"{column} contains values outside "
                    f"{sorted(allowed)}."
                )

    return {
        "passed": not errors,
        "rows": len(data),
        "errors": errors,
    }


def main():
    source = ROOT / "data/raw/deliveries.csv"

    if not source.exists():
        raise SystemExit(
            "Dataset missing. Run python -m driftguard.generate_data"
        )

    data = pd.read_csv(source)
    report = validate_data(data)

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    (reports / "data_validation.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nDATA VALIDATION")
    print(f"Rows: {report['rows']:,}")

    if report["passed"]:
        print("PASS — Dataset satisfies the data contract.")
    else:
        for error in report["errors"]:
            print(f"FAIL — {error}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()