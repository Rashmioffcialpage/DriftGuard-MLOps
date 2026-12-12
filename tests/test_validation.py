import numpy as np
import pytest

from driftguard.generate_data import generate_data
from driftguard.validate_data import validate_data


def test_valid_data_passes():
    data = generate_data(rows=50)
    assert validate_data(data)["passed"]


@pytest.mark.parametrize(
    ("column", "invalid_value"),
    [
        ("distance_km", -10),
        ("package_weight_kg", np.inf),
        ("warehouse_load", 1.5),
        ("promised_delivery_days", 99),
        ("carrier", "unknown"),
        ("shipping_mode", "teleport"),
        ("is_late", 2),
        ("order_date", "invalid-date"),
        ("order_id", "invalid-id"),
    ],
)
def test_invalid_values_are_rejected(column, invalid_value):
    data = generate_data(rows=50)
    data[column] = data[column].astype(object)
    data.loc[0, column] = invalid_value

    assert not validate_data(data)["passed"]


def test_missing_column_is_rejected():
    data = generate_data(rows=50).drop(columns=["carrier"])
    assert not validate_data(data)["passed"]


def test_unexpected_column_is_rejected():
    data = generate_data(rows=50)
    data["actual_delivery_days"] = 4

    assert not validate_data(data)["passed"]


def test_duplicate_order_is_rejected():
    data = generate_data(rows=50)
    data.loc[1, "order_id"] = data.loc[0, "order_id"]

    assert not validate_data(data)["passed"]


def test_missing_value_is_rejected():
    data = generate_data(rows=50)
    data.loc[0, "distance_km"] = np.nan

    assert not validate_data(data)["passed"]


def test_empty_dataset_is_rejected():
    data = generate_data(rows=1).iloc[:0]
    assert not validate_data(data)["passed"]