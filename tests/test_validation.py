import pytest

from cooling_load.config import load_config
from cooling_load.synthetic import generate_synthetic_data
from cooling_load.validation import DataValidationError, validate_raw_data


def test_validation_accepts_canonical_dataset():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=48, buildings=("A",))
    report = validate_raw_data(frame, config.data)
    assert report.rows == len(frame)
    assert report.duplicate_keys > 0


def test_validation_rejects_missing_required_column():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=24, buildings=("A",)).drop(columns=["building_id"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_raw_data(frame, config.data)


def test_validation_rejects_column_without_numbers():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=24, buildings=("A",))
    frame["active_chillers"] = "unknown"
    with pytest.raises(DataValidationError, match="active_chillers"):
        validate_raw_data(frame, config.data)


def test_validation_rejects_invalid_timestamps():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=24, buildings=("A",))
    frame["timestamp"] = frame["timestamp"].astype(str)
    frame.loc[frame.index[0], "timestamp"] = "not-a-date"
    with pytest.raises(DataValidationError, match="invalid timestamps"):
        validate_raw_data(frame, config.data)


def test_validation_names_the_configured_entity_column():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=24, buildings=("A",))
    frame.loc[frame.index[0], "building_id"] = None
    with pytest.raises(DataValidationError, match="building_id contains missing values"):
        validate_raw_data(frame, config.data)


def test_validation_rejects_empty_dataset():
    config = load_config("configs/base.yaml")
    frame = generate_synthetic_data(periods=24, buildings=("A",)).iloc[0:0]
    with pytest.raises(DataValidationError, match="empty"):
        validate_raw_data(frame, config.data)
