import numpy as np
import pandas as pd

from cooling_load.preprocessing import align_to_frequency, numeric_columns, preprocess_sensor_data


def _frame(timestamps, building="A", **values):
    frame = pd.DataFrame({"timestamp": timestamps, "building_id": building})
    for column in [
        "cooling_load_kwh",
        "outdoor_temperature_c",
        "relative_humidity_pct",
        "chilled_water_supply_c",
        "chilled_water_return_c",
        "chilled_water_flow_m3h",
        "active_chillers",
        "occupancy_proxy",
    ]:
        frame[column] = values.get(column, np.arange(len(timestamps), dtype=float) + 1)
    return frame


def test_numeric_columns_exclude_keys(config):
    columns = numeric_columns(config.data)
    assert "timestamp" not in columns and "building_id" not in columns
    assert "cooling_load_kwh" in columns


def test_alignment_creates_missing_hours_and_limits_forward_fill(config):
    times = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 06:00"], utc=True)
    aligned = align_to_frequency(_frame(times), config.data, max_ffill_steps=2)
    assert len(aligned) == 7
    # Sensors are carried forward for at most two hours, the target never.
    temperature = aligned["outdoor_temperature_c"]
    assert temperature.iloc[:3].eq(1.0).all()
    assert temperature.iloc[3:6].isna().all()
    assert temperature.iloc[6] == 2.0
    assert aligned["cooling_load_kwh"].iloc[1:6].isna().all()


def test_alignment_averages_sub_hourly_readings(config):
    times = pd.to_datetime(["2025-01-01 00:10", "2025-01-01 00:40"], utc=True)
    frame = _frame(times, cooling_load_kwh=[10.0, 20.0])
    aligned = align_to_frequency(frame, config.data)
    assert len(aligned) == 1
    assert aligned["cooling_load_kwh"].iloc[0] == 15.0
    assert aligned["timestamp"].iloc[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")


def test_alignment_handles_mixed_offsets_chronologically(config):
    # 08:00+07:00 is 01:00 UTC, i.e. after 00:30 UTC even though it sorts first as text.
    frame = _frame(["2025-01-01T08:00:00+07:00", "2025-01-01T00:30:00+00:00"])
    aligned = align_to_frequency(frame, config.data)
    assert aligned["timestamp"].tolist() == list(
        pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00"], utc=True)
    )


def test_negative_target_becomes_missing(config):
    times = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    frame = _frame(times, cooling_load_kwh=[5.0, -1.0, 7.0, 8.0])
    clean = preprocess_sensor_data(frame, config.data)
    assert np.isnan(clean["cooling_load_kwh"].iloc[1])
    assert clean["cooling_load_kwh"].notna().sum() == 3


def test_duplicate_keys_keep_last_value(config):
    times = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:00"], utc=True)
    frame = _frame(times, cooling_load_kwh=[1.0, 9.0])
    aligned = align_to_frequency(frame, config.data)
    assert aligned["cooling_load_kwh"].tolist() == [9.0]


def test_clip_bounds_come_from_the_training_period_only(config):
    from cooling_load.preprocessing import apply_clip_bounds, fit_clip_bounds

    times = pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC")
    flow = np.r_[np.full(70, 10.0), np.full(30, 500.0)]
    frame = _frame(times, chilled_water_flow_m3h=flow)
    bounds = fit_clip_bounds(frame, config.data, (0.0, 1.0), fit_fraction=0.7)
    # The last 30 hours (validation/test) must not widen the bounds.
    assert bounds["A"]["chilled_water_flow_m3h"] == [10.0, 10.0]
    clipped = apply_clip_bounds(frame, config.data, bounds)
    assert clipped["chilled_water_flow_m3h"].max() == 10.0
    # Unknown buildings pass through unchanged.
    other = apply_clip_bounds(frame.assign(building_id="Z"), config.data, bounds)
    assert other["chilled_water_flow_m3h"].max() == 500.0
