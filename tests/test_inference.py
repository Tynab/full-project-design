import pandas as pd
import pytest


def test_service_builds_future_row_and_predicts(service, history):
    observations = history.to_dict(orient="records")
    response = service.forecast(observations)
    assert response["forecast_horizon_hours"] == 3
    assert response["cooling_load_kwh"] >= 0
    assert response["building_id"] == "A"
    assert pd.Timestamp(response["forecast_timestamp"]) == history["timestamp"].iloc[
        -1
    ] + pd.Timedelta(hours=3)


def _engineered_row(service, history):
    """Run the service's feature path and return the row it predicts from."""
    captured = {}
    original = service.bundle.clusterer.transform

    def spy(frame):
        captured["row"] = frame.copy()
        return original(frame)

    service.bundle.clusterer.transform = spy
    try:
        service.forecast(history.to_dict(orient="records"))
    finally:
        service.bundle.clusterer.transform = original
    return captured["row"].iloc[0]


def test_missing_hours_do_not_shift_lag_features(service, history):
    # Drop two hours in the middle of the request. The 24-hour lag of the
    # forecast row must still be the value from exactly 24 hours earlier.
    gapped = history.drop(history.index[-10:-8])
    row = _engineered_row(service, gapped)
    expected_time = row["timestamp"] - pd.Timedelta(hours=24)
    expected = history.set_index("timestamp").loc[expected_time, "cooling_load_kwh"]
    assert row["cooling_load_kwh_lag_24"] == pytest.approx(expected)


def test_unaligned_timestamps_are_binned_like_training(service, history):
    shifted = history.assign(timestamp=history["timestamp"] + pd.Timedelta(minutes=10))
    response = service.forecast(shifted.to_dict(orient="records"))
    expected = history["timestamp"].iloc[-1] + pd.Timedelta(hours=3)
    assert pd.Timestamp(response["forecast_timestamp"]) == expected


def test_unknown_building_is_rejected(service, history):
    with pytest.raises(ValueError, match="Unknown building 'ZZZ'"):
        service.forecast(history.assign(building_id="ZZZ").to_dict(orient="records"))


def test_request_with_two_buildings_is_rejected(service, history):
    mixed = history.copy()
    mixed.loc[mixed.index[0], "building_id"] = "B"
    with pytest.raises(ValueError, match="exactly one building"):
        service.forecast(mixed.to_dict(orient="records"))


def test_known_buildings_come_from_training_dummies(service):
    assert service.known_buildings == {"A", "B"}


def test_history_spanning_too_long_is_rejected(service, history):
    spread = history.head(30).copy()
    spread["timestamp"] = pd.date_range("1990-01-01", periods=30, freq="365D", tz="UTC")
    with pytest.raises(ValueError, match="span"):
        service.forecast(spread.to_dict(orient="records"))


def test_service_clips_sensors_with_training_bounds(service, history):
    bounds = service.clip_bounds["A"]["chilled_water_flow_m3h"]
    spiked = history.copy()
    spiked.loc[spiked.index[-1], "chilled_water_flow_m3h"] = 1e6
    row = _engineered_row(service, spiked)
    assert row["chilled_water_flow_m3h_lag_3"] == pytest.approx(bounds[1])
