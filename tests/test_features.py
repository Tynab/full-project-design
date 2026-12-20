import numpy as np
import pandas as pd

from cooling_load.config import load_config
from cooling_load.features import CoolingLoadFeatureBuilder
from cooling_load.preprocessing import preprocess_sensor_data
from cooling_load.synthetic import generate_synthetic_data


def test_lag_features_do_not_use_current_target():
    config = load_config("configs/base.yaml")
    raw = generate_synthetic_data(periods=220, buildings=("A",))
    clean = preprocess_sensor_data(raw, config.data)
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean)
    source = clean.set_index("timestamp")["cooling_load_kwh"]
    row = featured.iloc[-1]
    expected = source.loc[row["timestamp"] - pd.Timedelta(hours=3)]
    assert row["cooling_load_kwh_lag_3"] == expected


def test_feature_builder_creates_cyclical_and_hvac_features():
    config = load_config("configs/base.yaml")
    raw = generate_synthetic_data(periods=220, buildings=("A",))
    clean = preprocess_sensor_data(raw, config.data)
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean)
    assert {"hour_sin", "hour_cos", "water_temperature_delta_c", "thermal_load_proxy"}.issubset(
        featured.columns
    )


def test_rolling_features_match_a_direct_computation():
    config = load_config("configs/base.yaml")
    raw = generate_synthetic_data(periods=260, buildings=("A", "B"))
    clean = preprocess_sensor_data(raw, config.data)
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(
        clean, drop_incomplete=False
    )
    for building, group in clean.groupby("building_id"):
        shifted = group.sort_values("timestamp")["cooling_load_kwh"].shift(3)
        expected_mean = shifted.rolling(24, min_periods=8).mean().to_numpy()
        expected_std = shifted.rolling(24, min_periods=8).std().to_numpy()
        actual = featured[featured.building_id.eq(building)].sort_values("timestamp")
        np.testing.assert_allclose(actual["cooling_load_kwh_mean_24"], expected_mean)
        np.testing.assert_allclose(actual["cooling_load_kwh_std_24"], expected_std)


def test_feature_builder_parses_timestamps_before_sorting():
    config = load_config("configs/base.yaml")
    raw = generate_synthetic_data(periods=200, buildings=("A",)).drop_duplicates(
        ["timestamp", "building_id"]
    )
    clean = preprocess_sensor_data(raw, config.data)
    # Same instants written in two offsets: text order differs from time order.
    as_text = clean.copy()
    as_text["timestamp"] = [
        value.tz_convert("Asia/Ho_Chi_Minh").isoformat() if index % 2 else value.isoformat()
        for index, value in enumerate(clean["timestamp"])
    ]
    builder = CoolingLoadFeatureBuilder(config.data, config.features)
    from_text = builder.transform(as_text)
    from_datetime = builder.transform(clean)
    pd.testing.assert_series_equal(
        from_text["cooling_load_kwh_lag_3"], from_datetime["cooling_load_kwh_lag_3"]
    )


def test_calendar_features_follow_the_local_clock():
    from dataclasses import replace

    config = load_config("configs/base.yaml")
    raw = generate_synthetic_data(periods=220, buildings=("A",))
    clean = preprocess_sensor_data(raw, config.data)
    local = replace(config.features, calendar_timezone="Asia/Hong_Kong")
    utc_rows = CoolingLoadFeatureBuilder(config.data, config.features).transform(
        clean, drop_incomplete=False
    )
    hk_rows = CoolingLoadFeatureBuilder(config.data, local).transform(clean, drop_incomplete=False)
    # Friday 17:00 UTC is Saturday 01:00 in Hong Kong.
    moment = pd.Timestamp("2025-01-03 17:00", tz="UTC")
    assert utc_rows.loc[utc_rows.timestamp.eq(moment), "is_weekend"].item() == 0
    assert hk_rows.loc[hk_rows.timestamp.eq(moment), "is_weekend"].item() == 1
    # Lags are untouched by the calendar time zone.
    pd.testing.assert_series_equal(
        utc_rows["cooling_load_kwh_lag_3"], hk_rows["cooling_load_kwh_lag_3"]
    )
