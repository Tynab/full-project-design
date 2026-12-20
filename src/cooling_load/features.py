"""Leakage-safe feature engineering for multi-building forecasting."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from cooling_load.config import DataConfig, FeatureConfig


class CoolingLoadFeatureBuilder:
    def __init__(self, data: DataConfig, features: FeatureConfig):
        self.data = data
        self.features = features

    def transform(self, frame: pd.DataFrame, drop_incomplete: bool = True) -> pd.DataFrame:
        timestamp = self.data.timestamp_column
        entity = self.data.entity_column
        target = self.data.target_column
        horizon = self.features.forecast_horizon_hours
        result = frame.copy()
        # Parse before sorting: string timestamps with different offsets do not
        # sort chronologically, and lags are row shifts inside each building.
        result[timestamp] = pd.to_datetime(result[timestamp], utc=True)
        result = result.sort_values([entity, timestamp])

        dt = result[timestamp].dt.tz_convert(self.features.calendar_timezone).dt
        result["hour_sin"] = np.sin(2 * np.pi * dt.hour / 24)
        result["hour_cos"] = np.cos(2 * np.pi * dt.hour / 24)
        result["dow_sin"] = np.sin(2 * np.pi * dt.dayofweek / 7)
        result["dow_cos"] = np.cos(2 * np.pi * dt.dayofweek / 7)
        result["month_sin"] = np.sin(2 * np.pi * (dt.month - 1) / 12)
        result["month_cos"] = np.cos(2 * np.pi * (dt.month - 1) / 12)
        result["is_weekend"] = (dt.dayofweek >= 5).astype(int)

        grouped_target = result.groupby(entity, sort=False)[target]
        for lag in sorted(set(self.features.target_lags) | {horizon}):
            result[f"{target}_lag_{lag}"] = grouped_target.shift(lag)
        shifted = grouped_target.shift(horizon).groupby(result[entity], sort=False)
        for window in self.features.rolling_windows:
            min_periods = max(2, window // 3)
            rolling = shifted.rolling(window, min_periods=min_periods)
            result[f"{target}_mean_{window}"] = rolling.mean().droplevel(0)
            result[f"{target}_std_{window}"] = rolling.std().droplevel(0)

        for column in self.features.sensor_columns:
            result[f"{column}_lag_{horizon}"] = result.groupby(entity, sort=False)[column].shift(
                horizon
            )

        supply = f"chilled_water_supply_c_lag_{horizon}"
        returned = f"chilled_water_return_c_lag_{horizon}"
        flow = f"chilled_water_flow_m3h_lag_{horizon}"
        if {supply, returned}.issubset(result.columns):
            result["water_temperature_delta_c"] = result[returned] - result[supply]
        if {flow, "water_temperature_delta_c"}.issubset(result.columns):
            result["thermal_load_proxy"] = result[flow] * result["water_temperature_delta_c"]

        entity_dummies = pd.get_dummies(result[entity], prefix="building", dtype=int)
        result = pd.concat([result, entity_dummies], axis=1)
        if drop_incomplete:
            required = [f"{target}_lag_{max(self.features.target_lags)}"]
            result = result.dropna(subset=required)
        return result.reset_index(drop=True)

    def metadata(self) -> dict[str, object]:
        return {"data": asdict(self.data), "features": asdict(self.features)}


CALENDAR_FEATURES = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
)
HVAC_FEATURES = ("water_temperature_delta_c", "thermal_load_proxy")
BUILDING_PREFIX = "building_"


def model_feature_columns(
    frame: pd.DataFrame, data: DataConfig, features: FeatureConfig
) -> list[str]:
    """Return the columns known ``forecast_horizon_hours`` before the target hour.

    This is an allow-list on purpose. The raw sensor columns of a row describe
    the same hour as its target; at forecast time they do not exist yet, so the
    API leaves them empty. Any column the feature builder did not derive from
    lagged data (raw sensors, extra source columns) is therefore never a feature.
    """

    target = data.target_column
    horizon = features.forecast_horizon_hours
    allowed = set(CALENDAR_FEATURES) | set(HVAC_FEATURES)
    allowed |= {f"{target}_lag_{lag}" for lag in set(features.target_lags) | {horizon}}
    for window in features.rolling_windows:
        allowed |= {f"{target}_mean_{window}", f"{target}_std_{window}"}
    allowed |= {f"{column}_lag_{horizon}" for column in features.sensor_columns}
    return [
        column
        for column in frame.columns
        if column in allowed
        or (column != data.entity_column and str(column).startswith(BUILDING_PREFIX))
    ]
