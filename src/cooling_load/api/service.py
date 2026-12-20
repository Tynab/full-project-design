"""Inference service that reuses training-time feature logic."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cooling_load.artifacts import ModelBundle
from cooling_load.config import ClusteringConfig, DataConfig, feature_config_from_dict
from cooling_load.features import BUILDING_PREFIX, CoolingLoadFeatureBuilder
from cooling_load.preprocessing import align_to_frequency, apply_clip_bounds

# 168 hours feed the longest lag; eight weeks bounds the work one request can
# cause. The span matters as much as the count: alignment creates one row per
# hour between the first and the last observation.
MAX_HISTORY_HOURS = 24 * 7 * 8


@dataclass
class ForecastService:
    bundle: ModelBundle

    def __post_init__(self) -> None:
        raw = self.bundle.project_config
        data = raw["data"]
        features = raw["features"]
        self.data_config = DataConfig(
            timestamp_column=data["timestamp_column"],
            entity_column=data["entity_column"],
            target_column=data["target_column"],
            frequency=data["frequency"],
            required_columns=tuple(data["required_columns"]),
        )
        self.feature_config = feature_config_from_dict(features)
        clustering = raw["clustering"]
        self.clustering_config = ClusteringConfig(
            n_clusters=int(clustering["n_clusters"]), features=tuple(clustering["features"])
        )
        self.feature_builder = CoolingLoadFeatureBuilder(self.data_config, self.feature_config)
        self.max_ffill_steps = int(raw.get("preprocessing", {}).get("max_ffill_steps", 3))
        # Training clipped sensors to these bounds; inference must do the same.
        self.clip_bounds = getattr(self.bundle, "sensor_clip_bounds", None)
        # One-hot columns created at training time tell us which buildings the
        # model has actually seen.
        self.known_buildings = frozenset(
            column.removeprefix(BUILDING_PREFIX)
            for column in self.bundle.feature_columns
            if column.startswith(BUILDING_PREFIX)
        )

    def forecast(self, observations: list[dict[str, object]]) -> dict[str, object]:
        frame = pd.DataFrame(observations)
        entity = self.data_config.entity_column
        timestamp = self.data_config.timestamp_column
        if frame.empty or frame[entity].nunique() != 1:
            raise ValueError("A request must contain observations for exactly one building.")
        building_id = str(frame[entity].iloc[0])
        if self.known_buildings and building_id not in self.known_buildings:
            raise ValueError(
                f"Unknown building '{building_id}'. The model was trained on: "
                f"{sorted(self.known_buildings)}."
            )
        frame[entity] = building_id
        times = pd.to_datetime(frame[timestamp], utc=True)
        span_hours = (times.max() - times.min()) / pd.Timedelta(hours=1)
        if span_hours > MAX_HISTORY_HOURS:
            raise ValueError(
                f"Observations span {span_hours:.0f} hours; the limit is {MAX_HISTORY_HOURS}."
            )
        # Same hourly grid as training: missing hours become explicit rows, so
        # a lag of 3 rows is always exactly 3 hours.
        frame = align_to_frequency(frame, self.data_config, self.max_ffill_steps)
        frame = apply_clip_bounds(frame, self.data_config, self.clip_bounds)
        horizon = self.feature_config.forecast_horizon_hours
        step = pd.Timedelta(self.data_config.frequency)
        last_timestamp = frame[timestamp].max()
        future_timestamps = [last_timestamp + step * offset for offset in range(1, horizon + 1)]
        future = pd.DataFrame(
            {timestamp: future_timestamps, entity: building_id},
            columns=frame.columns,
        ).astype(frame.dtypes.to_dict())
        future_timestamp = future_timestamps[-1]
        frame = pd.concat([frame, future], ignore_index=True)
        engineered = self.feature_builder.transform(frame, drop_incomplete=False)
        row = engineered.loc[engineered[timestamp] == future_timestamp].copy()
        if row.empty:
            raise ValueError("Unable to construct a forecast row from supplied observations.")
        # Training creates one dummy per known building. A single-building API
        # request naturally lacks the other dummy columns, so add them as zero.
        for column in self.bundle.feature_columns:
            if column.startswith(BUILDING_PREFIX) and column not in row:
                row[column] = 0
        row = self.bundle.clusterer.transform(row)
        missing_columns = sorted(set(self.bundle.feature_columns) - set(row.columns))
        if missing_columns:
            raise ValueError(f"Request cannot produce required model features: {missing_columns}")
        prediction = float(self.bundle.model.predict(row[list(self.bundle.feature_columns)])[0])
        return {
            "building_id": str(row[entity].iloc[0]),
            "forecast_timestamp": future_timestamp.to_pydatetime(),
            "forecast_horizon_hours": horizon,
            "cooling_load_kwh": max(0.0, prediction),
            "operating_regime": str(row["operating_regime"].iloc[0]),
            "model_name": self.bundle.model_name,
            "model_created_at": self.bundle.created_at,
        }
