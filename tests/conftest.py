"""Shared fixtures: a small trained bundle built from synthetic data."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.ensemble import ExtraTreesRegressor

from cooling_load.api.service import ForecastService
from cooling_load.artifacts import ModelBundle, create_bundle
from cooling_load.clustering import OperatingRegimeClusterer
from cooling_load.config import ProjectConfig, load_config
from cooling_load.features import CoolingLoadFeatureBuilder, model_feature_columns
from cooling_load.modeling import build_pipeline
from cooling_load.preprocessing import preprocess_sensor_data
from cooling_load.synthetic import generate_synthetic_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config() -> ProjectConfig:
    return load_config(ROOT / "configs" / "base.yaml")


@pytest.fixture(scope="session")
def clean_frame(config):
    raw = generate_synthetic_data(periods=300, buildings=("A", "B"))
    return preprocess_sensor_data(raw, config.data)


@pytest.fixture(scope="session")
def trained_bundle(config, clean_frame) -> ModelBundle:
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean_frame)
    clusterer = OperatingRegimeClusterer(config.clustering.features, n_clusters=4)
    featured = clusterer.fit_transform(featured, "cooling_load_kwh_lag_3")
    columns = model_feature_columns(featured, config.data)
    model = build_pipeline(columns, ExtraTreesRegressor(n_estimators=10, random_state=1))
    model.fit(featured[columns], featured[config.data.target_column])
    return create_bundle(model, clusterer, columns, config.raw, {"rmse": 1.0}, "test-model")


@pytest.fixture(scope="session")
def service(trained_bundle) -> ForecastService:
    return ForecastService(trained_bundle)


@pytest.fixture()
def history(clean_frame):
    """200 hourly observations of building A, oldest first."""
    frame = clean_frame[clean_frame.building_id.eq("A")].sort_values("timestamp").tail(200)
    return frame.reset_index(drop=True)
