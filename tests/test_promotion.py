import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor

import cooling_load.modeling as modeling
from cooling_load.artifacts import load_bundle
from cooling_load.config import load_config
from cooling_load.evaluation import seasonal_naive_predictions
from cooling_load.pipeline import run_feature_engineering, run_preprocessing, run_training
from cooling_load.synthetic import generate_synthetic_data

ROOT = Path(__file__).resolve().parents[1]


def _project(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "base.yaml", tmp_path / "configs" / "base.yaml")
    config = load_config(tmp_path / "configs" / "base.yaml")
    raw = generate_synthetic_data(periods=24 * 30, buildings=("A", "B"))
    featured = run_feature_engineering(config, run_preprocessing(config, raw))
    return config, featured


def _only(monkeypatch, name, estimator):
    monkeypatch.setattr(modeling, "candidate_models", lambda random_state=42: {name: estimator})


def test_seasonal_naive_uses_existing_lag_features():
    frame = pd.DataFrame({"y_lag_24": [1.0, 2.0], "y_lag_168": [3.0, np.nan]})
    predictions = seasonal_naive_predictions(frame, "y", [24, 168])
    assert list(predictions) == ["seasonal_lag_24", "seasonal_lag_168"]
    assert predictions["seasonal_lag_24"].tolist() == [1.0, 2.0]


def test_good_model_is_promoted_and_carries_clip_bounds(tmp_path, monkeypatch):
    config, featured = _project(tmp_path)
    _only(monkeypatch, "extra_trees", ExtraTreesRegressor(n_estimators=30, random_state=0))

    result = run_training(config, featured)

    assert result["promoted"] is True, result["promotion"]
    assert result["model_path"] == config.path("model")
    bundle = load_bundle(config.path("model"))
    assert set(bundle.sensor_clip_bounds) == {"A", "B"}
    assert bundle.library_versions["scikit-learn"]
    metrics = json.loads(config.path("metrics").read_text())
    assert metrics["promotion"]["candidate_rmse"] < min(
        metrics["promotion"]["baseline_rmse"].values()
    )


def test_worse_model_never_replaces_the_champion(tmp_path, monkeypatch):
    config, featured = _project(tmp_path)
    _only(monkeypatch, "extra_trees", ExtraTreesRegressor(n_estimators=30, random_state=0))
    run_training(config, featured)
    champion_bytes = config.path("model").read_bytes()

    _only(monkeypatch, "median_baseline", DummyRegressor(strategy="median"))
    result = run_training(config, featured)

    assert result["promoted"] is False
    assert "baseline" in result["promotion"]["reason"]
    assert config.path("model").read_bytes() == champion_bytes
    assert load_bundle(config.path("candidate_model")).model_name == "median_baseline"


def test_gate_can_be_disabled(tmp_path, monkeypatch):
    config, featured = _project(tmp_path)
    config.raw["promotion"]["enabled"] = False
    _only(monkeypatch, "median_baseline", DummyRegressor(strategy="median"))
    assert run_training(config, featured)["promoted"] is True
