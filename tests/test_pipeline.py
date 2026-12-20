import shutil
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor

import cooling_load.modeling as modeling
from cooling_load.artifacts import load_bundle
from cooling_load.config import load_config
from cooling_load.features import CoolingLoadFeatureBuilder
from cooling_load.pipeline import run_training
from cooling_load.preprocessing import preprocess_sensor_data
from cooling_load.synthetic import generate_synthetic_data

ROOT = Path(__file__).resolve().parents[1]


def test_training_skips_hours_without_ground_truth(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "base.yaml", tmp_path / "configs" / "base.yaml")
    config = load_config(tmp_path / "configs" / "base.yaml")
    monkeypatch.setattr(
        modeling,
        "candidate_models",
        lambda random_state=42: {"median_baseline": DummyRegressor(strategy="median")},
    )

    raw = generate_synthetic_data(periods=24 * 20, buildings=("A", "B"))
    raw.loc[raw.sample(40, random_state=1).index, "cooling_load_kwh"] = np.nan
    clean = preprocess_sensor_data(raw, config.data)
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean)
    assert featured["cooling_load_kwh"].isna().any()

    result = run_training(config, featured)

    assert result["test_predictions"]["cooling_load_kwh"].notna().all()
    assert np.isfinite(result["test_metrics"]["rmse"])
    bundle = load_bundle(result["model_path"])
    assert bundle.model_name == "median_baseline"
    assert (tmp_path / "reports" / "metrics.json").exists()
    # A median predictor loses to "same hour yesterday": it must not become champion.
    assert result["promoted"] is False
    assert result["model_path"] == config.path("candidate_model")
    assert not config.path("model").exists()
