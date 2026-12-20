import math
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

import cooling_load.api.app as app_module
from cooling_load.api.app import app
from cooling_load.artifacts import save_bundle


@pytest.fixture()
def no_s3(monkeypatch):
    for name in ("MODEL_S3_URI", "MODEL_SHA256", "MODEL_CACHE_PATH"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def client_with_model(monkeypatch, tmp_path, trained_bundle, no_s3):
    model_path = save_bundle(trained_bundle, tmp_path / "champion.joblib")
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        yield client


def _payload(history, building="A"):
    rows = history.assign(building_id=building)
    rows["timestamp"] = rows["timestamp"].map(lambda value: value.isoformat())
    records = rows.to_dict(orient="records")
    return {
        "observations": [
            {
                key: (None if isinstance(value, float) and math.isnan(value) else value)
                for key, value in record.items()
            }
            for record in records
        ]
    }


def test_liveness_and_missing_model_readiness(monkeypatch, tmp_path, no_s3):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing-model.joblib"))
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "alive"}
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["detail"] == "Model artifact is not loaded."
        assert client.post("/forecast", json={"observations": []}).status_code in {422, 503}


def test_ready_and_model_info_with_model(client_with_model):
    assert client_with_model.get("/health/ready").json() == {"status": "ready"}
    info = client_with_model.get("/model-info").json()
    assert info["model_name"] == "test-model"
    assert info["feature_count"] > 0


def test_forecast_endpoint_returns_prediction(client_with_model, history):
    response = client_with_model.post("/forecast", json=_payload(history))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["building_id"] == "A"
    assert body["cooling_load_kwh"] >= 0
    assert body["forecast_horizon_hours"] == 3


def test_forecast_rejects_unknown_building(client_with_model, history):
    response = client_with_model.post("/forecast", json=_payload(history, building="ZZZ"))
    assert response.status_code == 422
    assert "Unknown building" in response.json()["detail"]


def test_forecast_rejects_too_short_and_too_long_history(client_with_model, history):
    short = _payload(history.tail(10))
    assert client_with_model.post("/forecast", json=short).status_code == 422
    long = _payload(history)
    long["observations"] = long["observations"] * 10
    assert client_with_model.post("/forecast", json=long).status_code == 422


def test_model_info_reports_nan_metric_as_null(monkeypatch, tmp_path, trained_bundle, no_s3):
    nan_bundle = replace(trained_bundle, metrics={"r2": float("nan")})
    model_path = save_bundle(nan_bundle, tmp_path / "nan.joblib")
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["metrics"] == {"r2": None}


def test_s3_model_without_checksum_refuses_to_start(monkeypatch, tmp_path, no_s3):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "champion.joblib"))
    monkeypatch.setenv("MODEL_S3_URI", "s3://bucket/models/v1/champion.joblib")
    with pytest.raises(RuntimeError, match="MODEL_SHA256"):
        with TestClient(app):
            pass


def test_s3_model_downloads_to_cache_path_with_checksum(
    monkeypatch, tmp_path, trained_bundle, no_s3
):
    source = save_bundle(trained_bundle, tmp_path / "published.joblib")
    cache = tmp_path / "cache" / "champion.joblib"
    calls = {}

    def fake_download(uri, destination, profile=None, expected_sha256=None):
        calls.update(uri=uri, destination=destination, sha=expected_sha256)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        return destination

    monkeypatch.setattr(app_module, "download_model_bundle", fake_download)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "read-only" / "champion.joblib"))
    monkeypatch.setenv("MODEL_CACHE_PATH", str(cache))
    monkeypatch.setenv("MODEL_S3_URI", "s3://bucket/models/v1/champion.joblib")
    monkeypatch.setenv("MODEL_SHA256", "abc123")
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
    assert calls == {
        "uri": "s3://bucket/models/v1/champion.joblib",
        "destination": cache,
        "sha": "abc123",
    }


def test_model_built_with_other_scikit_learn_is_refused(
    monkeypatch, tmp_path, trained_bundle, no_s3
):
    versions = {**trained_bundle.library_versions, "scikit-learn": "0.0.1"}
    model_path = save_bundle(
        replace(trained_bundle, library_versions=versions), tmp_path / "old.joblib"
    )
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with pytest.raises(RuntimeError, match="scikit-learn"):
        with TestClient(app):
            pass
