"""FastAPI application factory and endpoints."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from cooling_load import __version__
from cooling_load.api.schemas import ForecastRequest, ForecastResponse, ModelInfoResponse
from cooling_load.api.service import ForecastService
from cooling_load.artifacts import ModelBundle, library_mismatches, load_bundle
from cooling_load.registry import download_model_bundle

MODEL_NOT_LOADED = "Model artifact is not loaded."
logger = logging.getLogger(__name__)


def _resolve_model_path() -> Path:
    """Return the local model file, downloading it from S3 first when configured.

    A joblib bundle is a pickle: loading it runs code. An S3 download is
    therefore only accepted together with the SHA-256 published next to it.
    The download goes to ``MODEL_CACHE_PATH`` (default: ``MODEL_PATH``) so a
    read-only ``models/`` mount keeps working.
    """

    model_path = Path(os.getenv("MODEL_PATH", "models/champion.joblib"))
    model_s3_uri = os.getenv("MODEL_S3_URI")
    if not model_s3_uri:
        return model_path

    expected_sha256 = os.getenv("MODEL_SHA256")
    if not expected_sha256:
        raise RuntimeError(
            "MODEL_S3_URI is set but MODEL_SHA256 is empty. Copy the sha256 value "
            "from the model's metadata.json so the downloaded artifact can be verified."
        )
    cache_path = Path(os.getenv("MODEL_CACHE_PATH") or model_path)
    return download_model_bundle(
        model_s3_uri,
        cache_path,
        profile=os.getenv("AWS_PROFILE") or None,
        expected_sha256=expected_sha256,
    )


def _load_checked_bundle(model_path: Path) -> ModelBundle:
    """Load the bundle and refuse to serve it with incompatible libraries."""

    bundle = load_bundle(model_path)
    errors, warnings = library_mismatches(bundle)
    for message in warnings:
        logger.warning("Model library check: %s", message)
    if errors:
        raise RuntimeError(
            "The model bundle was built with incompatible library versions: "
            + "; ".join(errors)
            + ". Rebuild the image from the lock file or retrain the model."
        )
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = _resolve_model_path()
    app.state.forecast_service = (
        ForecastService(_load_checked_bundle(model_path)) if model_path.exists() else None
    )
    yield


app = FastAPI(title="Cooling Load Forecasting API", version=__version__, lifespan=lifespan)


def _service(request: Request) -> ForecastService:
    service = getattr(request.app.state, "forecast_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail=MODEL_NOT_LOADED)
    return service


@app.get("/health/live")
def liveness() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def readiness(request: Request) -> dict[str, str]:
    _service(request)
    return {"status": "ready"}


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    bundle = _service(request).bundle
    return ModelInfoResponse(
        model_name=bundle.model_name,
        created_at=bundle.created_at,
        metrics=bundle.metrics,
        feature_count=len(bundle.feature_columns),
    )


@app.post("/forecast", response_model=ForecastResponse)
def forecast(payload: ForecastRequest, request: Request) -> ForecastResponse:
    service = _service(request)
    try:
        observations = [item.model_dump() for item in payload.observations]
        return ForecastResponse(**service.forecast(observations))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
