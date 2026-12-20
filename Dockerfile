# Digest pinned for reproducible builds; Dependabot (docker) proposes updates.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/champion.joblib

WORKDIR /app

RUN addgroup --system app && adduser --system --ingroup app app

# Exact versions with hashes: the model bundle is a pickle and must be loaded
# with the library versions it was trained with. Regenerate with `make lock`.
COPY requirements-api.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements-api.lock

COPY configs configs
COPY src src
COPY models models

# Source stays owned by root; only the model directory is writable by the app
# user (for an S3 download when no MODEL_CACHE_PATH is set).
RUN chown -R app:app /app/models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready')"

CMD ["uvicorn", "cooling_load.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
