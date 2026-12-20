import hashlib
from datetime import UTC, datetime

import pytest

from cooling_load.artifacts import ModelBundle
from cooling_load.registry import (
    download_model_bundle,
    model_version,
    parse_s3_uri,
    publish_model_bundle,
)


class FakeS3Client:
    def __init__(self):
        self.uploads = []
        self.objects = []

    def upload_file(self, filename, bucket, key, ExtraArgs):
        self.uploads.append((filename, bucket, key, ExtraArgs))

    def put_object(self, **kwargs):
        self.objects.append(kwargs)


def test_parse_s3_uri():
    assert parse_s3_uri("s3://models/cooling/v1/model.joblib") == (
        "models",
        "cooling/v1/model.joblib",
    )


def test_publish_uses_versioned_key_and_latest_pointer(tmp_path):
    artifact = tmp_path / "champion.joblib"
    artifact.write_bytes(b"model-data")
    bundle = ModelBundle(
        model=None,
        clusterer=None,
        feature_columns=("a", "b"),
        project_config={},
        metrics={"rmse": 1.5},
        model_name="extra-trees",
        created_at=datetime(2026, 8, 28, tzinfo=UTC).isoformat(),
    )
    fake = FakeS3Client()
    published = publish_model_bundle(
        artifact,
        bundle,
        bucket="model-bucket",
        prefix="cooling/models",
        client=fake,
    )
    assert model_version(bundle) in published.model_uri
    assert fake.uploads[0][2].endswith("/champion.joblib")
    assert {item["Key"] for item in fake.objects} == {
        f"cooling/models/{model_version(bundle)}/metadata.json",
        "cooling/models/latest.json",
    }


class FakeDownloadClient:
    def __init__(self, payload: bytes):
        self.payload = payload

    def download_file(self, bucket, key, filename):
        with open(filename, "wb") as stream:
            stream.write(self.payload)


def test_parse_s3_uri_rejects_other_schemes():
    with pytest.raises(ValueError, match="Invalid S3 URI"):
        parse_s3_uri("https://example.com/model.joblib")
    with pytest.raises(ValueError, match="Invalid S3 URI"):
        parse_s3_uri("s3://bucket-only")


def test_download_verifies_checksum_and_replaces_atomically(tmp_path):
    payload = b"model-bytes"
    target = tmp_path / "models" / "champion.joblib"
    expected = hashlib.sha256(payload).hexdigest()
    result = download_model_bundle(
        "s3://bucket/key/champion.joblib",
        target,
        expected_sha256=expected,
        client=FakeDownloadClient(payload),
    )
    assert result == target and target.read_bytes() == payload
    assert not target.with_suffix(".joblib.partial").exists()


def test_download_with_wrong_checksum_keeps_existing_model(tmp_path):
    target = tmp_path / "champion.joblib"
    target.write_bytes(b"old-model")
    with pytest.raises(IOError, match="Checksum verification failed"):
        download_model_bundle(
            "s3://bucket/key/champion.joblib",
            target,
            expected_sha256="0" * 64,
            client=FakeDownloadClient(b"tampered"),
        )
    assert target.read_bytes() == b"old-model"
    assert not target.with_suffix(".joblib.partial").exists()
