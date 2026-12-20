import json
import shutil
from pathlib import Path

import pytest

from cooling_load.config import load_config
from cooling_load.ingestion import ingest_dataset
from cooling_load.ingestion.s3 import _safe_destination
from cooling_load.synthetic import generate_synthetic_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def project(tmp_path):
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "base.yaml", tmp_path / "configs" / "base.yaml")
    return tmp_path


def test_local_ingestion_writes_manifest_with_checksum(project):
    config = load_config(project / "configs" / "base.yaml")
    raw_path = config.path("raw_data")
    raw_path.parent.mkdir(parents=True)
    generate_synthetic_data(periods=24, buildings=("A",)).to_csv(raw_path, index=False)

    result = ingest_dataset(config)

    assert result.mode == "local"
    assert result.files == (raw_path,)
    manifest = json.loads(result.manifest.read_text())
    assert manifest["status"] == "completed"
    assert len(manifest["files"][0]["sha256"]) == 64


def test_local_ingestion_explains_missing_source(project):
    config = load_config(project / "configs" / "base.yaml")
    with pytest.raises(FileNotFoundError, match="make sample"):
        ingest_dataset(config)


def test_unknown_ingestion_mode_is_rejected(project):
    config = load_config(project / "configs" / "base.yaml")
    config.raw["ingestion"]["mode"] = "ftp"
    with pytest.raises(ValueError, match="Unsupported ingestion mode"):
        ingest_dataset(config)


def test_s3_keys_cannot_escape_the_raw_directory(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    assert _safe_destination(root, "raw/2025/a.csv", "raw/") == (root / "2025" / "a.csv").resolve()
    with pytest.raises(ValueError):
        _safe_destination(root, "raw/../../etc/passwd.csv", "raw/")


def test_s3_prefix_without_trailing_slash_does_not_match_siblings(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    assert _safe_destination(root, "raw/a.csv", "raw") == (root / "a.csv").resolve()
    with pytest.raises(ValueError, match="outside prefix"):
        _safe_destination(root, "raw-old/a.csv", "raw")
