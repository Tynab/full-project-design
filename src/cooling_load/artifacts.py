"""Versioned model bundle persisted as one deployable artifact."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib

# A joblib bundle is a pickle: it only loads reliably with the library versions
# it was written with. scikit-learn must match exactly; numpy and pandas must
# match on major.minor.
TRACKED_LIBRARIES = ("scikit-learn", "numpy", "pandas", "joblib")
EXACT_MATCH = frozenset({"scikit-learn"})
MINOR_MATCH = frozenset({"numpy", "pandas"})


@dataclass
class ModelBundle:
    model: Any
    clusterer: Any
    feature_columns: tuple[str, ...]
    project_config: dict[str, Any]
    metrics: dict[str, float]
    model_name: str
    created_at: str
    # Defaults keep bundles written before these fields existed loadable.
    sensor_clip_bounds: dict[str, dict[str, list[float]]] | None = None
    library_versions: dict[str, str] = field(default_factory=dict)


def installed_library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover - always installed here
            continue
    return versions


def library_mismatches(bundle: ModelBundle) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) comparing the bundle's libraries with this process."""

    recorded = getattr(bundle, "library_versions", None) or {}
    if not recorded:
        return [], ["The model bundle does not record library versions; it predates the check."]
    current = installed_library_versions()
    errors: list[str] = []
    warnings: list[str] = []
    for name, trained in recorded.items():
        running = current.get(name)
        if running is None or running == trained:
            continue
        message = f"{name}: model built with {trained}, running {running}"
        if name in EXACT_MATCH:
            errors.append(message)
        elif name in MINOR_MATCH and trained.split(".")[:2] != running.split(".")[:2]:
            errors.append(message)
        else:
            warnings.append(message)
    return errors, warnings


def create_bundle(
    model: Any,
    clusterer: Any,
    feature_columns: list[str],
    project_config: dict[str, Any],
    metrics: dict[str, float],
    model_name: str,
    sensor_clip_bounds: dict[str, dict[str, list[float]]] | None = None,
) -> ModelBundle:
    return ModelBundle(
        model=model,
        clusterer=clusterer,
        feature_columns=tuple(feature_columns),
        project_config=project_config,
        metrics=metrics,
        model_name=model_name,
        created_at=datetime.now(UTC).isoformat(),
        sensor_clip_bounds=sensor_clip_bounds,
        library_versions=installed_library_versions(),
    )


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(destination)
    return destination


def load_bundle(path: str | Path) -> ModelBundle:
    return joblib.load(Path(path))
