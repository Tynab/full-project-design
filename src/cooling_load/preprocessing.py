"""Time-aware cleaning and hourly alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cooling_load.config import DataConfig


def numeric_columns(config: DataConfig) -> list[str]:
    """Return every required column except the timestamp and entity keys."""
    keys = {config.timestamp_column, config.entity_column}
    return [column for column in config.required_columns if column not in keys]


def align_to_frequency(
    frame: pd.DataFrame,
    config: DataConfig,
    max_ffill_steps: int = 3,
) -> pd.DataFrame:
    """Put every building on a regular time grid.

    Observations are averaged into ``config.frequency`` bins, missing bins become
    explicit rows, and sensor columns are forward-filled for at most
    ``max_ffill_steps`` bins. The target is never imputed. Lag features are
    row shifts, so training and inference must both go through this step.
    """

    timestamp = config.timestamp_column
    entity = config.entity_column
    target = config.target_column
    numeric = numeric_columns(config)
    sensor_columns = [column for column in numeric if column != target]

    result = frame.copy()
    for column in numeric:
        if column not in result:
            result[column] = np.nan
    result[timestamp] = pd.to_datetime(result[timestamp], utc=True)
    result = result.sort_values([entity, timestamp]).drop_duplicates(
        [entity, timestamp], keep="last"
    )
    result[numeric] = result[numeric].apply(pd.to_numeric, errors="coerce")

    pieces: list[pd.DataFrame] = []
    for building_id, building in result.groupby(entity, sort=False):
        indexed = building.set_index(timestamp).sort_index()
        resampled = indexed[numeric].resample(config.frequency).mean()
        resampled[sensor_columns] = resampled[sensor_columns].ffill(limit=max_ffill_steps)
        resampled[entity] = building_id
        pieces.append(resampled.reset_index())

    return (
        pd.concat(pieces, ignore_index=True).sort_values([timestamp, entity]).reset_index(drop=True)
    )


# building id -> sensor column -> [lower, upper]
ClipBounds = dict[str, dict[str, list[float]]]


def sensor_columns(config: DataConfig) -> list[str]:
    return [column for column in numeric_columns(config) if column != config.target_column]


def fit_clip_bounds(
    aligned: pd.DataFrame,
    config: DataConfig,
    clip_quantiles: tuple[float, float] = (0.005, 0.995),
    fit_fraction: float | None = None,
) -> ClipBounds:
    """Learn per-building sensor clipping bounds.

    With ``fit_fraction`` only the earliest part of the timeline is used, so the
    bounds come from the training period and not from validation or test hours.
    The bounds are stored in the model bundle and reused by the API.
    """

    timestamp = config.timestamp_column
    entity = config.entity_column
    fitted = aligned
    if fit_fraction is not None:
        if not 0 < fit_fraction <= 1:
            raise ValueError("fit_fraction must be in (0, 1].")
        times = np.sort(pd.to_datetime(aligned[timestamp], utc=True).unique())
        if fit_fraction < 1 and len(times) > 1:
            cutoff = times[max(1, int(len(times) * fit_fraction))]
            fitted = aligned.loc[pd.to_datetime(aligned[timestamp], utc=True) < cutoff]

    lower_q, upper_q = clip_quantiles
    bounds: ClipBounds = {}
    for column in sensor_columns(config):
        quantiles = fitted.groupby(entity)[column].quantile([lower_q, upper_q]).unstack()
        for building, row in quantiles.iterrows():
            lower, upper = row[lower_q], row[upper_q]
            if pd.notna(lower) and pd.notna(upper):
                bounds.setdefault(str(building), {})[column] = [float(lower), float(upper)]
    return bounds


def apply_clip_bounds(
    frame: pd.DataFrame, config: DataConfig, bounds: ClipBounds | None
) -> pd.DataFrame:
    """Clip sensors to learned bounds; buildings or columns without bounds pass through."""

    if not bounds:
        return frame
    result = frame.copy()
    buildings = result[config.entity_column].astype(str)
    for column in sensor_columns(config):
        if column not in result:
            continue
        lower = buildings.map(lambda b, c=column: bounds.get(b, {}).get(c, [np.nan, np.nan])[0])
        upper = buildings.map(lambda b, c=column: bounds.get(b, {}).get(c, [np.nan, np.nan])[1])
        result[column] = result[column].clip(lower=lower.astype(float), upper=upper.astype(float))
    return result


def clean_sensor_data(
    frame: pd.DataFrame,
    config: DataConfig,
    max_ffill_steps: int = 3,
    clip_quantiles: tuple[float, float] = (0.005, 0.995),
    clip_fit_fraction: float | None = None,
) -> tuple[pd.DataFrame, ClipBounds]:
    """Align, clip and sanitise; also return the clipping bounds that were used.

    Sensor columns are forward-filled by building for short gaps and clipped to
    per-building quantiles. The target is never imputed, so training rows
    without ground truth remain visibly missing.
    """

    target = config.target_column
    result = align_to_frequency(frame, config, max_ffill_steps=max_ffill_steps)
    bounds = fit_clip_bounds(result, config, clip_quantiles, fit_fraction=clip_fit_fraction)
    result = apply_clip_bounds(result, config, bounds)
    result[target] = result[target].where(result[target] >= 0, np.nan)
    return result, bounds


def preprocess_sensor_data(
    frame: pd.DataFrame,
    config: DataConfig,
    max_ffill_steps: int = 3,
    clip_quantiles: tuple[float, float] = (0.005, 0.995),
    clip_fit_fraction: float | None = None,
) -> pd.DataFrame:
    """Clean and resample without using future observations for imputation."""

    cleaned, _ = clean_sensor_data(
        frame, config, max_ffill_steps, clip_quantiles, clip_fit_fraction=clip_fit_fraction
    )
    return cleaned
