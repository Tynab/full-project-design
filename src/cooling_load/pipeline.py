"""Reusable application-level stages called by notebooks and tests."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

import numpy as np
import pandas as pd

from cooling_load.artifacts import create_bundle, load_bundle, save_bundle
from cooling_load.clustering import OperatingRegimeClusterer
from cooling_load.config import ProjectConfig
from cooling_load.eda import EDAReport, generate_eda_report
from cooling_load.evaluation import regression_metrics, seasonal_naive_predictions
from cooling_load.features import CoolingLoadFeatureBuilder, model_feature_columns
from cooling_load.ingestion import ingest_dataset
from cooling_load.io import read_frame, write_frame
from cooling_load.modeling import select_model, tune_selected_model
from cooling_load.preprocessing import clean_sensor_data, numeric_columns
from cooling_load.registry import publish_model_bundle
from cooling_load.splitting import temporal_holdout
from cooling_load.validation import validate_raw_data

logger = logging.getLogger(__name__)


def _holdout_fractions(config: ProjectConfig) -> tuple[float, float]:
    training = config.raw.get("training", {})
    return (
        float(training.get("validation_fraction", 0.15)),
        float(training.get("test_fraction", 0.15)),
    )


def run_ingestion_and_validation(config: ProjectConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    ingestion = ingest_dataset(config)
    frames = [read_frame(path) for path in ingestion.files]
    raw = pd.concat(frames, ignore_index=True)
    report = validate_raw_data(raw, config.data)
    return raw, report.to_dict()


def run_preprocessing(config: ProjectConfig, raw: pd.DataFrame) -> pd.DataFrame:
    settings = config.raw["preprocessing"]
    validation_fraction, test_fraction = _holdout_fractions(config)
    # Clipping bounds are learned on the training period only, then reused by
    # the API through the model bundle.
    cleaned, bounds = clean_sensor_data(
        raw,
        config.data,
        max_ffill_steps=int(settings["max_ffill_steps"]),
        clip_quantiles=tuple(settings["numeric_clip_quantiles"]),
        clip_fit_fraction=1 - validation_fraction - test_fraction,
    )
    write_frame(cleaned, config.path("interim_data"))
    bounds_path = config.path("clip_bounds")
    bounds_path.parent.mkdir(parents=True, exist_ok=True)
    bounds_path.write_text(json.dumps(bounds, indent=2), encoding="utf-8")
    return cleaned


def run_eda(config: ProjectConfig, raw: pd.DataFrame) -> EDAReport:
    """Persist the standard EDA chart set and machine-readable summary."""
    return generate_eda_report(
        raw,
        config.data,
        output_dir=config.path("eda_report_dir"),
        summary_path=config.path("eda_summary"),
    )


def run_feature_engineering(config: ProjectConfig, cleaned: pd.DataFrame) -> pd.DataFrame:
    builder = CoolingLoadFeatureBuilder(config.data, config.features)
    featured = builder.transform(cleaned)
    write_frame(featured, config.path("feature_data"))
    return featured


def run_training(config: ProjectConfig, featured: pd.DataFrame) -> dict[str, object]:
    timestamp = config.data.timestamp_column
    target = config.data.target_column
    # Preprocessing keeps hours without ground truth as NaN on purpose. They
    # still feed the lag features of later rows, but they cannot be training
    # labels or test rows: scikit-learn rejects NaN targets.
    labelled = featured.loc[featured[target].notna()].reset_index(drop=True)
    if labelled.empty:
        raise ValueError(f"No rows with a known {target}; nothing to train on.")
    validation_fraction, test_fraction = _holdout_fractions(config)
    train, validation, test = temporal_holdout(
        labelled, timestamp, validation_fraction=validation_fraction, test_fraction=test_fraction
    )
    test_features = test.copy()

    clusterer = OperatingRegimeClusterer(
        feature_columns=config.clustering.features,
        n_clusters=config.clustering.n_clusters,
        random_state=int(config.raw["project"]["random_state"]),
    )
    ordering = f"{target}_lag_{config.features.forecast_horizon_hours}"
    train = clusterer.fit_transform(train, ordering)
    validation = clusterer.transform(validation)
    test = clusterer.transform(test)
    # Only columns known at forecast time; regime indicators and distance come
    # from the training-only K-Means.
    feature_columns = model_feature_columns(train, config.data, config.features)
    feature_columns.extend(
        column for column in clusterer.model_feature_columns if column not in feature_columns
    )

    training = config.raw["training"]
    random_state = int(config.raw["project"]["random_state"])
    selection = select_model(
        train,
        feature_columns,
        target,
        timestamp,
        n_splits=int(training["validation_periods"]),
        min_train_fraction=float(training["min_train_fraction"]),
        random_state=random_state,
    )
    # Tune the exact model family that won the expanding-window comparison.
    tuned_model, tuning_results = tune_selected_model(
        train,
        validation,
        feature_columns,
        target,
        model_name=selection.champion_name,
        random_state=random_state,
        max_trials=int(training["search_iterations"]),
    )
    validation_prediction = tuned_model.predict(validation[feature_columns])
    validation_metrics = regression_metrics(validation[target], validation_prediction)

    # Refit the selected hyperparameters on train + validation; test stays untouched.
    train_validation = pd.concat([train, validation], ignore_index=True)
    tuned_model.fit(train_validation[feature_columns], train_validation[target])
    test_prediction = tuned_model.predict(test[feature_columns])
    test_metrics = regression_metrics(test[target], test_prediction)

    promotion = _promotion_decision(config, test, test_features, test_prediction)
    bundle = create_bundle(
        model=tuned_model,
        clusterer=clusterer,
        feature_columns=feature_columns,
        project_config=config.raw,
        metrics=test_metrics,
        model_name=selection.champion_name,
        sensor_clip_bounds=_read_clip_bounds(config),
    )
    published_model = None
    if promotion["promoted"]:
        model_path = save_bundle(bundle, config.path("model"))
        registry_settings = config.raw.get("model_registry", {})
        if registry_settings.get("enabled", False):
            published_model = publish_model_bundle(
                local_model_path=model_path,
                bundle=bundle,
                bucket=registry_settings["bucket"],
                prefix=registry_settings["prefix"],
                profile=registry_settings.get("profile"),
                server_side_encryption=registry_settings.get("server_side_encryption"),
            )
    else:
        # Keep the candidate for inspection, but never replace the champion
        # or move the registry's latest pointer.
        model_path = save_bundle(bundle, config.path("candidate_model"))
        logger.warning("Candidate not promoted: %s", promotion["reason"])

    metrics_path = config.path("metrics")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"validation": validation_metrics, "test": test_metrics, "promotion": promotion}
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    test_predictions = test[
        [timestamp, config.data.entity_column, target, "operating_regime"]
    ].copy()
    test_predictions["prediction"] = test_prediction
    return {
        "leaderboard": selection.leaderboard,
        "champion_name": selection.champion_name,
        "tuning_results": tuning_results,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_predictions": test_predictions,
        "model_path": model_path,
        "promoted": promotion["promoted"],
        "promotion": promotion,
        "published_model": published_model,
        "feature_columns": feature_columns,
        "config_snapshot": asdict(config.features),
    }


def _read_clip_bounds(config: ProjectConfig) -> dict[str, dict[str, list[float]]] | None:
    path = config.path("clip_bounds")
    if not path.exists():
        logger.warning("No clipping bounds at %s; the API will not clip sensors.", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rmse(actual: pd.Series, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual, float) - np.asarray(predicted, float)) ** 2)))


def _current_champion_predictions(
    config: ProjectConfig, test_features: pd.DataFrame
) -> tuple[np.ndarray | None, str | None]:
    """Score the deployed champion on the same test rows, as the API would see them."""

    path = config.path("model")
    if not path.exists():
        return None, "no current champion"
    try:
        champion = load_bundle(path)
        frame = champion.clusterer.transform(test_features)
        columns = list(champion.feature_columns)
        for column in columns:
            if column not in frame:
                frame[column] = 0 if column.startswith("building_") else np.nan
        # Older champions may use same-hour sensor columns. Those do not exist at
        # forecast time, so blank them exactly like the API does.
        raw_inputs = set(numeric_columns(config.data))
        frame[[c for c in columns if c in raw_inputs]] = np.nan
        return champion.model.predict(frame[columns]), None
    except Exception as exc:  # an unreadable champion must not block retraining
        return None, f"current champion could not be scored: {exc}"


def _promotion_decision(
    config: ProjectConfig,
    test: pd.DataFrame,
    test_features: pd.DataFrame,
    test_prediction,
) -> dict[str, object]:
    settings = config.raw.get("promotion", {})
    target = config.data.target_column
    if not settings.get("enabled", True):
        return {"promoted": True, "reason": "promotion gate disabled"}

    lags = [int(lag) for lag in settings.get("baseline_lags", [24, 168])]
    margin = float(settings.get("min_relative_improvement", 0.0))
    baselines = seasonal_naive_predictions(test, target, lags)
    # Compare everything on the same rows: those where every baseline exists.
    mask = pd.concat(baselines.values(), axis=1).notna().all(axis=1).to_numpy()
    if not mask.any():
        return {"promoted": False, "reason": "no test rows where the baselines are defined"}
    actual = test[target].to_numpy()[mask]
    candidate_rmse = _rmse(actual, np.asarray(test_prediction)[mask])
    baseline_rmse = {
        name: _rmse(actual, prediction.to_numpy()[mask]) for name, prediction in baselines.items()
    }
    best_baseline = min(baseline_rmse.values())
    decision: dict[str, object] = {
        "comparison_rows": int(mask.sum()),
        "candidate_rmse": candidate_rmse,
        "baseline_rmse": baseline_rmse,
        "champion_rmse": None,
    }
    reasons = []
    if candidate_rmse >= best_baseline * (1 - margin):
        reasons.append(
            f"candidate RMSE {candidate_rmse:.3f} does not beat the best seasonal "
            f"baseline {best_baseline:.3f}"
        )
    if settings.get("compare_with_current_champion", True):
        champion_prediction, note = _current_champion_predictions(config, test_features)
        if champion_prediction is None:
            decision["champion_note"] = note
        else:
            champion_rmse = _rmse(actual, np.asarray(champion_prediction)[mask])
            decision["champion_rmse"] = champion_rmse
            if candidate_rmse > champion_rmse * (1 - margin):
                reasons.append(
                    f"candidate RMSE {candidate_rmse:.3f} does not beat the current "
                    f"champion {champion_rmse:.3f}"
                )
    decision["promoted"] = not reasons
    if reasons:
        decision["reason"] = "; ".join(reasons)
    elif decision["champion_rmse"] is None:
        decision["reason"] = "beats the seasonal baselines"
    else:
        decision["reason"] = "beats the seasonal baselines and the current champion"
    return decision
