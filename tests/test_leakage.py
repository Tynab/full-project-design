"""The model may only use what is known when the forecast is made."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from cooling_load.api.service import ForecastService
from cooling_load.artifacts import create_bundle
from cooling_load.clustering import OperatingRegimeClusterer
from cooling_load.evaluation import regression_metrics
from cooling_load.features import CoolingLoadFeatureBuilder, model_feature_columns
from cooling_load.modeling import build_pipeline
from cooling_load.preprocessing import numeric_columns, preprocess_sensor_data
from cooling_load.splitting import temporal_holdout
from cooling_load.synthetic import generate_synthetic_data


def test_same_hour_inputs_are_never_model_features(config, trained_bundle):
    raw_inputs = set(numeric_columns(config.data)) | {
        config.data.timestamp_column,
        config.data.entity_column,
        "operating_regime",
        "operating_cluster",
    }
    assert raw_inputs.isdisjoint(trained_bundle.feature_columns)


def test_unknown_source_columns_do_not_become_features(config):
    raw = generate_synthetic_data(periods=220, buildings=("A",))
    raw["meter_reading_now"] = raw["cooling_load_kwh"]
    clean = preprocess_sensor_data(raw, config.data)
    clean["meter_reading_now"] = 1.0
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean)
    columns = model_feature_columns(featured, config.data, config.features)
    assert "meter_reading_now" not in columns
    assert "building_A" in columns and "building_id" not in columns


def test_offline_test_score_matches_what_the_api_returns(config):
    """Score held-out hours offline and through ForecastService; they must agree.

    With same-hour sensors as features the offline RMSE was about 6x lower than
    what the API produced, because the API cannot know those values yet.
    """

    raw = generate_synthetic_data(periods=24 * 40, buildings=("A", "B"))
    clean = preprocess_sensor_data(raw, config.data)
    featured = CoolingLoadFeatureBuilder(config.data, config.features).transform(clean)
    train, _, test = temporal_holdout(featured.dropna(subset=["cooling_load_kwh"]), "timestamp")
    clusterer = OperatingRegimeClusterer(config.clustering.features, n_clusters=4)
    train = clusterer.fit_transform(train, "cooling_load_kwh_lag_3")
    test = clusterer.transform(test)
    columns = model_feature_columns(train, config.data, config.features)
    columns += [c for c in clusterer.model_feature_columns if c not in columns]
    model = build_pipeline(columns, ExtraTreesRegressor(n_estimators=40, random_state=0))
    model.fit(train[columns], train["cooling_load_kwh"])
    service = ForecastService(
        create_bundle(model, clusterer, columns, config.raw, {}, "leak-check")
    )

    history = clean.set_index("timestamp").sort_index()
    sample = test[test.building_id.eq("A")].iloc[::12]
    offline, online, actual = [], [], []
    for _, row in sample.iterrows():
        target_time = row["timestamp"]
        known = history[history.building_id.eq("A")].loc[: target_time - pd.Timedelta(hours=3)]
        records = known.tail(200).reset_index()
        records = records.astype(object).where(records.notna(), None).to_dict("records")
        online.append(service.forecast(records)["cooling_load_kwh"])
        offline.append(max(0.0, float(model.predict(row[columns].to_frame().T)[0])))
        actual.append(row["cooling_load_kwh"])

    offline_rmse = regression_metrics(actual, offline)["rmse"]
    online_rmse = regression_metrics(actual, online)["rmse"]
    assert np.isclose(online_rmse, offline_rmse, rtol=0.05), (offline_rmse, online_rmse)
