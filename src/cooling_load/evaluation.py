"""Regression metrics and slice-level evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    denominator = np.abs(actual).sum()
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "wape": float(np.abs(actual - predicted).sum() / denominator)
        if denominator
        else float("nan"),
        "r2": float(r2_score(actual, predicted)),
    }


def metrics_by_group(
    frame: pd.DataFrame,
    actual_column: str,
    prediction_column: str,
    group_column: str,
) -> pd.DataFrame:
    rows = []
    for name, group in frame.groupby(group_column):
        rows.append(
            {
                group_column: name,
                **regression_metrics(group[actual_column], group[prediction_column]),
            }
        )
    return pd.DataFrame(rows).sort_values(group_column).reset_index(drop=True)


def seasonal_naive_predictions(
    frame: pd.DataFrame, target_column: str, lags: list[int] | tuple[int, ...]
) -> dict[str, pd.Series]:
    """Predict each hour with the observed load ``lag`` hours earlier.

    These use the lag features the builder already created, so they are known
    at forecast time exactly like the model's inputs.
    """

    predictions: dict[str, pd.Series] = {}
    for lag in lags:
        column = f"{target_column}_lag_{lag}"
        if column not in frame:
            raise ValueError(f"Baseline needs feature {column}; add {lag} to features.target_lags.")
        predictions[f"seasonal_lag_{lag}"] = frame[column]
    return predictions
