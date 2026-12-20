import math

import pandas as pd
import pytest

from cooling_load.evaluation import metrics_by_group, regression_metrics
from cooling_load.io import read_frame, write_frame


def test_csv_round_trip(tmp_path):
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    path = write_frame(frame, tmp_path / "nested" / "data.csv")
    pd.testing.assert_frame_equal(read_frame(path), frame)


def test_unsupported_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported data format"):
        write_frame(pd.DataFrame({"a": [1]}), tmp_path / "data.xlsx")
    with pytest.raises(ValueError, match="Unsupported data format"):
        read_frame(tmp_path / "data.json")


def test_regression_metrics_values():
    metrics = regression_metrics([10, 20, 30], [12, 18, 30])
    assert metrics["mae"] == pytest.approx(4 / 3)
    assert metrics["rmse"] == pytest.approx(math.sqrt(8 / 3))
    assert metrics["wape"] == pytest.approx(4 / 60)


def test_wape_is_nan_when_actuals_are_zero():
    assert math.isnan(regression_metrics([0, 0], [1, 1])["wape"])


def test_metrics_by_group_returns_one_row_per_group():
    frame = pd.DataFrame({"group": ["a", "a", "b", "b"], "y": [1, 2, 3, 4], "p": [1, 2, 3, 5]})
    result = metrics_by_group(frame, "y", "p", "group")
    assert result["group"].tolist() == ["a", "b"]
    assert result.loc[0, "mae"] == 0
