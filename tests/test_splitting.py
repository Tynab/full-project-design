from cooling_load.splitting import temporal_holdout
from cooling_load.synthetic import generate_synthetic_data


def test_temporal_holdout_has_strict_time_boundaries():
    frame = generate_synthetic_data(periods=100, buildings=("A", "B"))
    train, validation, test = temporal_holdout(frame, "timestamp")
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()


def test_expanding_split_never_trains_on_the_future():
    import pandas as pd

    from cooling_load.splitting import ExpandingTimestampSplit

    timestamps = pd.date_range("2025-01-01", periods=40, freq="h", tz="UTC")
    frame = pd.DataFrame({"__timestamp": timestamps.repeat(2)})
    splitter = ExpandingTimestampSplit(n_splits=3, min_train_fraction=0.5)
    folds = list(splitter.split(frame))
    assert len(folds) == splitter.get_n_splits() == 3
    covered = set()
    for train_index, validation_index in folds:
        train_times = frame.iloc[train_index]["__timestamp"]
        validation_times = frame.iloc[validation_index]["__timestamp"]
        assert train_times.max() < validation_times.min()
        covered.update(validation_index)
    assert max(covered) == len(frame) - 1
