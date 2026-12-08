import numpy as np
import pandas as pd
import pytest
from diesel_egr.data import make_demo_data, validate_frame
from diesel_egr.features import engineer_features, feature_columns
from diesel_egr.modeling import fit_experiment, split_by_run


def test_demo_schema_and_determinism():
    a = make_demo_data(n_runs=40, samples_per_run=24, seed=3)
    b = make_demo_data(n_runs=40, samples_per_run=24, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert validate_frame(a).shape == a.shape


def test_schema_rejects_missing_column():
    frame = make_demo_data(n_runs=40, samples_per_run=24)
    with pytest.raises(ValueError, match="Missing required"):
        validate_frame(frame.drop(columns=["nox_ppm"]))


def test_causal_features_and_no_metadata_features():
    frame = make_demo_data(n_runs=40, samples_per_run=24)
    x = engineer_features(frame)
    assert "egr_tracking_error_pct" in x
    assert "exhaust_temp_c_rolling_mean_8" in x
    assert not {"severity", "run_id", "timestamp_s"}.intersection(feature_columns(x))


def test_split_keeps_runs_disjoint():
    frame = make_demo_data(n_runs=40, samples_per_run=24)
    train, test = split_by_run(frame)
    assert set(train.run_id).isdisjoint(set(test.run_id))


def test_end_to_end_metrics_are_finite():
    frame = make_demo_data(n_runs=60, samples_per_run=24)
    result = fit_experiment(frame)
    assert np.isfinite(result["macro_f1"])
    assert 0 <= result["macro_f1"] <= 1
    assert result["train_run_count"] + result["test_run_count"] == 60
