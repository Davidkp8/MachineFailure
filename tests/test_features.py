import mlflow
import pandas as pd
import pytest

from machine_failure import models, features
from machine_failure.evaluate import log_run


def test_derived_features():
    x = pd.DataFrame({
        "torque_nm": [40.0], "rpm": [1500.0], "air_temp_k": [300.0],
        "process_temp_k": [310.0], "tool_wear_min": [100],
    })
    r = features.add(x).iloc[0]
    assert r["power_w"] == pytest.approx(6283.19, abs=0.01)
    assert r["temp_diff_k"] == 10
    assert r["stress"] == 4000
    assert "power_w" not in x  # leaves the original table unchanged


def test_mlflow_logging(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    mlflow.set_experiment("test")
    log_run("logistic", models.candidates()["logistic_derived"], {"auc": 0.9})
    r = mlflow.search_runs().iloc[0]
    assert r["metrics.auc"] == 0.9
    assert r["params.derived_features"] == "True"
    mlflow.set_tracking_uri(None)
