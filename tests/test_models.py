import pandas as pd
import pytest

from machine_failure import data, models
from machine_failure.evaluate import evaluate


def test_failure_causes_are_excluded_from_predictions(machines):
    x, y = data.split(machines)
    assert not [c for c in x.columns if c.startswith("cause_") or c == "failure"]
    assert len(x) == len(y)


def test_reports_missing_columns():
    with pytest.raises(ValueError, match="Torque"):
        data.prepare(pd.DataFrame({"Type": ["L"]}))


def test_logistic_regression_beats_chance(machines):
    x, y = data.split(machines)
    r = {n: evaluate(m, x, y)["average_precision"] for n, m in models.candidates().items()}
    assert r["logistic"] > r["chance"] + 0.3
