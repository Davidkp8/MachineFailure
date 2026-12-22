"""Models to compare."""

from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from machine_failure.data import CATEGORICAL, NUMERIC


def preprocessing():
    return make_column_transformer(
        (StandardScaler(), NUMERIC),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    )


def candidates() -> dict[str, Pipeline]:
    return {
        "chance": make_pipeline(preprocessing(), DummyClassifier(strategy="prior")),
        "logistic": make_pipeline(preprocessing(), LogisticRegression(max_iter=1000)),
    }
