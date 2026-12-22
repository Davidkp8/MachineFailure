"""Modelos que se comparan."""

from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mantenimiento.datos import CATEGORICAS, NUMERICAS


def preproceso():
    return make_column_transformer(
        (StandardScaler(), NUMERICAS),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    )


def candidatos() -> dict[str, Pipeline]:
    return {
        "azar": make_pipeline(preproceso(), DummyClassifier(strategy="prior")),
        "logistica": make_pipeline(preproceso(), LogisticRegression(max_iter=1000)),
    }
