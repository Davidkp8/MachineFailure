"""Models to compare."""

from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from machine_failure import features
from machine_failure.data import CATEGORICAL, NUMERIC


def create(classifier, derived: bool = True) -> Pipeline:
    numeric = NUMERIC + (features.DERIVED if derived else [])
    preprocessing = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    )
    steps = [preprocessing, classifier]
    if derived:
        steps.insert(0, FunctionTransformer(features.add))
    return make_pipeline(*steps)


def candidates() -> dict[str, Pipeline]:
    logistic = LogisticRegression(max_iter=1000)
    return {
        "chance": create(DummyClassifier(strategy="prior"), derived=False),
        "logistic": create(logistic, derived=False),
        "logistic_derived": create(logistic),
        "forest": create(
            RandomForestClassifier(300, min_samples_leaf=2, n_jobs=4, random_state=0)
        ),
        "boosting": create(
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=0)
        ),
    }
