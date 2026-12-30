"""Compare models using cross-validation. Run python -m machine_failure.evaluate"""

import mlflow
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from machine_failure import data, models

# Only 3% of machines fail, so always predicting "no failure" gives a misleading
# 97% accuracy. Average precision focuses on how well the model detects failures.
METRICS = {"average_precision": "average_precision", "auc": "roc_auc"}


def evaluate(model, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    r = cross_validate(model, x, y, cv=folds, scoring=METRICS)
    return {
        name: float(value)
        for m in METRICS
        for name, value in ((m, r[f"test_{m}"].mean()), (f"{m}_std", r[f"test_{m}"].std()))
    }


def log_run(name: str, model, metrics: dict[str, float]) -> None:
    """Log the classifier parameters and metrics to MLflow."""
    classifier = model[-1]
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("classifier", type(classifier).__name__)
        mlflow.log_param("derived_features", "functiontransformer" in model.named_steps)
        mlflow.log_params(classifier.get_params())
        mlflow.log_metrics(metrics)


def main() -> None:
    x, y = data.split(data.load())
    print(f"{len(y):,} machines, {y.mean():.1%} failed\n")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("model-comparison")
    rows = {}
    for name, model in models.candidates().items():
        rows[name] = evaluate(model, x, y)
        log_run(name, model, rows[name])
    print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main()
