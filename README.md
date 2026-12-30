# Machine failure prediction

This project uses sensor readings to predict which machines will fail. Missing a failure costs much more than an unnecessary inspection.

## Data

The [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset (UCI, CC BY 4.0) contains 10,000 records of temperature, speed, torque, and tool wear. These **synthetic data** simulate a real milling machine. Only 3.4% of records show a failure.

## Results

The results come from five-fold cross-validation. Average precision measures how well each model detects failures. A perfect score is 1, and random guessing scores 0.034.

| Model | Average precision | AUC |
|---|---|---|
| Random guessing | 0.034 | 0.500 |
| Logistic regression | 0.458 | 0.896 |
| Logistic regression with derived features | 0.491 | 0.919 |
| Random forest with derived features | **0.904** | 0.980 |
| Gradient boosting with derived features | 0.886 | 0.981 |

The biggest gain comes from using tree-based models. The new features alone make a smaller difference. Failures occur when combinations of readings cross thresholds that logistic regression can't capture. Random forest and gradient boosting are nearly tied. The gap falls within the variation across folds (±0.02).

## Design decisions

- **Accuracy is misleading.** Always predicting “no failure” would be right 97% of the time and miss every failure.
- **The model excludes failure causes.** They only become known after a machine fails.
- **Derived features reflect the physics of failure.** Mechanical power, temperature difference, and accumulated stress all contribute to breakdowns.
- **MLflow tracks experiments.** Each run records the model's parameters and metrics.

## Usage

You'll need Python 3.12 or later. Run these commands in PowerShell.

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m machine_failure.evaluate
.venv\Scripts\python -m pytest
```

To view the experiments, run the following command and open <http://localhost:5000>.

```powershell
.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db
```
