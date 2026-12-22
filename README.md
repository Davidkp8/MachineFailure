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

## Design decisions

- **Accuracy is misleading.** Always predicting “no failure” would be right 97% of the time and miss every failure.
- **The model excludes failure causes.** They only become known after a machine fails.

## Usage

You'll need Python 3.12 or later. Run these commands in PowerShell.

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m machine_failure.evaluate
.venv\Scripts\python -m pytest
```
