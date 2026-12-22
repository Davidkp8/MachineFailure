"""Download and prepare the AI4I 2020 dataset from UCI."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

NAMES = {
    "Type": "quality",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
    "TWF": "cause_tool_wear",
    "HDF": "cause_heat",
    "PWF": "cause_power",
    "OSF": "cause_overstrain",
    "RNF": "cause_random",
}
NUMERIC = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]
CATEGORICAL = ["quality"]
TARGET = "failure"


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns and drop the identifiers."""
    missing = set(NAMES) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return raw[list(NAMES)].rename(columns=NAMES)


def load(folder: Path = Path("data")) -> pd.DataFrame:
    file = folder / "ai4i2020.csv"
    if not file.exists():
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        folder.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(response.content)) as z:
            file.write_bytes(z.read("ai4i2020.csv"))
    return prepare(pd.read_csv(file))


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features and target.

    Exclude the `cause_*` columns to prevent data leakage. The causes only
    become known after the machine fails.
    """
    return df[NUMERIC + CATEGORICAL], df[TARGET]
