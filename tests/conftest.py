import numpy as np
import pandas as pd
import pytest

from machine_failure import data


@pytest.fixture
def machines() -> pd.DataFrame:
    """Synthetic data with the original columns. High torque causes failures."""
    rng = np.random.default_rng(0)
    n = 400
    torque = rng.normal(40, 10, n)
    failure = (torque > 52).astype(int)
    raw = pd.DataFrame({
        "UDI": range(n),
        "Type": rng.choice(["L", "M", "H"], n),
        "Air temperature [K]": rng.normal(300, 2, n),
        "Process temperature [K]": rng.normal(310, 1.5, n),
        "Rotational speed [rpm]": rng.normal(1500, 150, n),
        "Torque [Nm]": torque,
        "Tool wear [min]": rng.integers(0, 250, n),
        "Machine failure": failure,
        "TWF": 0, "HDF": 0, "PWF": failure, "OSF": 0, "RNF": 0,
    })
    return data.prepare(raw)
