import numpy as np
import pandas as pd
import pytest

from mantenimiento import datos


@pytest.fixture
def maquinas() -> pd.DataFrame:
    """Datos inventados con las columnas del original. Falla lo que tiene mucho par."""
    rng = np.random.default_rng(0)
    n = 400
    par = rng.normal(40, 10, n)
    fallo = (par > 52).astype(int)
    crudo = pd.DataFrame({
        "UDI": range(n),
        "Type": rng.choice(["L", "M", "H"], n),
        "Air temperature [K]": rng.normal(300, 2, n),
        "Process temperature [K]": rng.normal(310, 1.5, n),
        "Rotational speed [rpm]": rng.normal(1500, 150, n),
        "Torque [Nm]": par,
        "Tool wear [min]": rng.integers(0, 250, n),
        "Machine failure": fallo,
        "TWF": 0, "HDF": 0, "PWF": fallo, "OSF": 0, "RNF": 0,
    })
    return datos.preparar(crudo)
