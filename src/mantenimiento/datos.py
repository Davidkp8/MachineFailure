"""Descarga y preparación del conjunto AI4I 2020 (UCI)."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

NOMBRES = {
    "Type": "calidad",
    "Air temperature [K]": "temp_aire_k",
    "Process temperature [K]": "temp_proceso_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "par_nm",
    "Tool wear [min]": "desgaste_min",
    "Machine failure": "fallo",
    "TWF": "causa_desgaste",
    "HDF": "causa_calor",
    "PWF": "causa_potencia",
    "OSF": "causa_sobreesfuerzo",
    "RNF": "causa_aleatoria",
}
NUMERICAS = ["temp_aire_k", "temp_proceso_k", "rpm", "par_nm", "desgaste_min"]
CATEGORICAS = ["calidad"]
OBJETIVO = "fallo"


def preparar(crudo: pd.DataFrame) -> pd.DataFrame:
    """Renombra las columnas y descarta los identificadores."""
    faltan = set(NOMBRES) - set(crudo.columns)
    if faltan:
        raise ValueError(f"Faltan columnas: {sorted(faltan)}")
    return crudo[list(NOMBRES)].rename(columns=NOMBRES)


def cargar(carpeta: Path = Path("data")) -> pd.DataFrame:
    archivo = carpeta / "ai4i2020.csv"
    if not archivo.exists():
        respuesta = requests.get(URL, timeout=60)
        respuesta.raise_for_status()
        carpeta.mkdir(parents=True, exist_ok=True)
        with ZipFile(BytesIO(respuesta.content)) as z:
            archivo.write_bytes(z.read("ai4i2020.csv"))
    return preparar(pd.read_csv(archivo))


def separar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Variables y objetivo.

    Las columnas `causa_*` se quedan fuera: solo se conocen cuando la máquina ya ha
    fallado, así que usarlas sería hacer trampa.
    """
    return df[NUMERICAS + CATEGORICAS], df[OBJETIVO]
