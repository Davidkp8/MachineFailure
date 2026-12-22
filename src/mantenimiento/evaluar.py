"""Compara los modelos con validación cruzada: python -m mantenimiento.evaluar"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from mantenimiento import datos, modelos

# Solo falla el 3 % de las máquinas: la exactitud engaña, porque decir siempre
# «no falla» acierta el 97 %. La precisión media mira solo cómo se detectan los fallos.
METRICAS = {"precision_media": "average_precision", "auc": "roc_auc"}


def evaluar(modelo, x: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    pliegues = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    r = cross_validate(modelo, x, y, cv=pliegues, scoring=METRICAS)
    return {
        nombre: float(valor)
        for m in METRICAS
        for nombre, valor in ((m, r[f"test_{m}"].mean()), (f"{m}_desv", r[f"test_{m}"].std()))
    }


def main() -> None:
    x, y = datos.separar(datos.cargar())
    print(f"{len(y)} máquinas, {y.mean():.1%} con fallo\n")
    tabla = pd.DataFrame({n: evaluar(m, x, y) for n, m in modelos.candidatos().items()}).T
    print(tabla.round(3).to_string())


if __name__ == "__main__":
    main()
