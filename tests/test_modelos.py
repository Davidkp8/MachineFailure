import pandas as pd
import pytest

from mantenimiento import datos, modelos
from mantenimiento.evaluar import evaluar


def test_las_causas_del_fallo_no_se_usan_para_predecir(maquinas):
    x, y = datos.separar(maquinas)
    assert not [c for c in x.columns if c.startswith("causa_") or c == "fallo"]
    assert len(x) == len(y)


def test_avisa_si_faltan_columnas():
    with pytest.raises(ValueError, match="Torque"):
        datos.preparar(pd.DataFrame({"Type": ["L"]}))


def test_la_logistica_supera_al_azar(maquinas):
    x, y = datos.separar(maquinas)
    r = {n: evaluar(m, x, y)["precision_media"] for n, m in modelos.candidatos().items()}
    assert r["logistica"] > r["azar"] + 0.3
