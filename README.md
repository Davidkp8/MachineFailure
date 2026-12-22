# Mantenimiento predictivo

Objetivo: detectar qué máquinas van a fallar a partir de sus sensores, teniendo en cuenta que no avisar de un fallo cuesta mucho más que una revisión de más.

## Datos

[AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI, licencia CC BY 4.0): 10.000 registros con temperatura, velocidad, par y desgaste de la herramienta. Son **datos sintéticos** que imitan una fresadora real, y solo falla el 3,4 %.

## Resultados

Validación cruzada de 5 partes. La precisión media resume cómo se detectan los fallos: 1 es perfecto y el azar se queda en 0,034.

| Modelo | Precisión media | AUC |
|---|---|---|
| Azar | 0,034 | 0,500 |
| Regresión logística | 0,458 | 0,896 |

## Decisiones

- **No se usa la exactitud.** Decir siempre «no falla» acertaría el 97 % sin detectar nada.
- **Las causas del fallo no son variables de entrada.** Solo se conocen después de la avería.

## Uso

Necesitas Python 3.12 o posterior. En PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m mantenimiento.evaluar
.venv\Scripts\python -m pytest
```
