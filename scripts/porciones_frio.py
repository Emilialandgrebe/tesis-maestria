"""Porciones de frío (modelo dinámico) contra horas de frío del motor, Jocolí.

Traduce requerimientos de frío expresados en porciones (Calvo et al., 2024,
INTA: Kerman 47 porciones entre el 3/5 y el 15/8; Pope, 2014: 54-58) a la
unidad del motor (horas < 7 °C entre mayo y septiembre,
`src/data/climate_features.py::calcular_horas_frio`), con la serie horaria
ERA5-Land del sitio (data/raw/clima_jocoli_era5_land.parquet, 1990-2024).

Modelo dinámico: Fishman, Erez y Couvillon (1987), con las constantes
habituales (e0 4153,5; e1 12888,8; a0 1,395e5; a1 2,567e18; slp 1,6;
tetmlt 277).

Salida: outputs/porciones_horas_frio_jocoli.csv (año, porciones, horas) y,
por pantalla, la recta horas = a + b x porciones, que se fija en
src/monte_carlo.py::RELACION_HORAS_PORCIONES.

Uso:
    python scripts/porciones_frio.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.data.climate_features import calcular_horas_frio  # noqa: E402

E0, E1, A0, A1, SLP, TETMLT = 4153.5, 12888.8, 139500.0, 2.567e18, 1.6, 277.0


def porciones_de_frio(temps_c: np.ndarray) -> float:
    """Porciones acumuladas por el modelo dinámico sobre una serie horaria (°C)."""
    aa, ee = A0 / A1, E1 - E0
    e, xi_prev, total = 0.0, 0.0, 0.0
    for t in temps_c:
        tk = t + 273.0
        sr = np.exp(SLP * TETMLT * (tk - TETMLT) / tk)
        xi = sr / (1 + sr)
        xs = aa * np.exp(ee / tk)
        ak1 = A1 * np.exp(-E1 / tk)
        s = e if e < 1 else e - e * xi_prev
        e = xs - (xs - s) * np.exp(-ak1)
        if e >= 1:
            total += xi * e
        xi_prev = xi
    return total


def tabla() -> pd.DataFrame:
    df = pd.read_parquet(RAIZ / "data" / "raw" / "clima_jocoli_era5_land.parquet")
    horas = calcular_horas_frio(df)
    t = df["temperature_2m"]
    filas = []
    for anio in range(1990, 2025):
        tramo = t[(t.index >= f"{anio}-05-03") & (t.index < f"{anio}-08-16")]
        filas.append((anio, porciones_de_frio(tramo.to_numpy()), float(horas.loc[anio])))
    return pd.DataFrame(filas, columns=["anio", "porciones_frio", "horas_frio"])


if __name__ == "__main__":
    r = tabla()
    salida = RAIZ / "outputs" / "porciones_horas_frio_jocoli.csv"
    r.to_csv(salida, index=False)
    b, a = np.polyfit(r["porciones_frio"], r["horas_frio"], 1)
    corr = np.corrcoef(r["porciones_frio"], r["horas_frio"])[0, 1]
    print(r.describe().round(1))
    print(f"horas = {a:.1f} + {b:.2f} x porciones (r = {corr:.3f})")
    for pf in (39.95, 47.0, 54.0, 58.0, 65.0):
        print(f"  {pf:g} porciones -> {a + b * pf:.0f} h")
    print(f"Guardado en {salida}")
