"""Alternativa de secado (sección 7.3), determinística.

La finca seca su propia cosecha: los 3.000 kg verdes/ha a plena producción
(curva del Excel, vecería incluida) se convierten en kg secos con cáscara
con el factor `c` (kg seco por kg verde), se venden al precio del seco del
bloque 6 del Excel (base 7 USD/kg seco, plano años 7-20) y se paga la
maquila de pelado y secado (0,40 USD/kg seco, en pesos). Mismo motor que el
caso base (`ParametrosMC(deterministico=True)`), con
`ParametrosCostos(venta_verde=False, factor_conversion_seco=c)`.

Factores: 0,50 (2:1, el actual de la tesis), 0,43 (2,3:1) y 0,33 (3:1).

Columnas: VAN, TIR, precio seco de equilibrio (el precio plano del seco,
años 7-20, que hace VAN = 0) y, en dos versiones, kg vendidos/ha y precio
de equilibrio operativo (OPEX / kg vendidos):

- `..._anio12_veceria_alta`: año 12 del flujo del Excel. Su curva trae la
  vecería adentro y el año 12 es de carga alta (0,90 de la plena
  producción).
- `..._promedio_meseta_12_20`: promedio de los años 12-20 (curva media
  7,8 / 9 = 0,8667 = MESETA_PRODUCCION, la de Monte Carlo). El precio de
  equilibrio es OPEX total 12-20 / kg vendidos totales 12-20 (el precio
  plano que cubre el OPEX de la meseta en conjunto).

Se agrega el caso base en verde como referencia.

Salida: outputs/secado_conversion.csv

Uso:
    python scripts/secado.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.costos import ParametrosCostos  # noqa: E402
from src.monte_carlo import (  # noqa: E402
    ParametrosMC,
    _componentes_deterministicos,
    _orquestar_resultado,
    _tir_vectorizada,
    precio_equilibrio,
)

SALIDA = RAIZ / "outputs" / "secado_conversion.csv"
FACTORES = {"2:1": 0.50, "2,3:1": 0.43, "3:1": 0.33}


def _corrida(costos: ParametrosCostos, precio: float | None = None) -> pd.DataFrame:
    params = ParametrosMC(n_simulaciones=1, deterministico=True)
    yields, prices, capex_extra, opex_mult = _componentes_deterministicos(params, costos)
    if precio is not None:
        prices = np.where(prices > 0, precio, 0.0)
    return _orquestar_resultado(yields, prices, params, costos, capex_extra, opex_mult)


def _van(costos: ParametrosCostos, precio: float | None = None) -> float:
    return float(_corrida(costos, precio)["van_neto_usd"].iloc[-1])


def _tir(costos: ParametrosCostos, df: pd.DataFrame) -> float:
    flujos = np.concatenate([[-costos.capex_inicial], df["flujo_neto_usd"].to_numpy()])
    return float(_tir_vectorizada(flujos.reshape(1, -1))[0])


def fila(nombre: str, costos: ParametrosCostos, c: float | None) -> dict:
    df = _corrida(costos)
    precio_ref = float(df.loc[df["año"] == 12, "precio_usd_kg"].iloc[0])
    meseta = df[df["año"].between(12, 20)]
    return {
        "alternativa": nombre,
        "kg_seco_por_kg_verde": c,
        "precio_referencia_usd_kg": precio_ref,
        "kg_vendidos_ha_anio12_veceria_alta": float(
            df.loc[df["año"] == 12, "produccion_kg_vendidos"].iloc[0]) / costos.hectareas,
        "kg_vendidos_ha_promedio_meseta_12_20": float(
            meseta["produccion_kg_vendidos"].mean()) / costos.hectareas,
        "van_usd": float(df["van_neto_usd"].iloc[-1]),
        "tir_real": _tir(costos, df),
        "precio_equilibrio_van0_usd_kg": brentq(lambda p: _van(costos, p), 0.1, 100.0, xtol=1e-6),
        "precio_equilibrio_operativo_anio12_veceria_alta_usd_kg": float(precio_equilibrio(df, 12).iloc[0]),
        "precio_equilibrio_operativo_promedio_meseta_12_20_usd_kg": float(
            meseta["opex_usd"].sum() / meseta["produccion_kg_vendidos"].sum()),
    }


def tabla() -> pd.DataFrame:
    filas = [fila("venta en verde (caso base)", ParametrosCostos(venta_verde=True), None)]
    for nombre, c in FACTORES.items():
        costos = ParametrosCostos(venta_verde=False, factor_conversion_seco=c, precio_al_productor=False)
        filas.append(fila(f"secado {nombre}", costos, c))
    return pd.DataFrame(filas)


if __name__ == "__main__":
    t = tabla()
    SALIDA.parent.mkdir(exist_ok=True)
    t.to_csv(SALIDA, index=False)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    print(f"\nGuardado en {SALIDA}")
