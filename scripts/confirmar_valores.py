"""Valores del motor citados en la tesis (revisión del director, punto 9).

Imprime y guarda en outputs/valores_confirmados.csv: rendimiento validado e
ideal, esperanzas de los factores y su producto, meseta de la curva y año
desde el que rige, parámetros de las funciones de penalización, la Beta con
factor medio 1 y, de la grilla del Anexo E
(outputs/grilla_viabilidad_verde.csv), P(VAN<0) y VAN medio con 4.000 kg/ha
a 7 y 7,5 USD/kg verde.

Uso:
    python scripts/confirmar_valores.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.stats import beta, norm

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import src.monte_carlo as m  # noqa: E402

if __name__ == "__main__":
    v: dict[str, float] = {}
    v["RENDIMIENTO_VALIDADO_KG_HA"] = m.RENDIMIENTO_VALIDADO_KG_HA
    v["RENDIMIENTO_IDEAL_KG_HA"] = m.RENDIMIENTO_IDEAL_KG_HA
    v["E_factor_frio"] = m._esperanza_factor_frio(m._HORAS_FRIO_MEDIA, m._HORAS_FRIO_STD)
    v["E_factor_calor"] = m._esperanza_factor_calor(m._CALOR_VERANO_MEDIA, m._CALOR_VERANO_STD)
    v["E_supervivencia"] = 1 - m._PLANTAS_ALPHA / (m._PLANTAS_ALPHA + m._PLANTAS_BETA)
    v["E_conjunta_factores"] = m._producto_esperado_factores()
    v["MESETA_PRODUCCION"] = m.MESETA_PRODUCCION
    v["ANIO_INICIO_MESETA"] = m.ANIO_INICIO_MESETA
    v["ANIO_PRIMERA_COSECHA"] = m.ANIO_PRIMERA_COSECHA
    # Penalizaciones (src/monte_carlo.py: _media_factor_frio / _media_factor_calor)
    for nombre, centro, ancho in (("frio", m._HORAS_FRIO_MEDIA, 200.0), ("calor", m._CALOR_VERANO_MEDIA, 7.3)):
        sev = centro - ancho
        v[f"{nombre}_umbral_sin_penalidad"] = centro
        v[f"{nombre}_umbral_severo"] = sev
        v[f"{nombre}_pendiente_moderada_por_unidad"] = 0.30 / ancho
        v[f"{nombre}_pendiente_severa_por_unidad"] = 0.30 / sev
        v[f"{nombre}_factor_en_umbral_severo"] = 0.70
        v[f"{nombre}_factor_en_cero"] = 0.40
    for k in (5, 15, 30):
        a, b = m._alpha_beta_por_media(np.array(1.0), k)
        v[f"beta_media1_kappa{k}_alpha"] = float(a)
        v[f"beta_media1_kappa{k}_beta"] = float(b)
        v[f"beta_media1_kappa{k}_media"] = float(beta.mean(a, b))
        v[f"beta_media1_kappa{k}_desvio"] = float(beta.std(a, b))
    # Umbral de frío y tendencia del Sobol de la revisión (2026-12-04):
    # rangos, ancho fijo de la zona moderada y relación horas-porciones del
    # sitio (ERA5-Land 1990-2024, porciones del modelo dinámico entre el 3/5
    # y el 15/8, horas < 7 °C mayo-septiembre).
    v["umbral_frio_sin_penalidad_inf_h"], v["umbral_frio_sin_penalidad_sup_h"] = m.RANGO_UMBRAL_FRIO_SIN_PENALIDAD
    v["ancho_zona_frio_h"] = m.ANCHO_ZONA_FRIO
    v["pendiente_tendencia_frio_inf_h_anio"], v["pendiente_tendencia_frio_sup_h_anio"] = m.RANGO_PENDIENTE_TENDENCIA_FRIO
    rel = m.RELACION_HORAS_PORCIONES
    v["relacion_horas_porciones_intercepto"] = rel["intercepto"]
    v["relacion_horas_porciones_pendiente"] = rel["pendiente"]
    v["relacion_horas_porciones_r"] = rel["r"]
    for pf in (39.95, 47.0, 54.0, 58.0, 65.0):
        v[f"horas_equivalentes_{pf:g}_porciones"] = rel["intercepto"] + rel["pendiente"] * pf
    for u in (*m.RANGO_UMBRAL_FRIO_SIN_PENALIDAD, m._HORAS_FRIO_MEDIA):
        e = integrate.quad(lambda h: float(m._media_factor_frio(np.array([h]), u)[0])
                           * norm.pdf(h, m._HORAS_FRIO_MEDIA, m._HORAS_FRIO_STD),
                           m._HORAS_FRIO_MEDIA - 6 * m._HORAS_FRIO_STD,
                           m._HORAS_FRIO_MEDIA + 6 * m._HORAS_FRIO_STD)[0]
        v[f"E_factor_frio_umbral_{u:g}"] = e
        v[f"rendimiento_esperado_umbral_{u:g}_kg_ha"] = m.RENDIMIENTO_VALIDADO_KG_HA * e / v["E_factor_frio"]
    g = pd.read_csv(RAIZ / "outputs" / "grilla_viabilidad_verde.csv")
    for p in (7.0, 7.5):
        f = g[(g["rendimiento_kg_verde_ha"] == 4000) & (g["precio_verde_usd_kg"] == p)].iloc[0]
        v[f"grilla_4000kg_{p:g}usd_verde_p_van_neg"] = f["p_van_negativo"]
        v[f"grilla_4000kg_{p:g}usd_verde_van_medio"] = f["van_medio_usd"]
        v[f"grilla_4000kg_{p:g}usd_verde_van_mediano"] = f["van_mediano_usd"]
    df = pd.Series(v, name="valor").rename_axis("parametro").reset_index()
    df.to_csv(RAIZ / "outputs" / "valores_confirmados.csv", index=False)
    pd.set_option("display.max_rows", 200)
    print(df.to_string(index=False))
