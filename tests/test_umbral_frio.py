"""Umbral de frío sin penalidad y pendiente de tendencia de frío
(`ParametrosMC.umbral_frio_sin_penalidad`, `pendiente_tendencia_frio`;
Sobol de la revisión del director, 2026-12-04)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import src.monte_carlo as m  # noqa: E402


def test_defaults_son_el_caso_base():
    p = m.ParametrosMC()
    assert p.umbral_frio_sin_penalidad == m._HORAS_FRIO_MEDIA
    assert p.pendiente_tendencia_frio == 0.0
    h = np.linspace(0, 1600, 321)
    np.testing.assert_array_equal(m._media_factor_frio(h), m._media_factor_frio(h, m._HORAS_FRIO_MEDIA))


@pytest.mark.parametrize("umbral", [720.0, 870.0, 1015.0])
def test_umbral_desplaza_la_funcion_con_ancho_fijo(umbral):
    """Severo = umbral - 200 h: la zona moderada se desplaza sin cambiar de forma."""
    d = umbral - m._HORAS_FRIO_MEDIA
    h = np.linspace(umbral - m.ANCHO_ZONA_FRIO, umbral + 300, 201)
    np.testing.assert_allclose(m._media_factor_frio(h, umbral), m._media_factor_frio(h - d), atol=1e-12)
    assert m._media_factor_frio(np.array([umbral]), umbral)[0] == 1.0
    assert m._media_factor_frio(np.array([umbral - m.ANCHO_ZONA_FRIO]), umbral)[0] == pytest.approx(0.70)
    # Continuidad en el severo (rama severa 0,40 + 0,30 h / severo).
    s = umbral - m.ANCHO_ZONA_FRIO
    izq, der = m._media_factor_frio(np.array([s - 1e-9, s]), umbral)
    assert izq == pytest.approx(der, abs=1e-9)


def test_rendimiento_ideal_no_se_renormaliza():
    """El ideal sigue calibrado con 998,7 h: bajar el umbral sube el rendimiento medio."""
    base = m.ParametrosMC(n_simulaciones=4000, deterministico=False)
    bajo = m.ParametrosMC(n_simulaciones=4000, umbral_frio_sin_penalidad=720.0)
    y_base = m.simulate_yields(base, np.random.default_rng(0))[:, 11:].mean()
    y_bajo = m.simulate_yields(bajo, np.random.default_rng(0))[:, 11:].mean()
    assert m.RENDIMIENTO_IDEAL_KG_HA == pytest.approx(3000.0 / m._producto_esperado_factores())
    assert y_bajo / y_base == pytest.approx(0.9849 / 0.8927, rel=0.02)


def test_pendiente_desplaza_la_media_de_frio():
    p = m.ParametrosMC(pendiente_tendencia_frio=-11.92)
    frio, calor = m.medias_climaticas(p)
    años = p.anio_cero_proyecto + np.arange(1, p.n_años + 1) - m.ANIO_FIN_SERIE_CLIMATICA
    np.testing.assert_allclose(frio[0], m._HORAS_FRIO_MEDIA - 11.92 * años)
    np.testing.assert_allclose(calor[0], m._CALOR_VERANO_MEDIA)


def test_pendiente_y_estres_son_excluyentes():
    with pytest.raises(ValueError):
        m.medias_climaticas(m.ParametrosMC(pendiente_tendencia_frio=1.0, estres_climatico=True))


def test_umbral_menor_al_ancho_falla():
    with pytest.raises(ValueError):
        m.medias_climaticas(m.ParametrosMC(umbral_frio_sin_penalidad=150.0))
