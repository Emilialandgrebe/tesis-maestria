"""Figuras de la revisión del director (2026-12), 200 dpi, coma decimal.

- outputs/figuras/tornado_sobol_revision.png: S1 y ST (IC95 bootstrap) del
  VAN medio y del CVaR 10 %, Sobol directo de la revisión
  (data/processed/sobol_indices_revision.parquet), con el ST del Sobol sobre
  el sustituto (N = 2^14, outputs/sobol_sustituto_revision.csv) si existe.

- outputs/figuras/07b_descomposicion_varianza_bayes_tcr.png: fracción de la
  varianza del VAN por fuente con precio bayesiano importador + TCR
  (outputs/descomposicion_varianza_base_precio_bayes_importador_fracciones.csv).
  Mismo estilo, tamaño (300 dpi), paleta y escala que la 07
  (scripts/figuras_tesis_2.py), para poder compararlas.

(La figura 10, fan chart, la genera scripts/tabla9_bayes.py, y la frontera
de viabilidad scripts/sustitutos_revision.py.)

Uso:
    python scripts/figuras_revision.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import ticker  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.sensibilidad import RUTA_SOBOL_REVISION  # noqa: E402

DPI = 200
NOMBRE = {
    "peso_exportacion": "Peso de la paridad de exportación (w)",
    "rendimiento_plena_kg_ha": "Rendimiento a plena producción",
    "factor_ars": "Tipo de cambio real (costos en pesos)",
    "capex_extra_pct": "Recargo de CAPEX (±20 %)",
    "umbral_frio_sin_penalidad": "Umbral de frío sin penalidad (720–1.015 h)",
    "pendiente_tendencia_frio": "Tendencia de horas de frío (IC95 de Sen)",
    "p_bajo_si_alto": "Vecería: P(año bajo | alto)",
    "desplazamiento_cosecha": "Año de primera cosecha (−1/0/+1)",
}
METRICAS = {"van_neto_medio_usd": "VAN medio", "cvar_10_usd": "CVaR 10 %"}


def coma(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def tornado(salida: Path) -> None:
    sob = pd.read_parquet(RUTA_SOBOL_REVISION)
    ruta_sust = RAIZ / "outputs" / "sobol_sustituto_revision.csv"
    sust = pd.read_csv(ruta_sust) if ruta_sust.exists() else None
    fig, ejes = plt.subplots(1, 2, figsize=(13.5, 5))
    for ax, (met, nombre) in zip(ejes, METRICAS.items()):
        sub = sob[sob["metrica"] == met].sort_values("ST")
        y = np.arange(len(sub))
        ax.barh(y + 0.2, sub["ST"], height=0.38, xerr=sub["ST_conf"], color="#2C5F8A",
                error_kw=dict(ecolor="#333333", lw=1, capsize=2.5), label="ST (Sobol directo)")
        ax.barh(y - 0.2, sub["S1"], height=0.38, xerr=sub["S1_conf"], color="#9DB9D5",
                error_kw=dict(ecolor="#333333", lw=1, capsize=2.5), label="S1 (Sobol directo)")
        if sust is not None:
            st_s = sust[sust["metrica"] == met].set_index("parametro")["ST"].reindex(sub["parametro"])
            ax.scatter(st_s.to_numpy(), y + 0.2, marker="D", color="#B5432A", s=22, zorder=3,
                       label="ST sobre el sustituto (N = 2¹⁴)")
        for yi, (st, conf) in enumerate(zip(sub["ST"], sub["ST_conf"])):
            ax.text(max(st + conf, 0) + 0.012, yi + 0.2, coma(st), va="center", fontsize=7.5)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["parametro"].map(NOMBRE))
        ax.set_xlim(0, max(0.6, float((sub["ST"] + sub["ST_conf"]).max()) + 0.12))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: coma(v, 1)))
        ax.set_xlabel("Índice de Sobol")
        ax.set_title(f"{nombre}   (ΣS1 = {coma(sub['S1'].sum())})", fontsize=10)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    ejes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Sensibilidad global, modelo bayesiano + tipo de cambio real (venta en verde, 120 ha, "
                 "tasa 14,23 %; N = 256, 2.560 evaluaciones de 1.000 simulaciones; IC 95 % bootstrap)",
                 fontsize=10)
    fig.tight_layout()
    salida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(salida, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _coma(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def descomposicion_bayes_tcr(ruta: Path) -> None:
    """Réplica de la figura 07 (`scripts/figuras_tesis_2.py::fig_descomposicion`)
    con la corrida bayes importador + TCR; agrega la fuente TCR."""
    d = pd.read_csv(RAIZ / "outputs" / "descomposicion_varianza_base_precio_bayes_importador_fracciones.csv")
    nombres = {"precio": "Precio", "tcr": "TCR", "opex": "OPEX", "plantas": "Falla de plantas",
               "clima": "Clima", "veceria": "Vecería"}
    d = d.sort_values("fraccion_al_quitar", ascending=False)
    x = np.arange(len(d))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for desplaz, col, etiqueta, color in (
        (-w / 2, "fraccion_al_quitar", "Al quitar la fuente (1 − Var sin / Var total)", "#2C5F8A"),
        (w / 2, "fraccion_sola", "Con la fuente sola (Var sola / Var total)", "#8FB3D9"),
    ):
        val = d[col].to_numpy() * 100
        err = np.vstack([val - d[f"{col}_ic95_inf"] * 100, d[f"{col}_ic95_sup"] * 100 - val])
        ax.bar(x + desplaz, val, w, yerr=err, color=color, label=etiqueta,
               error_kw=dict(ecolor="#555555", capsize=3, lw=1))
        for xi, v, e in zip(x + desplaz, val, err[1]):
            ax.text(xi, v + e + 1.0, _coma(v, 1), ha="center", fontsize=8)
    ax.set_xticks(x, d["fuente"].map(nombres))
    ax.set_ylabel("Fracción de la varianza del VAN (%)")
    ax.set_ylim(0, 85)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _coma(v, 0)))
    ax.set_title("Descomposición de la varianza del VAN por fuente de riesgo "
                 "(caso base verde, bayes importador + TCR)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.text(0.99, -0.01, "10.000 simulaciones antitéticas por corrida; precio bayesiano régimen importador "
             "(w = 0) y tipo de cambio real estocástico; barras de error: IC 95 % bootstrap "
             "(scripts/descomponer_varianza.py).", ha="right", va="top", fontsize=7.5, color="#555555",
             wrap=True)
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    dir_fig = RAIZ / "outputs" / "figuras"
    for nombre, funcion in (("tornado_sobol_revision.png", tornado),
                            ("07b_descomposicion_varianza_bayes_tcr.png", descomposicion_bayes_tcr)):
        funcion(dir_fig / nombre)
        print(f"Guardado en {dir_fig / nombre}")
