"""Figuras de la revisión del director (2026-12), 200 dpi, coma decimal.

- outputs/figuras/tornado_sobol_revision.png: S1 y ST (IC95 bootstrap) del
  VAN medio y del CVaR 10 %, Sobol directo de la revisión
  (data/processed/sobol_indices_revision.parquet), con el ST del Sobol sobre
  el sustituto (N = 2^14, outputs/sobol_sustituto_revision.csv) si existe.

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
    "precision_factor_frio": "κ frío",
    "precision_factor_calor": "κ calor",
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


if __name__ == "__main__":
    ruta = RAIZ / "outputs" / "figuras" / "tornado_sobol_revision.png"
    tornado(ruta)
    print(f"Guardado en {ruta}")
