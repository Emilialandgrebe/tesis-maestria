"""Tabla 9 y prueba predictiva de la revisión del director (puntos 2 y 3).

Tabla 9 (escenario base, caso en verde, 120 ha, tasa 14,23 %, motor por
defecto: clima, vecería, plantas, OPEX estocástico, quebrantos), con y sin
tipo de cambio real estocástico, 10.000 simulaciones antitéticas, semilla
42 (`run_monte_carlo_antitetico`):

  a) AR(1) en niveles, precio 4 USD/kg verde;
  b) bayesiano, mu fijo en 4 y (phi, sigma) fijos en la mediana de la posterior;
  c) bayesiano, mu fijo en 4 y (phi, sigma) de la posterior completa;
  d) bayesiano importador (w = 0, E[mu] = 4,0);
  e) bayesiano mixto (w = 0,5, E[mu] = 3,25);
  f) bayesiano exportador (w = 1, E[mu] = 2,5).

a -> b: forma del proceso (arranque en mu, corrección de convexidad, phi y
sigma puntuales distintos de los del AR(1)); b -> c: incertidumbre de phi y
sigma; c -> d: incertidumbre del nivel mu dentro de un régimen (desvío log
0,10); d -> e -> f: mezcla de regímenes.

Columnas: VAN medio, P5, P50, P95, desvío, P(VAN<0), CVaR 10 % (promedio del
10 % peor) y TIR mediana.

Prueba predictiva (sección 7.2.2): cociente P95/P5 del precio del año 20
para a)-f) (con las mismas trayectorias de precio de la Tabla 9, sin TCR).

Figura 10: fan chart AR(1) vs bayesiano importador vs mixto.

Salidas:
  outputs/tabla9_bayes.csv
  outputs/predictiva_p95_p5_a20.csv
  outputs/figuras/10_fan_chart_ar_vs_bayesiano.png (200 dpi)

Uso:
    python scripts/tabla9_bayes.py [n_simulaciones]
"""

from __future__ import annotations

import sys
import time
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

from src.costos import ParametrosCostos  # noqa: E402
from src.monte_carlo import ParametrosMC, resumen_financiero, run_monte_carlo_antitetico  # noqa: E402
from src.precio_bayesiano import ParametrosPrecioBayes, cargar_posterior  # noqa: E402
from src.precio_estocastico import ParametrosPrecioAR1  # noqa: E402

SEMILLA = 42
DPI = 200
SALIDA_TABLA = RAIZ / "outputs" / "tabla9_bayes.csv"
SALIDA_PRED = RAIZ / "outputs" / "predictiva_p95_p5_a20.csv"
SALIDA_FIG = RAIZ / "outputs" / "figuras" / "10_fan_chart_ar_vs_bayesiano.png"


def especificaciones() -> dict[str, tuple[str, object]]:
    """etiqueta -> (modo_precio, precio_params)."""
    post = cargar_posterior()
    phi_med, sigma_med = float(post["phi"].median()), float(post["sigma"].median())
    mu4 = dict(media_exportacion=4.0, media_importacion=4.0, desvio_log_paridad=0.0)
    return {
        "a) AR(1) niveles, precio 4": ("ar1", ParametrosPrecioAR1(escenario="base")),
        "b) bayes, mu = 4, phi y sigma en la mediana": (
            "bayesiano", ParametrosPrecioBayes(**mu4, phi_fijo=phi_med, sigma_fijo=sigma_med)),
        "c) bayes, mu = 4, phi y sigma de la posterior": ("bayesiano", ParametrosPrecioBayes(**mu4)),
        "d) bayes importador (w = 0)": ("bayesiano", ParametrosPrecioBayes(escenario="importador")),
        "e) bayes mixto (w = 0,5)": ("bayesiano", ParametrosPrecioBayes(escenario="mixto")),
        "f) bayes exportador (w = 1)": ("bayesiano", ParametrosPrecioBayes(escenario="exportador")),
    }


def correr(modo: str, precio_params, tcr: bool, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(VAN, TIR, precios (n, 20)) de una corrida."""
    params = ParametrosMC(n_simulaciones=n, semilla=SEMILLA, modo_precio=modo,
                          factor_ars_estocastico=tcr)
    costos = ParametrosCostos(hectareas=params.hectareas)
    df = run_monte_carlo_antitetico(params, costos, precio_params)
    r = resumen_financiero(df, costos)
    precios = df.pivot(index="simulacion", columns="año", values="precio_usd_kg").to_numpy()
    return r["van_neto_usd"].to_numpy(), r["tir"].to_numpy(), precios


def resumir(van: np.ndarray, tir: np.ndarray) -> dict:
    p5, p50, p95 = np.percentile(van, [5, 50, 95])
    n_peores = max(1, int(np.ceil(0.10 * len(van))))
    return {
        "van_medio": van.mean(), "p5": p5, "p50": p50, "p95": p95,
        "desvio": van.std(ddof=1), "p_van_neg": float((van < 0).mean()),
        "cvar_10": float(np.sort(van)[:n_peores].mean()),
        "tir_mediana": float(np.nanmedian(tir)) if np.isfinite(tir).any() else float("nan"),
    }


def _banda(ax, precios: np.ndarray, color: str, titulo: str) -> None:
    años = np.arange(1, precios.shape[1] + 1)
    venta = años >= 7
    a, p = años[venta], precios[:, venta]
    q = np.percentile(p, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(a, q[0], q[4], color=color, alpha=0.18, label="P5–P95")
    ax.fill_between(a, q[1], q[3], color=color, alpha=0.38, label="P25–P75")
    ax.plot(a, q[2], color=color, linewidth=2, label="Mediana")
    ax.plot(a, p.mean(axis=0), color="black", linestyle="--", linewidth=1.1, label="Media")
    ax.axvspan(0, 6.5, color="#DDDDDD", alpha=0.5)
    ax.text(3.25, 0.25, "Sin venta\n(años 1–6)", ha="center", va="bottom", fontsize=8, color="#555555")
    ratio = q[4][-1] / q[0][-1]
    ax.text(19.6, 9.6, f"P95/P5 año 20 = {ratio:.2f}".replace(".", ","), ha="right", va="top", fontsize=8.5)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xlabel("Año del proyecto")
    ax.set_title(titulo, fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)


def figura_10(precios: dict[str, np.ndarray]) -> None:
    paneles = [
        ("a) AR(1) niveles, precio 4", "#2C5F8A", "AR(1) en niveles\n(revierte a 4 USD/kg verde)"),
        ("d) bayes importador (w = 0)", "#7A4A9A", "Bayesiano importador (w = 0)\nE[μ] = 4,0; φ y σ de la posterior"),
        ("e) bayes mixto (w = 0,5)", "#B5432A", "Bayesiano mixto (w = 0,5)\nE[μ] = 3,25 (mezcla 2,5 / 4,0)"),
    ]
    fig, ejes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, (clave, color, titulo) in zip(ejes, paneles):
        _banda(ax, precios[clave], color, titulo)
    ejes[0].set_ylabel("Precio en verde (USD/kg verde, constantes 2026)")
    ejes[-1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=8)
    n = precios[paneles[0][0]].shape[0]
    fig.suptitle(f"Precio simulado en verde: AR(1) frente al bayesiano "
                 f"({n:,} trayectorias antitéticas)".replace(",", "."), fontsize=11)
    fig.tight_layout()
    SALIDA_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA_FIG, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    inicio = time.time()
    filas, pred, precios_sin_tcr = [], [], {}
    for etiqueta, (modo, pp) in especificaciones().items():
        for tcr in (False, True):
            van, tir, precios = correr(modo, pp, tcr, n)
            filas.append({"especificacion": etiqueta, "tcr": "con TCR" if tcr else "sin TCR",
                          **resumir(van, tir)})
            if not tcr:
                precios_sin_tcr[etiqueta] = precios
                p5, p50, p95 = np.percentile(precios[:, 19], [5, 50, 95])
                pred.append({"especificacion": etiqueta, "p5_a20": p5, "p50_a20": p50,
                             "p95_a20": p95, "media_a20": precios[:, 19].mean(),
                             "p95_p5_a20": p95 / p5})
            print(f"{etiqueta} / tcr={tcr} ({time.time() - inicio:.0f}s)", flush=True)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA_TABLA, index=False)
    pred = pd.DataFrame(pred)
    pred.to_csv(SALIDA_PRED, index=False)
    figura_10(precios_sin_tcr)
    pd.set_option("display.width", 250)
    print(tabla.round(3).to_string(index=False))
    print(pred.round(3).to_string(index=False))
    print(f"Guardado en {SALIDA_TABLA}, {SALIDA_PRED} y {SALIDA_FIG}")
