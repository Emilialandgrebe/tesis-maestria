"""Modelos sustitutos de la revisión del director (punto 5).

Datos: data/processed/dataset_ml_revision_{train,test}.parquet
(`scripts/dataset_revision.py`: dos LHS independientes, 2.400 / 600 puntos,
1.000 simulaciones por punto, bayesiano + TCR, 8 variables).

1. Random Forest y LightGBM por objetivo (VAN medio y CVaR 10 %): R², RMSE
   y MAE en test.
2. Importancia por permutación (en test, 30 repeticiones, caída de R²) del
   mejor modelo de cada objetivo, junto al ST del Sobol directo
   (data/processed/sobol_indices_revision.parquet).
3. Sobol con N = 2^14 sobre el mejor sustituto (mismo problema, misma
   discretización del desplazamiento de cosecha), para comparar con el
   Sobol directo (N = 256).
4. Frontera de viabilidad: grilla w x rendimiento con el resto en su valor
   central = caso base (TCR 1, recargo de CAPEX 0, umbral de frío 998,7 h,
   sin tendencia de frío, P(bajo|alto) 0,65, sin desplazamiento) y, en un
   segundo panel, en su extremo favorable (TCR 0,8, CAPEX -20 %, umbral
   720 h, tendencia +3,82 h/año, P(bajo|alto) 0,50, cosecha un año antes);
   curvas VAN medio = 0 y CVaR 10 % = 0 donde existen.

Salidas:
  outputs/sustitutos_revision_metricas.csv
  outputs/sustitutos_revision_importancia.csv
  outputs/sobol_sustituto_revision.csv
  outputs/frontera_viabilidad_revision.csv
  outputs/figuras/frontera_viabilidad_w_rendimiento.png (200 dpi)

Uso:
    python scripts/sustitutos_revision.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from matplotlib import ticker  # noqa: E402
from SALib.sample import sobol as sobol_sample  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.sensibilidad import (  # noqa: E402
    PROBLEMA_SOBOL_REVISION,
    RUTA_SOBOL_REVISION,
    _discretizar_desplazamiento,
    indices_sobol,
)

SEMILLA = 42
DPI = 200
N_SOBOL_SUSTITUTO = 2**14
FEATURES = PROBLEMA_SOBOL_REVISION["names"]
OBJETIVOS = {"van_neto_medio_usd": "VAN medio", "cvar_10_usd": "CVaR 10 %"}
CENTRO = {
    "factor_ars": 1.0, "capex_extra_pct": 0.0, "umbral_frio_sin_penalidad": 998.7,
    "pendiente_tendencia_frio": 0.0, "p_bajo_si_alto": 0.65, "desplazamiento_cosecha": 0,
}
FAVORABLE = {
    "factor_ars": 0.8, "capex_extra_pct": -0.20, "umbral_frio_sin_penalidad": 720.0,
    "pendiente_tendencia_frio": 3.82, "p_bajo_si_alto": 0.50, "desplazamiento_cosecha": -1,
}
CONTEXTOS = {"central": CENTRO, "favorable": FAVORABLE}
DIR_PROC = RAIZ / "data" / "processed"
DIR_OUT = RAIZ / "outputs"


def modelos() -> dict:
    return {
        "RandomForest": RandomForestRegressor(n_estimators=500, random_state=SEMILLA, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=1_000, learning_rate=0.03, num_leaves=31,
                                  random_state=SEMILLA, verbosity=-1),
    }


def entrenar(train: pd.DataFrame, test: pd.DataFrame):
    metricas, mejores = [], {}
    for obj in OBJETIVOS:
        for nombre, mod in modelos().items():
            mod.fit(train[FEATURES], train[obj])
            pred = mod.predict(test[FEATURES])
            r2 = r2_score(test[obj], pred)
            metricas.append({"objetivo": obj, "modelo": nombre, "r2_test": r2,
                             "rmse_test": root_mean_squared_error(test[obj], pred),
                             "mae_test": mean_absolute_error(test[obj], pred)})
            if obj not in mejores or r2 > mejores[obj][2]:
                mejores[obj] = (nombre, mod, r2)
    return pd.DataFrame(metricas), mejores


def importancia(mejores: dict, test: pd.DataFrame, sobol_directo: pd.DataFrame | None) -> pd.DataFrame:
    filas = []
    for obj, (nombre, mod, _) in mejores.items():
        perm = permutation_importance(mod, test[FEATURES], test[obj], scoring="r2",
                                      n_repeats=30, random_state=SEMILLA, n_jobs=-1)
        st = (sobol_directo[sobol_directo["metrica"] == obj].set_index("parametro")["ST"]
              if sobol_directo is not None else pd.Series(dtype=float))
        for j, f in enumerate(FEATURES):
            filas.append({"objetivo": obj, "modelo": nombre, "parametro": f,
                          "perm_media": perm.importances_mean[j], "perm_std": perm.importances_std[j],
                          "st_sobol_directo": st.get(f, np.nan)})
    df = pd.DataFrame(filas)
    df["perm_normalizada"] = df["perm_media"] / df.groupby("objetivo")["perm_media"].transform("sum")
    return df


def _predecir(mod, x: np.ndarray) -> np.ndarray:
    x = x.copy()
    j = FEATURES.index("desplazamiento_cosecha")
    x[:, j] = _discretizar_desplazamiento(x[:, j])
    return mod.predict(pd.DataFrame(x, columns=FEATURES))


def sobol_sustituto(mejores: dict) -> pd.DataFrame:
    muestra = sobol_sample.sample(PROBLEMA_SOBOL_REVISION, N_SOBOL_SUSTITUTO,
                                  calc_second_order=False, seed=SEMILLA)
    salidas = np.column_stack([_predecir(mejores[o][1], muestra) for o in OBJETIVOS])
    df = indices_sobol(PROBLEMA_SOBOL_REVISION, salidas, list(OBJETIVOS), SEMILLA, 100)
    df["modelo"] = df["metrica"].map(lambda o: mejores[o][0])
    df["n_base"] = N_SOBOL_SUSTITUTO
    return df


def frontera(mejores: dict) -> pd.DataFrame:
    w = np.linspace(0, 1, 101)
    rend = np.linspace(2000, 4000, 101)
    W, R = np.meshgrid(w, rend)
    bloques = []
    for nombre, resto in CONTEXTOS.items():
        base = pd.DataFrame({"peso_exportacion": W.ravel(), "rendimiento_plena_kg_ha": R.ravel(), **resto})
        x = base[FEATURES].to_numpy(dtype=float)
        for obj in OBJETIVOS:
            base[obj] = _predecir(mejores[obj][1], x)
        base["contexto"] = nombre
        bloques.append(base)
    return pd.concat(bloques, ignore_index=True)


def _coma(v: float, d: int = 0) -> str:
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _panel(ax, df: pd.DataFrame, titulo: str, lim: float):
    w = np.sort(df["peso_exportacion"].unique())
    rend = np.sort(df["rendimiento_plena_kg_ha"].unique())
    van = df.pivot(index="rendimiento_plena_kg_ha", columns="peso_exportacion",
                   values="van_neto_medio_usd").to_numpy() / 1e6
    cvar = df.pivot(index="rendimiento_plena_kg_ha", columns="peso_exportacion",
                    values="cvar_10_usd").to_numpy() / 1e6
    im = ax.contourf(w, rend, van, levels=np.linspace(-lim, lim, 25), cmap="RdYlGn", extend="both")
    nota = []
    if van.min() < 0 < van.max():
        cs = ax.contour(w, rend, van, levels=[0], colors="black", linewidths=2)
        ax.clabel(cs, fmt={0: "VAN medio = 0"}, fontsize=8)
    else:
        nota.append(f"VAN medio < 0 en toda la grilla\n(máximo {_coma(van.max(), 2)} M USD)")
    if cvar.min() < 0 < cvar.max():
        cs = ax.contour(w, rend, cvar, levels=[0], colors="black", linewidths=2, linestyles="--")
        ax.clabel(cs, fmt={0: "CVaR 10 % = 0"}, fontsize=8)
    else:
        nota.append(f"CVaR 10 % < 0 en toda la grilla\n(máximo {_coma(cvar.max(), 2)} M USD)")
    if nota:
        ax.text(0.97, 0.03, "\n".join(nota), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999"))
    ax.plot(0.0, 3000, marker="o", color="#1f3b73", markersize=7, linestyle="none",
            label="Importador, 3.000 kg/ha")
    ax.plot(0.5, 3000, marker="s", color="#1f3b73", markersize=7, linestyle="none",
            label="Mixto, 3.000 kg/ha")
    ax.set_xlabel("Peso de la paridad de exportación w\n(0 = importador, E[μ] = 4,0; 1 = exportador, 2,5)")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _coma(v)))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _coma(v, 1)))
    ax.set_title(titulo, fontsize=9.5)
    return im


def figura_frontera(df: pd.DataFrame, train: pd.DataFrame, ruta: Path) -> None:
    lim = float(np.abs(df["van_neto_medio_usd"]).max()) / 1e6
    fig, ejes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    titulos = {
        "central": "Resto en su valor central\n(TCR 1; CAPEX 0 %; umbral de frío 998,7 h; sin tendencia; P(bajo|alto) 0,65; cosecha año 7)",
        "favorable": "Resto en su extremo favorable\n(TCR 0,8; CAPEX −20 %; umbral de frío 720 h; tendencia +3,82 h/año; P(bajo|alto) 0,50; cosecha año 6)",
    }
    for ax, (ctx, titulo) in zip(ejes, titulos.items()):
        im = _panel(ax, df[df["contexto"] == ctx], titulo, lim)
    ejes[0].set_ylabel("Rendimiento a plena producción (kg verdes/ha)")
    ejes[0].legend(loc="upper left", fontsize=8)
    cbar = fig.colorbar(im, ax=ejes, shrink=0.9)
    cbar.set_label("VAN medio según el sustituto (millones de USD)")
    cbar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _coma(v, 1)))
    fig.suptitle("Frontera de viabilidad w × rendimiento (sustituto del modelo bayesiano + TCR; "
                 "120 ha, tasa 14,23 %)", fontsize=11)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    train = pd.read_parquet(DIR_PROC / "dataset_ml_revision_train.parquet")
    test = pd.read_parquet(DIR_PROC / "dataset_ml_revision_test.parquet")
    sobol_directo = pd.read_parquet(RUTA_SOBOL_REVISION) if RUTA_SOBOL_REVISION.exists() else None
    pd.set_option("display.width", 220)

    met, mejores = entrenar(train, test)
    met.to_csv(DIR_OUT / "sustitutos_revision_metricas.csv", index=False)
    print(met.round(4).to_string(index=False), "\n")

    imp = importancia(mejores, test, sobol_directo)
    imp.to_csv(DIR_OUT / "sustitutos_revision_importancia.csv", index=False)
    print(imp.round(4).to_string(index=False), "\n")

    sob = sobol_sustituto(mejores)
    sob.to_csv(DIR_OUT / "sobol_sustituto_revision.csv", index=False)
    print(sob.round(4).to_string(index=False), "\n")

    fr = frontera(mejores)
    fr.to_csv(DIR_OUT / "frontera_viabilidad_revision.csv", index=False)
    figura_frontera(fr, train, DIR_OUT / "figuras" / "frontera_viabilidad_w_rendimiento.png")
    print(fr.groupby("contexto")[list(OBJETIVOS)].max())
    print("Máximos en el dataset (train):", train[list(OBJETIVOS)].max().to_dict())
