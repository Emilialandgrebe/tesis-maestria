"""Dataset de los sustitutos de la revisión del director (punto 5).

Dos diseños LHS independientes sobre las 8 variables del Sobol de la
revisión: train 2.400 puntos (semilla LHS 42) y test 600 (semilla 2026),
1.000 simulaciones antitéticas por punto (semilla del Monte Carlo 42).

Salida: data/processed/dataset_ml_revision_train.parquet y _test.parquet.

Uso:
    python scripts/dataset_revision.py [train|test|ambos]
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.dataset_ml import generar_dataset_revision  # noqa: E402

DISEÑOS = {"train": (2_400, 42), "test": (600, 2026)}

if __name__ == "__main__":
    cual = sys.argv[1] if len(sys.argv) > 1 else "ambos"
    for nombre, (n, semilla) in DISEÑOS.items():
        if cual not in (nombre, "ambos"):
            continue
        df = generar_dataset_revision(n, semilla)
        ruta = RAIZ / "data" / "processed" / f"dataset_ml_revision_{nombre}.parquet"
        df.to_parquet(ruta)
        print(f"Guardado en {ruta} ({len(df)} filas)", flush=True)
