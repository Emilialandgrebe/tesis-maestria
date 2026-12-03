"""Sobol de la revisión del director (punto 4): precio bayesiano + TCR.

8 variables (PROBLEMA_SOBOL_REVISION en src/sensibilidad.py), tasa 14,23 %
y 120 ha fijas, n_base 256 (2.560 evaluaciones de 1.000 simulaciones
antitéticas), bootstrap 100, semilla 42.

Salida: data/processed/sobol_indices_revision.parquet (+ _evaluaciones) y
outputs/sobol_revision.csv.

Uso:
    python scripts/sobol_revision.py [n_base]
"""

from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.sensibilidad import analizar_sobol_revision  # noqa: E402

if __name__ == "__main__":
    n_base = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    ind = analizar_sobol_revision(n_base=n_base, n_simulaciones=1_000, semilla=42, num_resamples=100)
    ind.to_csv(RAIZ / "outputs" / "sobol_revision.csv", index=False)
    print(ind.round(3).to_string(index=False))
