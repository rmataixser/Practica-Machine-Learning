"""Rutas de los archivos que usa la demo, relativas a la raíz del repositorio."""

from pathlib import Path

# Este archivo está en src/demo_terminal/, así que la raíz del repo está dos carpetas más arriba
RAIZ = Path(__file__).resolve().parents[2]

TRAIN_GOLD = RAIZ / "data" / "gold" / "train_nocat.parquet"
HIPERPARAMETROS_GB = RAIZ / "resultados" / "hiperparametros" / "08_gradient_boosting.csv"
RESULTADOS_GB = RAIZ / "resultados" / "08_gradient_boosting.csv"
MODELO = RAIZ / "resultados" / "modelos" / "demo_gradient_boosting.joblib"
