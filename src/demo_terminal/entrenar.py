"""Entrena el modelo final (el gradient boosting del notebook 11) con todo el train y lo guarda.

Normalmente lo guarda el notebook 11. Si la demo no lo encuentra, lo entrena con esta función.
Se puede ejecutar a mano:   python -m src.demo_terminal.entrenar
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.demo_terminal import rutas
from src.preprocesado import crear_pipeline

COLS_PRECIO_MEDIO_FINAL = ["zona"]   # variables elegidas en el notebook 10


def leer_hiperparametros():
    """Lee los hiperparámetros que eligió el notebook 08."""
    tabla = pd.read_csv(rutas.HIPERPARAMETROS_GB)
    fila = tabla.iloc[0]
    return {
        "learning_rate": float(fila["learning_rate"]),
        "max_iter": int(fila["max_iter"]),
        "max_leaf_nodes": int(fila["max_leaf_nodes"]),
        "min_samples_leaf": int(fila["min_samples_leaf"]),
    }


def entrenar_y_guardar():
    """Entrena el gradient boosting con todo el train de gold y lo guarda en resultados/modelos/."""
    hiperparametros = leer_hiperparametros()
    print(f"Hiperparámetros del notebook 08: {hiperparametros}")

    train = pd.read_parquet(rutas.TRAIN_GOLD)
    X = train.drop(columns="price")
    y = np.log(train["price"])          # el modelo trabaja con log(precio), como en los notebooks

    # early_stopping=False: usa siempre todos los árboles, igual que en el notebook 08
    boosting = HistGradientBoostingRegressor(**hiperparametros, early_stopping=False, random_state=42)
    modelo = crear_pipeline("arbol", boosting, cols_precio_medio=COLS_PRECIO_MEDIO_FINAL)

    print(f"Entrenando con {len(train)} anuncios (puede tardar un minuto)...")
    modelo.fit(X, y)

    rutas.MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, rutas.MODELO, compress=3)
    print(f"Modelo guardado en {rutas.MODELO}")
    return modelo


if __name__ == "__main__":
    entrenar_y_guardar()