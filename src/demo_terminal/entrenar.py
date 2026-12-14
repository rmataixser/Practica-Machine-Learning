"""Entrena el Random Forest del notebook 07 con todo el train y lo guarda.

Se puede ejecutar a mano:   python -m src.demo_terminal.entrenar
La app también lo llama sola la primera vez, si no encuentra el modelo guardado.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.demo_terminal import rutas
from src.preprocesado import crear_pipeline


def leer_hiperparametros():
    """Lee los hiperparámetros que eligió la búsqueda del notebook 07."""
    tabla = pd.read_csv(rutas.HIPERPARAMETROS_RF)
    fila = tabla.iloc[0]
    return {
        "max_features": float(fila["max_features"]),
        "min_samples_leaf": int(fila["min_samples_leaf"]),
        "n_estimators": int(fila["n_estimators"]),
    }


def entrenar_y_guardar():
    """Entrena el Random Forest con todo el train de gold y lo guarda en resultados/modelos/."""
    hiperparametros = leer_hiperparametros()
    print(f"Hiperparámetros del notebook 07: {hiperparametros}")

    train = pd.read_parquet(rutas.TRAIN_GOLD)
    X = train.drop(columns="price")
    y = np.log(train["price"])          # el modelo trabaja con log(precio), como en los notebooks

    bosque = RandomForestRegressor(**hiperparametros, n_jobs=-1, random_state=42)
    modelo = crear_pipeline("arbol", bosque)

    print(f"Entrenando con {len(train)} anuncios (puede tardar un minuto)...")
    modelo.fit(X, y)

    rutas.MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, rutas.MODELO, compress=3)
    print(f"Modelo guardado en {rutas.MODELO}")
    return modelo


if __name__ == "__main__":
    entrenar_y_guardar()
