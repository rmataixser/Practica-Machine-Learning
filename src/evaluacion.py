from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold

SEMILLA = 42
N_FOLDS = 5
OBJETIVO = "price"
COLUMNAS_GRUPO = ["city", "location", "property_type", "Total_Area", "price"]

RUTA_TRAIN = "../data/silver/train.csv"
CARPETA_RESULTADOS = "../resultados"


# Carga el train limpio.
def cargar_train(ruta=RUTA_TRAIN) -> pd.DataFrame:
    df = pd.read_csv(ruta, parse_dates=["date_added"])
    df["location_id"] = df["location_id"].astype(str)
    return df


# Separa las variables explicativas y el objetivo en log.
def separar_X_y(df: pd.DataFrame, columnas=None):
    if columnas is None:
        columnas = [c for c in df.columns if c != OBJETIVO]
    X = df[columnas].copy()
    y = np.log(df[OBJETIVO])
    return X, y


# Crea los grupos de posibles gemelos.
def crear_grupos(df: pd.DataFrame) -> pd.Series:
    return df.groupby(COLUMNAS_GRUPO, sort=False).ngroup()


# Genera los mismos folds para todos los modelos.
def obtener_folds(df: pd.DataFrame, n_folds=N_FOLDS, semilla=SEMILLA):
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
    return list(cv.split(df, y=df["city"], groups=crear_grupos(df)))


# Calcula las métricas de evaluación.
def calcular_metricas(y_log, pred_log) -> dict:
    y_log = np.asarray(y_log)
    pred_log = np.asarray(pred_log)
    y_eur = np.exp(y_log)
    pred_eur = np.exp(pred_log)

    return {
        "rmse_log": np.sqrt(mean_squared_error(y_log, pred_log)),
        "mae_log": mean_absolute_error(y_log, pred_log),
        "error_pct_mediano": np.median(np.abs(pred_eur - y_eur) / y_eur) * 100,
        "mae_eur": mean_absolute_error(y_eur, pred_eur),
        "r2_log": r2_score(y_log, pred_log),
    }


# Evalúa el modelo mediante validación cruzada.
def evaluar_modelo(modelo, df: pd.DataFrame, nombre: str, columnas=None,
                   folds=None, verbose=True):
    X, y = separar_X_y(df, columnas)

    if folds is None:
        folds = obtener_folds(df)

    filas = []
    pred_oof = pd.Series(np.nan, index=df.index, name="pred_log")

    for i, (idx_tr, idx_val) in enumerate(folds, start=1):
        m = clone(modelo)
        m.fit(X.iloc[idx_tr], y.iloc[idx_tr])
        pred = m.predict(X.iloc[idx_val])
        pred_oof.iloc[idx_val] = pred

        filas.append({
            "modelo": nombre,
            "fold": i,
            **calcular_metricas(y.iloc[idx_val], pred)
        })

        if verbose:
            print(f"{nombre} | fold {i}: RMSE log = {filas[-1]['rmse_log']:.4f}")

    resultados = pd.DataFrame(filas)
    metricas = [c for c in resultados.columns if c not in ("modelo", "fold")]

    media = {
        "modelo": nombre,
        "fold": "media",
        **resultados[metricas].mean().to_dict()
    }

    desv = {
        "modelo": nombre,
        "fold": "desv",
        **resultados[metricas].std().to_dict()
    }

    resultados = pd.concat(
        [resultados, pd.DataFrame([media, desv])],
        ignore_index=True
    )

    predicciones = pd.DataFrame({
        "city": df["city"],
        "property_type": df["property_type"],
        "real_log": y,
        "pred_log": pred_oof,
    })

    return resultados, predicciones


# Resume las métricas medias de varios modelos.
def resumen(*resultados) -> pd.DataFrame:
    tabla = pd.concat(resultados, ignore_index=True)
    return tabla[tabla["fold"] == "media"].drop(columns="fold").set_index("modelo")


# Guarda los resultados en un archivo CSV.
def guardar_resultados(resultados: pd.DataFrame, nombre: str, carpeta=CARPETA_RESULTADOS):
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    ruta = Path(carpeta) / f"{nombre}.csv"
    resultados.round(5).to_csv(ruta, index=False)
    print(f"Guardado {ruta}")
    return ruta


# Carga todos los archivos CSV de resultados.
def cargar_resultados(carpeta=CARPETA_RESULTADOS) -> pd.DataFrame:
    archivos = sorted(Path(carpeta).glob("*.csv"))
    return pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)