"""Preprocesado: variables nuevas, columnas de cada modelo, precio medio por grupo y pipelines.

Reparto del trabajo:
- Lo que NO aprende del precio (variables fila a fila, frecuencia de zona contada en el train,
  one-hot de ciudad y tipo) se hace una sola vez en el notebook 05 y se guarda en gold.
- Lo que SÍ aprende de los datos (precio medio por zona/ciudad/subzona, escalado) va dentro
  del Pipeline, para que se ajuste de nuevo en cada fold de la validación cruzada.

El objetivo llega ya en log desde `src/evaluacion.py` (`separar_X_y`), así que los pipelines
de aquí trabajan y predicen en log.
"""

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

SEMILLA = 42

# Columnas que src/evaluacion.py necesita para los grupos de gemelos y la estratificación.
# No se borran del DataFrame: el ColumnTransformer ya deja fuera lo que no usa el modelo.
COLUMNAS_GRUPO = ["city", "location", "property_type", "Total_Area", "price"]

COLS_CATEGORICAS = ["city", "property_type", "zona", "location_id"]
PATRON_ONE_HOT = r"^(?:city_|tipo_)"          # columnas creadas por one_hot()

# Variables numéricas de cada familia de modelos
NUM_LINEAL = ["log_area", "log_baths", "log_bedrooms", "dist_centro_km", "frec_zona"]
NUM_ARBOL = ["Total_Area", "baths", "bedrooms", "dist_centro_km", "frec_zona",
             "latitude", "longitude"]

# Columnas a las que se calcula el precio medio (por defecto)
COLS_PRECIO_MEDIO = ["zona", "city", "location_id"]

FAMILIAS = ("lineal", "arbol", "categorico")


# =====================================================================
# 1. Variables nuevas (se aplican en el notebook 05, antes de gold)
# =====================================================================

def crear_variables(df):
    """Variables fila a fila: se aplican igual al train y al test."""
    df = df.copy()
    df["zona"] = df["city"] + " | " + df["location"]   # hay nombres de zona repetidos en varias ciudades
    df["location_id"] = df["location_id"].astype(str)  # es un código, no una cantidad
    df["log_area"] = np.log(df["Total_Area"])
    df["log_baths"] = np.log(df["baths"])               # tras la limpieza no quedan ceros
    df["log_bedrooms"] = np.log(df["bedrooms"])
    return df.drop(columns=["date_added"], errors="ignore")


def anadir_frec_zona(train, test):
    """Proporción de anuncios del train en cada zona. Al test se le asignan las del train
    y las zonas que no están en el train reciben 0."""
    train, test = train.copy(), test.copy()
    frec = train["zona"].value_counts(normalize=True)
    train["frec_zona"] = train["zona"].map(frec)
    test["frec_zona"] = test["zona"].map(frec).fillna(0)
    return train, test


def one_hot(train, test, columnas=("city", "property_type"), prefijos=("city", "tipo")):
    """One-hot de categorías fijas y pocas. Las columnas del test se alinean con las del train.
    Se añaden a las originales, que se conservan porque las necesita evaluacion.py."""
    columnas, prefijos = list(columnas), list(prefijos)
    dum_train = pd.get_dummies(train[columnas], prefix=prefijos, drop_first=True, dtype=int)
    dum_test = pd.get_dummies(test[columnas], prefix=prefijos, dtype=int)
    dum_test = dum_test.reindex(columns=dum_train.columns, fill_value=0)
    return pd.concat([train, dum_train], axis=1), pd.concat([test, dum_test], axis=1)


def a_categorias(train, test, columnas=COLS_CATEGORICAS):
    """Tipo category con las categorías del train. En el test, lo que no esté en el train
    queda como valor ausente."""
    train, test = train.copy(), test.copy()
    for c in columnas:
        tipo = pd.CategoricalDtype(sorted(train[c].astype(str).unique()))
        train[c] = train[c].astype(str).astype(tipo)
        test[c] = test[c].astype(str).astype(tipo)
    return train, test


def crear_datasets(train, test):
    """Aplica todo lo anterior y devuelve las dos versiones para gold:
    (train_nocat, test_nocat, train_cat, test_cat)."""
    train, test = crear_variables(train), crear_variables(test)
    train, test = anadir_frec_zona(train, test)
    train_nocat, test_nocat = one_hot(train, test)
    train_cat, test_cat = a_categorias(train, test)
    return train_nocat, test_nocat, train_cat, test_cat


# =====================================================================
# 2. Columnas que usa cada familia de modelos
# =====================================================================

def columnas_modelo(familia, df=None, cols_precio_medio=COLS_PRECIO_MEDIO):
    """Columnas que necesita cada familia. Si se pasa df, incluye las del one-hot.

    - lineal: logaritmos (no las variables originales: darían la misma información
      y muy correlacionada), one-hot y columnas para el precio medio.
    - arbol: variables originales (a los árboles el log no les cambia nada) y coordenadas.
    - categorico: como arbol, pero ciudad, tipo, zona y subzona como categorías.
    """
    _comprobar_familia(familia)
    if familia == "lineal":
        cols = NUM_LINEAL + list(cols_precio_medio)
    elif familia == "arbol":
        cols = NUM_ARBOL + list(cols_precio_medio)
    else:
        cols = NUM_ARBOL + COLS_CATEGORICAS

    if familia in ("lineal", "arbol") and df is not None:
        cols += [c for c in df.columns if pd.Series(c).str.match(PATRON_ONE_HOT).iloc[0]]
    return list(dict.fromkeys(cols))   # sin repetidos, manteniendo el orden


def eliminar_columnas(df, familia, cols_precio_medio=COLS_PRECIO_MEDIO):
    """Deja solo las columnas que usa la familia de modelos.

    Ojo: no lo apliquéis al DataFrame que se pasa a evaluar_modelo, porque esa función
    necesita COLUMNAS_GRUPO para formar los grupos. Para elegir columnas allí, usad
    evaluar_modelo(..., columnas=columnas_modelo(familia, df)). Además el pipeline ya
    descarta lo que no usa (remainder="drop"), así que esta función es para inspeccionar.
    """
    return df[columnas_modelo(familia, df, cols_precio_medio)].copy()


# =====================================================================
# 3. Precio medio por grupo (va dentro del Pipeline)
# =====================================================================

def _target_encoder():
    # En sklearn >= 1.9 la semilla se fija con un generador en cv; antes, con random_state
    version = tuple(int(x) for x in sklearn.__version__.split(".")[:2])
    if version >= (1, 9):
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=SEMILLA))
    return TargetEncoder(random_state=SEMILLA)


class PrecioMedio(BaseEstimator, TransformerMixin):
    """Sustituye cada columna (zona, ciudad, subzona...) por el precio medio de su grupo.

    El precio llega en log, así que la media también está en log. Por dentro usa el
    TargetEncoder de sklearn, que:
    - aprende las medias solo con los datos que recibe en fit (el train del fold),
    - en entrenamiento calcula el valor de cada fila sin su propio precio (validación
      cruzada interna), para que el modelo no aprenda a fiarse de una media que incluye
      la respuesta,
    - acerca a la media general los grupos con pocos anuncios,
    - a los grupos que no vio en fit les da la media general.
    """

    def __init__(self, columnas=("zona",)):
        self.columnas = columnas

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        # fit_transform del TargetEncoder hace la validación cruzada interna;
        # fit + transform por separado no lo haría
        self.encoder_ = _target_encoder()
        valores = self.encoder_.fit_transform(self._texto(X), y)
        return self._marco(valores, X.index)

    def transform(self, X):
        return self._marco(self.encoder_.transform(self._texto(X)), X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"precio_medio_{c}" for c in self.columnas])

    def _texto(self, X):
        return X[list(self.columnas)].astype(str)

    def _marco(self, valores, indice):
        return pd.DataFrame(valores, columns=self.get_feature_names_out(), index=indice)


# =====================================================================
# 4. Pipeline según el tipo de modelo
# =====================================================================

def crear_pipeline(familia, estimador, cols_precio_medio=COLS_PRECIO_MEDIO,
                   precio_medio_en_categorico=False):
    """Devuelve Pipeline([("prep", ColumnTransformer), ("modelo", estimador)]).

    familia:
    - "lineal"     (datos nocat): Ridge, Lasso, ElasticNet... Logaritmos, one-hot y precio
                   medio, todo escalado.
    - "arbol"      (datos nocat): Random Forest, ExtraTrees, HistGradientBoosting...
                   Variables originales, coordenadas, one-hot y precio medio, sin escalar.
    - "categorico" (datos cat): LightGBM, CatBoost... Ciudad, tipo, zona y subzona pasan
                   como categorías. HistGradientBoosting NO sirve aquí: admite como máximo
                   255 categorías por variable y zona y location_id tienen más de mil.

    cols_precio_medio: columnas a las que se calcula el precio medio (p. ej. quitar
        "location_id" para probar sin la subzona).
    precio_medio_en_categorico: en la familia "categorico", añadir también el precio medio
        además de las categorías (para experimentar).
    """
    _comprobar_familia(familia)
    cols_precio_medio = list(cols_precio_medio)
    one_hot_cols = make_column_selector(pattern=PATRON_ONE_HOT)

    if familia == "lineal":
        pasos = [
            ("num", StandardScaler(), NUM_LINEAL),
            ("one_hot", "passthrough", one_hot_cols),
        ]
        if cols_precio_medio:
            pasos.append(("precio_medio",
                          Pipeline([("media", PrecioMedio(cols_precio_medio)),
                                    ("escala", StandardScaler())]),
                          cols_precio_medio))

    elif familia == "arbol":
        pasos = [
            ("num", "passthrough", NUM_ARBOL),
            ("one_hot", "passthrough", one_hot_cols),
        ]
        if cols_precio_medio:
            pasos.append(("precio_medio", PrecioMedio(cols_precio_medio), cols_precio_medio))

    else:  # categorico
        pasos = [
            ("num", "passthrough", NUM_ARBOL),
            ("categorias", "passthrough", COLS_CATEGORICAS),
        ]
        if precio_medio_en_categorico and cols_precio_medio:
            pasos.append(("precio_medio", PrecioMedio(cols_precio_medio), cols_precio_medio))

    prep = ColumnTransformer(pasos, remainder="drop", verbose_feature_names_out=False)
    prep.set_output(transform="pandas")   # conserva nombres de columna y el tipo category
    return Pipeline([("prep", prep), ("modelo", estimador)])


def _comprobar_familia(familia):
    if familia not in FAMILIAS:
        raise ValueError(f"Familia desconocida: {familia!r}. Usa una de {FAMILIAS}.")
