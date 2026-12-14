"""Convierte los pocos datos que da el usuario en la fila completa que necesita el modelo.

El usuario solo dice: ciudad, zona, tipo, superficie, baños y habitaciones.
Lo demás (subzona, coordenadas, distancia al centro, frecuencia de la zona y one-hot)
se saca de los anuncios del train que están en esa misma zona.
"""

import pandas as pd

from src.demo_terminal import rutas
from src.preprocesado import crear_variables

# Conversión de unidades (las mismas que en el notebook de limpieza)
M2_POR_MARLA = 272.25 * 0.09290304      # 1 marla = 272,25 pies² ≈ 25,29 m²
M2_POR_KANAL = 20 * M2_POR_MARLA        # 1 kanal = 20 marla ≈ 505,86 m²
PKR_POR_EURO = 179.61                   # cambio usado en la limpieza (18/07/2019)


def cargar_anuncios_de_referencia():
    """Anuncios del train de gold: de aquí salen las zonas y sus datos."""
    return pd.read_parquet(rutas.TRAIN_GOLD)


def ciudades(anuncios):
    return sorted(anuncios["city"].unique())


def zonas_de_la_ciudad(anuncios, ciudad):
    """Zonas de una ciudad, ordenadas de más a menos anuncios."""
    de_la_ciudad = anuncios[anuncios["city"] == ciudad]
    return list(de_la_ciudad["location"].value_counts().index)


def construir_casa(anuncios, ciudad, zona, tipo, superficie_m2, banos, habitaciones):
    """Devuelve un DataFrame de una fila con todas las columnas que usa el modelo."""
    de_la_zona = anuncios[(anuncios["city"] == ciudad) & (anuncios["location"] == zona)]

    # Subzona: la más habitual de la zona (el usuario no conoce los códigos de subzona)
    subzona = de_la_zona["location_id"].mode()[0]
    de_la_subzona = de_la_zona[de_la_zona["location_id"] == subzona]

    casa = pd.DataFrame([{
        "city": ciudad,
        "location": zona,
        "location_id": subzona,
        "property_type": tipo,
        "Total_Area": superficie_m2,
        "baths": banos,
        "bedrooms": habitaciones,
        # Coordenadas y distancia al centro: las típicas de esa subzona
        "latitude": de_la_subzona["latitude"].median(),
        "longitude": de_la_subzona["longitude"].median(),
        "dist_centro_km": de_la_subzona["dist_centro_km"].median(),
    }])

    # Las mismas variables nuevas que en el notebook 05 (zona, logaritmos...)
    casa = crear_variables(casa)

    # Frecuencia de la zona: es la misma para todos sus anuncios del train
    casa["frec_zona"] = de_la_zona["frec_zona"].iloc[0]

    # One-hot de ciudad y tipo, con las mismas columnas que el train
    for columna in anuncios.columns:
        if columna.startswith("city_"):
            casa[columna] = int(columna == f"city_{ciudad}")
        if columna.startswith("tipo_"):
            casa[columna] = int(columna == f"tipo_{tipo}")

    return casa
