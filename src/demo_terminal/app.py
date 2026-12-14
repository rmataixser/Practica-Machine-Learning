"""Demo de terminal: ¿el precio de esta vivienda es justo?

Uso, desde la raíz del repositorio:   python -m src.demo_terminal
"""

import joblib
import numpy as np
import pandas as pd
import re

from src.demo_terminal import rutas
from src.demo_terminal.casa import (
    M2_POR_KANAL, M2_POR_MARLA, PKR_POR_EURO,
    cargar_anuncios_de_referencia, ciudades, construir_casa, zonas_de_la_ciudad,
)
from src.demo_terminal.entrenar import entrenar_y_guardar

# Umbrales del veredicto, sacados de la validación cruzada del modelo final: diferencia entre el precio
# real y el estimado. P10 = −25 %, P25 = −12 %, P75 = +15 %, P90 = +33 %. La mitad central de los
# anuncios queda entre −12 % y +15 %: dentro de ese margen, la diferencia puede deberse al error del modelo.
LIMITE_BARATO, LIMITE_ALGO_BARATO, LIMITE_ALGO_CARO, LIMITE_CARO = -25, -12, 15, 33

# ---------------------------------------------------------------------------
# Preguntas al usuario
# ---------------------------------------------------------------------------

def a_numero(texto):
    """Convierte lo que escribe el usuario en número: '230.000', '230,000', '1.234,5' o '25,3'."""
    texto = texto.strip().replace(" ", "")
    if "," in texto and "." in texto:                      # 1.234,5: puntos de miles y coma decimal
        texto = texto.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}([.,]\d{3})+", texto):      # 230.000 o 230,000: separador de miles
        texto = texto.replace(".", "").replace(",", "")
    else:                                                  # 25,3 o 25.3: decimal
        texto = texto.replace(",", ".")
    return float(texto)

def preguntar_numero(texto, minimo=0):
    """Pregunta hasta que el usuario escribe un número mayor que el mínimo."""
    while True:
        respuesta = input(f"{texto}: ")
        try:
            numero = a_numero(respuesta)
        except ValueError:
            print("  Escribe un número.")
            continue
        if numero <= minimo:
            print(f"  Tiene que ser mayor que {minimo}.")
            continue
        return numero


def preguntar_opcion(texto, opciones):
    """Muestra las opciones numeradas y devuelve la elegida."""
    print(f"\n{texto}")
    for numero, opcion in enumerate(opciones, start=1):
        print(f"  {numero}. {opcion}")
    while True:
        respuesta = input("Elige un número: ").strip()
        if respuesta.isdigit() and 1 <= int(respuesta) <= len(opciones):
            return opciones[int(respuesta) - 1]
        print(f"  Escribe un número del 1 al {len(opciones)}.")


def elegir_zona(anuncios, ciudad):
    """Hay cientos de zonas por ciudad: primero se filtran por texto y luego se elige."""
    todas = zonas_de_la_ciudad(anuncios, ciudad)
    while True:
        texto = input(f"\nEscribe parte del nombre de la zona en {ciudad} (p. ej. 'DHA'): ").strip().lower()
        encontradas = [zona for zona in todas if texto in zona.lower()]
        if not encontradas:
            print("  No hay ninguna zona con ese nombre. Prueba con otro texto.")
            continue
        if len(encontradas) > 15:
            print(f"  Hay {len(encontradas)} zonas con ese texto. Escribe algo más concreto.")
            continue
        return preguntar_opcion("Zonas encontradas:", encontradas)


def preguntar_superficie():
    unidad = preguntar_opcion("¿En qué unidad está la superficie?", ["m²", "marla", "kanal"])
    cantidad = preguntar_numero(f"Superficie en {unidad}")
    if unidad == "marla":
        return cantidad * M2_POR_MARLA
    if unidad == "kanal":
        return cantidad * M2_POR_KANAL
    return cantidad


def preguntar_precio():
    moneda = preguntar_opcion("¿En qué moneda está el precio?", ["euros", "rupias (PKR)"])
    cantidad = preguntar_numero(f"Precio en {moneda}")
    if moneda == "rupias (PKR)":
        return cantidad / PKR_POR_EURO
    return cantidad


# ---------------------------------------------------------------------------
# Veredicto
# ---------------------------------------------------------------------------

def veredicto(diferencia_pct):
    """Traduce la diferencia (en %) entre el precio pedido y el estimado en una etiqueta."""
    if diferencia_pct < LIMITE_BARATO:
        return "BARATO (solo el 10 % de los anuncios está tan por debajo de su precio estimado)"
    if diferencia_pct < LIMITE_ALGO_BARATO:
        return "ALGO BARATO"
    if diferencia_pct <= LIMITE_ALGO_CARO:
        return "EN LÍNEA CON EL MERCADO"
    if diferencia_pct <= LIMITE_CARO:
        return "ALGO CARO"
    return "CARO (solo el 10 % de los anuncios está tan por encima de su precio estimado)"


def error_tipico_del_modelo():
    """Error porcentual mediano del modelo final en la validación cruzada (notebook 10)."""
    if not rutas.RESULTADOS_FINAL.exists():
        return None
    resultados = pd.read_csv(rutas.RESULTADOS_FINAL)
    fila = resultados[resultados["fold"] == "media"]
    if fila.empty:
        return None
    return float(fila["error_pct_mediano"].iloc[0])

# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def cargar_modelo():
    if rutas.MODELO.exists():
        return joblib.load(rutas.MODELO)
    print("No hay modelo guardado: lo entrenamos ahora (solo la primera vez).")
    return entrenar_y_guardar()

def euros(cantidad):
    """230000 → '230.000 €' (formato español)."""
    return f"{cantidad:,.0f} €".replace(",", ".")

def valorar_una_casa(modelo, anuncios, error_tipico):
    ciudad = preguntar_opcion("¿En qué ciudad está la vivienda?", ciudades(anuncios))
    zona = elegir_zona(anuncios, ciudad)
    tipo = preguntar_opcion("¿Qué tipo de vivienda es?", ["House", "Flat"])
    superficie_m2 = preguntar_superficie()
    banos = preguntar_numero("Número de baños")
    habitaciones = preguntar_numero("Número de habitaciones")
    precio_pedido = preguntar_precio()

    casa = construir_casa(anuncios, ciudad, zona, tipo, superficie_m2, banos, habitaciones)
    precio_estimado = float(np.exp(modelo.predict(casa)[0]))   # el modelo predice log(precio)
    diferencia_pct = (precio_pedido - precio_estimado) / precio_estimado * 100

    print("\n" + "=" * 60)
    print(f"Vivienda: {tipo} de {superficie_m2:.0f} m², {banos:.0f} baños y "
          f"{habitaciones:.0f} habitaciones en {zona} ({ciudad})")
    print(f"Precio pedido:    {euros(precio_pedido):>14}")
    print(f"Precio estimado:  {euros(precio_estimado):>14}")
    print(f"Diferencia:       {diferencia_pct:>+12.1f} %".replace(".", ","))
    print(f"\nVeredicto: {veredicto(diferencia_pct)}")
    if error_tipico is not None:
        print(f"\n(Ojo: el modelo se equivoca en torno a un {error_tipico:.0f} % en la mitad de las "
              "viviendas, así que tómalo como una orientación.)")
    print("Las coordenadas son las típicas de la zona, no las de la vivienda concreta.")
    print("Precios de referencia: anuncios de zameen.com de 2018-2019.")
    print("=" * 60)


def main():
    print("=" * 60)
    print("¿Es justo el precio de esta vivienda? (gradient boosting, modelo final del notebook 11)")
    print("=" * 60)

    modelo = cargar_modelo()
    anuncios = cargar_anuncios_de_referencia()
    error_tipico = error_tipico_del_modelo()

    while True:
        valorar_una_casa(modelo, anuncios, error_tipico)
        otra = input("\n¿Valorar otra vivienda? (s/n): ").strip().lower()
        if otra != "s":
            print("¡Hasta luego!")
            break


if __name__ == "__main__":
    main()
