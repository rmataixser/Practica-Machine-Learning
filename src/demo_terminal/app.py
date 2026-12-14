"""Demo de terminal: ¿el precio de esta vivienda es justo?

Uso, desde la raíz del repositorio:   python -m src.demo_terminal
"""

import joblib
import numpy as np
import pandas as pd

from src.demo_terminal import rutas
from src.demo_terminal.casa import (
    M2_POR_KANAL, M2_POR_MARLA, PKR_POR_EURO,
    cargar_anuncios_de_referencia, ciudades, construir_casa, zonas_de_la_ciudad,
)
from src.demo_terminal.entrenar import entrenar_y_guardar

# Umbrales del veredicto: diferencia entre el precio pedido y el que estima el modelo
UMBRAL_JUSTO = 5         # hasta ±5 %: precio justo
UMBRAL_MODERADO = 15     # de ±5 % a ±15 %: moderadamente caro o barato; más: caro o barato


# ---------------------------------------------------------------------------
# Preguntas al usuario
# ---------------------------------------------------------------------------

def preguntar_numero(texto, minimo=0):
    """Pregunta hasta que el usuario escribe un número mayor que el mínimo."""
    while True:
        respuesta = input(f"{texto}: ").strip().replace(",", ".")
        try:
            numero = float(respuesta)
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
    if abs(diferencia_pct) <= UMBRAL_JUSTO:
        return "PRECIO JUSTO"
    if UMBRAL_JUSTO < diferencia_pct <= UMBRAL_MODERADO:
        return "MODERADAMENTE CARO"
    if diferencia_pct > UMBRAL_MODERADO:
        return "CARO"
    if -UMBRAL_MODERADO <= diferencia_pct < -UMBRAL_JUSTO:
        return "MODERADAMENTE BARATO"
    return "BARATO"


def error_tipico_del_modelo():
    """Error porcentual mediano del gradient boosting en la validación cruzada (notebook 08)."""
    if not rutas.RESULTADOS_GB.exists():
        return None
    resultados = pd.read_csv(rutas.RESULTADOS_GB)
    fila = resultados[(resultados["modelo"] == "Gradient Boosting") & (resultados["fold"] == "media")]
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
    print(f"Precio pedido:    {precio_pedido:>12,.0f} €")
    print(f"Precio estimado:  {precio_estimado:>12,.0f} €")
    print(f"Diferencia:       {diferencia_pct:>+11.1f} %")
    print(f"\nVeredicto: {veredicto(diferencia_pct)}")
    if error_tipico is not None:
        print(f"\n(Ojo: el modelo se equivoca en torno a un {error_tipico:.0f} % en la mitad de las "
              "viviendas, así que tómalo como una orientación.)")
    print("Precios de referencia: anuncios de zameen.com de 2018-2019.")
    print("=" * 60)


def main():
    print("=" * 60)
    print("¿Es justo el precio de esta vivienda? (gradient boosting del notebook 08)")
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
