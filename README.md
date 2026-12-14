# Predicción del precio de la vivienda en Pakistán

Práctica de Aprendizaje Automático del Máster en Ciencia de Datos e IA de CUNEF (curso 2026-2027).

**Repositorio:** https://github.com/rmataixser/Practica-Machine-Learning

**Autores:**

| Nombre | Correo CUNEF |
| --- | --- |
| David Martín Montalbán | d.martinmontalban@cunef.edu |
| Ricardo Mataix Serrano | ricardo.mataix@cunef.edu |
| Luis Prados Puertas | luis.prados@cunef.edu |
| Juan Pablo Dávila Martínez | juanpablo.davila@cunef.edu |
---

## 1. El problema

Queremos estimar a qué precio se vende una vivienda en las cinco grandes ciudades de Pakistán (Karachi, Lahore, Islamabad, Rawalpindi y Faisalabad) a partir de sus características: tipo, superficie, habitaciones, baños y ubicación.

Hoy, quien compra o vende tiene poca referencia. El precio lo marcan el propietario o el agente, y la forma habitual de contrastarlo es mirar anuncios parecidos en un portal o pagar una tasación. Las dos tienen limitaciones conocidas:

- **La tasación depende de quién la haga.** Cuando el tasador conoce el precio pactado, tiende a confirmarlo: en viviendas tasadas dos veces, los tasadores que lo conocían tuvieron más del doble de probabilidad de llegar al menos a ese precio, y sus valoraciones fueron de media entre un 4,2 % y un 8,3 % más altas [1]. La complejidad de la vivienda, el exceso de confianza y la presión del cliente también aumentan la diferencia entre tasadores [2].
- **En Pakistán no hay una referencia oficial fiable.** Cada inmueble tiene tres valores: el de las tablas de la Administración tributaria (FBR), el de la administración provincial (*DC rate*) y el real de mercado. Los dos oficiales están muy por debajo del real, y el FBR los ha ido subiendo por fases para acercarlos al mercado [3, 4].
- **Comparar anuncios a mano funciona mal** cuando la vivienda no es "típica", y los precios medios por zona no tienen en cuenta ni el tipo ni el tamaño de la vivienda. Incluso automatizado, el método de comparación con viviendas parecidas es menos preciso que un modelo de aprendizaje automático. Con 1,2 millones de valoraciones en Alemania, su error porcentual medio fue del 21,3 %, frente al 14,7 % de XGBoost, y tendía a infravalorar [5].

Un modelo que dé un precio estimado en segundos le sirve a varias partes:

- al comprador, para saber si lo que le piden es razonable;
- al vendedor o al agente, para fijar un precio de salida;
- al propio portal, para avisar de anuncios con precios fuera de mercado.

## 2. Los datos

### Origen

Usamos los anuncios del portal inmobiliario [zameen.com](https://www.zameen.com), el más grande de Pakistán, descargados del conjunto [Zameen.com Property Data Pakistan](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan) de Kaggle.

El archivo es `Property.csv`: **191.393 anuncios** publicados o actualizados entre agosto de 2018 y agosto de 2019, con 17 columnas: tipo de vivienda, precio en rupias, zona y subzona, ciudad, provincia, coordenadas, baños, habitaciones, superficie, venta o alquiler, fecha, agencia y agente.

Al principio trabajamos con `Entities.csv`, una versión del mismo conjunto que circula también en internet. Al revisarla vimos que estaba mal procesada. La superficie original viene como texto en las unidades locales (`"4.8 Marla"`, `"1 Kanal"`), y al pasarla a pies cuadrados se perdió el punto decimal: `"4.8 Marla"` se convirtió como si fuera 48 marla. Así, **59.679 anuncios (el 35 %) tenían la superficie multiplicada por 10**. Además le faltaban 22.947 anuncios. Por eso partimos del archivo original y hacemos nosotros la conversión.

### Ventajas

- **Mucho volumen:** casi 112.000 anuncios de venta distintos, y unos 65.000 tras la limpieza.
- **Cinco ciudades** con mercados muy distintos, desde Lahore y Karachi hasta Faisalabad.
- **Ubicación en tres niveles:** zona, subzona y coordenadas. Con ellas calculamos la distancia al centro de cada ciudad.
- **Datos reales de un portal en uso,** no simulados.

### Desventajas

- **Son precios de anuncio, no de venta.** El precio final puede ser otro.
- **Muchos datos ausentes escondidos como ceros.** El 23,6 % de los anuncios de venta tiene 0 baños y el 11,2 %, 0 habitaciones. No es al azar: en Faisalabad faltan los baños en el 65 % de los anuncios, y en Lahore en el 18 %. Como decidimos eliminar esos anuncios, Faisalabad queda con muy pocos datos (menos del 3 %).
- **Anuncios repetidos.** Los agentes publican la misma vivienda varias veces, a veces con pequeños cambios en la descripción. Hay que tenerlo en cuenta al separar train y test.
- **Las coordenadas son de la subzona,** no de cada vivienda: hay unos 8.800 puntos distintos para todo el conjunto.
- **`date_added` es la fecha de la última actualización,** no la de publicación. Casi todas caen en junio y julio de 2019, así que no sirve para estudiar la evolución del precio.
- **Solo cubre un año, 2018-2019.** El modelo describe el mercado de entonces.
- **Los precios están en rupias.** Los pasamos a euros con el cambio del 18/07/2019 (1 € = 179,61 PKR) para que se entiendan mejor. Al ser una constante, no afecta al modelo.

## 3. Planteamiento como problema de Aprendizaje Automático

### 3.1 Tipo de problema y objetivo

Es un problema de aprendizaje supervisado de regresión: el modelo aprende de anuncios que ya tienen precio y predice el de anuncios nuevos. Usamos solo los anuncios de venta, porque el alquiler tiene precios mensuales en otra escala.

La variable objetivo es `price` (en euros), pero entrenamos con su logaritmo. El precio tiene unas pocas viviendas muy caras (la asimetría en el train es de 6,95) y en logaritmo la distribución queda casi simétrica (0,27). Además, un error en logaritmo equivale a un error en porcentaje, que es lo que importa en un precio: fallar 20.000 € es grave en una vivienda de 40.000 € y poco relevante en una de 3 millones. Para medir el error en euros deshacemos el logaritmo.

### 3.2 Atributos

| Atributo | Tipo | Descripción |
| --- | --- | --- |
| `property_type` | Categórico | `House` (casa) o `Flat` (piso; agrupa también plantas, áticos y habitaciones) |
| `city` | Categórico | Una de las 5 ciudades |
| `location` | Categórico | Zona (unos 1.400 valores distintos) |
| `location_id` | Categórico | Subzona dentro de la zona (unos 3.800 valores) |
| `latitude`, `longitude` | Numérico | Coordenadas de la subzona |
| `dist_centro_km` | Numérico | Distancia al centro de la ciudad (fórmula de Haversine) |
| `Total_Area` | Numérico | Superficie en m² |
| `bedrooms` | Numérico | Habitaciones (de 1 a 12) |
| `baths` | Numérico | Baños (de 1 a 12) |
| `date_added` | Fecha | Fecha de actualización del anuncio (no se usa en el modelo) |

### 3.3 Métricas de evaluación

La métrica principal es el RMSE en logaritmo. Es el error que minimizan los modelos al entrenar con `log(price)`, penaliza más los errores grandes y un valor de 0,1 equivale a un error de en torno al 10 %. Con ella comparamos y elegimos modelos. El resto de métricas ayudan a interpretar el resultado:

- MAE en logaritmo: error medio, sin penalizar tanto los casos extremos.
- Error porcentual mediano: la mitad de las viviendas se predice con un error menor que ese valor. Es la más fácil de explicar fuera del equipo.
- MAE en euros: error medio en dinero. Lo dominan las viviendas caras.
- R² en logaritmo: 1 es perfecto y 0 equivale a predecir siempre la media.

### 3.4 Partición de los datos y validación

Separamos un 20 % de los anuncios como test (12.913 anuncios) y dejamos el resto como train (51.809). El test no se usa hasta la evaluación final, para tener una medida honesta del error en datos nuevos.

La partición es agrupada: los anuncios que pueden ser la misma vivienda (misma ciudad, zona, tipo, superficie y precio) van siempre al mismo lado. Con una división aleatoria, el 48 % del test tendría un anuncio gemelo en el train y el error parecería mejor de lo que es. También se estratifica por ciudad, porque Faisalabad tiene menos del 3 % de los anuncios.

Para comparar modelos y elegir hiperparámetros usamos validación cruzada de 5 pliegues sobre el train, con la misma regla (agrupada y estratificada por ciudad) y los mismos pliegues para todos los modelos. Todo lo que aprende de los datos (precio medio por zona, escalado) está dentro de un `Pipeline` de scikit-learn y se ajusta en cada pliegue solo con su parte de entrenamiento.

## 4. Proceso de modelado

Cada etapa tiene su notebook.

1. **Descripción, limpieza y partición (01 a 03).** Pasamos de 191.393 anuncios a 64.722 viviendas en venta. La limpieza usa reglas que miran cada fila por separado: solo ventas, superficie en m² a partir del texto original, precio en euros, eliminación de los anuncios con 0 baños o 0 habitaciones (datos sin rellenar), límites de superficie por tipo de vivienda (pisos hasta 600 m² y casas por debajo de 5.000 m²), coordenadas fuera de su ciudad y anuncios repetidos. Después se separan train y test.
2. **Análisis exploratorio (04).** Se hace solo con el train: distribuciones, relación con el precio, diferencias entre ciudades y tipos de vivienda y atípicos.
3. **Preparación de las variables (05).** Se crean la zona combinada con la ciudad, los logaritmos de superficie, baños y habitaciones y la frecuencia de cada zona, y se guardan dos versiones de los datos en `data/gold/` (con y sin variables categóricas nativas). Lo que usa el precio (el precio medio de la zona, la subzona y la ciudad) va dentro del `Pipeline`, no en estos archivos, para que no haya fuga de información en la validación cruzada.
4. **Modelo base y modelos lineales (06).** El modelo base predice siempre la media. Después probamos una regresión lineal con seis variables, otra con la ubicación y las versiones Ridge, Lasso y ElasticNet.
5. **Random Forest (07).** Se estudia el número de árboles con el error OOB y se buscan `max_features` y `min_samples_leaf`.
6. **Gradient boosting (08).** <!-- REVISAR: completar cuando Juan Pablo suba el notebook 08 -->
7. **Comparación y selección (09).** Se comparan todos los modelos con las mismas métricas y pliegues, y se elige el algoritmo.
8. **Hiperparámetros (10).** Se ajusta el modelo elegido con validación cruzada. <!-- REVISAR: completar cuando esté el notebook 10 -->
9. **Evaluación final (11).** Se entrena el modelo con todo el train y se evalúa una única vez en el test. <!-- REVISAR: completar cuando esté el notebook 11 -->

Las funciones comunes están en `src/`: `evaluacion.py` (carga del train, pliegues, métricas y guardado de resultados), `preprocesado.py` (variables y `Pipeline` de cada familia de modelos) y `graficos.py`.

## 5. Resultados

Resultados en validación cruzada sobre el train (media de los 5 pliegues, ordenados de mejor a peor):

| Modelo | RMSE log | Error % mediano | MAE (€) | R² log |
| --- | --- | --- | --- | --- |
| Random Forest | 0,288 | 13,5 % | 26.841 | 0,915 |
| Random Forest por defecto | 0,296 | 13,7 % | 27.263 | 0,910 |
| Regresión lineal con ubicación | 0,353 | 19,2 % | 34.958 | 0,872 |
| Ridge | 0,353 | 19,2 % | 34.967 | 0,872 |
| Lasso | 0,353 | 19,2 % | 34.971 | 0,872 |
| ElasticNet | 0,353 | 19,2 % | 34.963 | 0,872 |
| Regresión lineal simple | 0,435 | 25,0 % | 43.511 | 0,806 |
| Media | 0,988 | 61,9 % | 96.294 | 0,000 |

La desviación del RMSE entre pliegues es de unas 0,004 (0,010 en la media), mucho menor que las diferencias entre grupos de modelos.

<!-- REVISAR: añadir aquí el resultado en test del notebook 11 -->

## 6. Conclusiones

- La ubicación es la información que más mejora la predicción. Pasar de seis variables a incluir el precio medio de la zona y la subzona baja el error porcentual mediano del 25,0 % al 19,2 %.
- La regularización no aporta nada en los modelos lineales. Ridge, Lasso y ElasticNet empatan con la regresión lineal normal, y estos modelos apenas se sobreajustan.
- El Random Forest es el mejor modelo en validación. Reduce el error mediano al 13,5 % y gana a todos los demás modelos en los cinco pliegues, en las cinco ciudades y en los dos tipos de vivienda. Con él, el error medio es de unos 27.000 €, frente a unos 35.000 € de los modelos lineales.
- Sus variables más importantes son la superficie y la ubicación (subzona y zona).
- Ajustar los hiperparámetros del Random Forest mejora poco el resultado (el RMSE pasa de 0,296 a 0,288).
- El modelo tiene límites. Los precios son de anuncio y no de venta, los datos solo cubren 2018-2019 y las coordenadas son las de la subzona, no las de cada vivienda. Los pisos y Faisalabad (la ciudad con menos anuncios) tienen más error que el resto.

## 7. Estructura del repositorio

```
Practica-Machine-Learning/
├── data/                         # no se sube al repositorio
│   ├── bronze/Property.csv       # datos originales
│   ├── silver/                   # salida.csv (datos limpios), train.csv y test.csv
│   └── gold/                     # datos preparados para los modelos (parquet)
├── notebooks/
│   ├── 01_descripcion_datos.ipynb
│   ├── 02_limpieza.ipynb
│   ├── 03_particion_train_test.ipynb
│   ├── 04_EDA.ipynb
│   ├── 05_feature_engineering_pre_kfold.ipynb
│   ├── 06_modelo_base_y_lineales.ipynb
│   ├── 07_random_forest.ipynb
│   ├── 08_gradient_boosting.ipynb
│   ├── 09_comparacion_seleccion.ipynb
│   ├── 10_hiperparametros.ipynb
│   └── 11_evaluacion_final.ipynb
├── src/
│   ├── evaluacion.py             # carga, pliegues, métricas y resultados
│   ├── preprocesado.py           # variables y pipelines
│   └── graficos.py               # funciones de gráficos
├── resultados/                   # resultados de validación cruzada de cada modelo (CSV)
├── reports/                      # memoria en PDF
├── html/                         # notebooks exportados a HTML
├── requirements.txt
└── README.md
```

<!-- REVISAR: comprobar que los nombres de los notebooks 08, 10 y 11 coinciden con los del repositorio -->

## 8. Cómo reproducirlo

1. Clonar el repositorio:
   ```
   git clone https://github.com/rmataixser/Practica-Machine-Learning.git
   ```
2. Descargar `Property.csv` de [Kaggle](https://www.kaggle.com/datasets/huzzefakhan/zameencom-property-data-pakistan) y guardarlo en `data/bronze/`.
3. Crear un entorno con Python 3.12 e instalar las versiones exactas de las librerías:
   ```
   pip install -r requirements.txt
   ```
4. Ejecutar los notebooks en orden, desde el 01. Los resultados de cada modelo se guardan en `resultados/`, y el notebook 09 los lee para compararlos.

Las versiones de `requirements.txt` están fijadas porque la partición train/test y los pliegues de la validación cruzada (`StratifiedGroupKFold`) pueden cambiar entre versiones de scikit-learn. Con esas versiones se obtienen exactamente los resultados de este repositorio.

## 9. Referencias

[1] Eriksen, M. D., Fout, H. B., Palim, M. y Rosenblatt, E. (2020). Contract Price Confirmation Bias: Evidence from Repeat Appraisals. *The Journal of Real Estate Finance and Economics*, 60, 77–98. https://doi.org/10.1007/s11146-019-09716-w

[2] Lee, C.-C., Lee, H.-Y., Yeh, W.-C. y Yu, Z. (2022). The impacts of task complexity, overconfidence, confirmation bias, customer influence, and anchoring on variations in real estate valuations. *International Journal of Strategic Property Management*, 26(2). https://journals.vilniustech.lt/index.php/IJSPM/article/view/16704

[3] Khan, M. Z. (6 de marzo de 2022). New property values bring FBR rates 'down to earth'. *Dawn*. https://www.dawn.com/news/1678545

[4] Zameen.com (2019). FBR valuation tables 2019 – What's coming next? https://www.zameen.com/blog/fbr-valuation-tables-2019-whats-coming-next.html

[5] Stang, M., Krämer, B., Nagl, C. y Schäfers, W. (2022). From human business to machine learning: methods for automating real estate appraisals and their practical implications. *Zeitschrift für Immobilienökonomie*. https://doi.org/10.1365/s41056-022-00063-1
