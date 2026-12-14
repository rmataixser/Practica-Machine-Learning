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

La variable objetivo es `price` (en euros), pero entrenamos con su logaritmo. El precio tiene unas pocas viviendas muy caras (la asimetría en el train es de 7,31) y en logaritmo la distribución queda casi simétrica (0,28). Además, un error en logaritmo equivale a un error en porcentaje, que es lo que importa en un precio: fallar 20.000 € es grave en una vivienda de 40.000 € y poco relevante en una de 3 millones. Para medir el error en euros deshacemos el logaritmo.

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

Separamos un 20 % de los anuncios como test (12.945 anuncios) y dejamos el resto como train (51.777). El test no se usa hasta la evaluación final, para tener una medida honesta del error en datos nuevos.

La partición es agrupada: los anuncios que pueden ser la misma vivienda (misma ciudad, zona, tipo, superficie y precio) van siempre al mismo lado. Con una división aleatoria, el 48 % del test tendría un anuncio gemelo en el train y el error parecería mejor de lo que es. También se estratifica por ciudad, porque Faisalabad tiene menos del 3 % de los anuncios.

Para comparar modelos y elegir hiperparámetros usamos validación cruzada de 5 pliegues sobre el train, con la misma regla (agrupada y estratificada por ciudad) y los mismos pliegues para todos los modelos. Todo lo que aprende de los datos (precio medio por zona, escalado) está dentro de un `Pipeline` de scikit-learn y se ajusta en cada pliegue solo con su parte de entrenamiento.

### 3.5 Sobre qué se entrena y sobre qué se evalúa en cada etapa

| Etapa | Se entrena con | Se evalúa con |
| --- | --- | --- |
| EDA y decisiones de preparación (04, 05) | — | Solo el train |
| Comparación de modelos e hiperparámetros (06, 07, 08, 09) | 4 de los 5 pliegues del train | El pliegue restante (validación cruzada, mismos pliegues para todos los modelos) |
| Selección de variables (10) | 4 de los 5 pliegues del train | El pliegue restante |
| *Target encoding* y escalado (dentro del `Pipeline`) | La parte de entrenamiento de cada pliegue | Se aplican a la validación sin volver a ajustarse |
| Modelo final (11) | Todo el train (51.777 anuncios) | El test (12.945 anuncios), **una sola vez** |

El test no interviene en ninguna decisión: ni en la limpieza, ni en el EDA, ni en la elección del modelo, las variables o los hiperparámetros. Así, su error es una estimación honesta del error con viviendas nuevas.

## 4. Proceso de modelado

Cada etapa tiene su notebook, en `notebooks/` y exportado a HTML en `html/`.

1. **Descripción, limpieza y partición (01 a 03).** Pasamos de 191.393 anuncios a 64.722 viviendas en venta. La limpieza usa reglas que miran cada fila por separado: solo ventas, superficie en m² a partir del texto original, precio en euros, eliminación de los anuncios con 0 baños o 0 habitaciones (datos sin rellenar), límites de superficie por tipo de vivienda (pisos hasta 600 m² y casas por debajo de 5.000 m²), coordenadas fuera de su ciudad y anuncios repetidos. Después se separan train y test con la partición agrupada y estratificada del apartado 3.4.
2. **Análisis exploratorio (04).** Se hace solo con el train: distribuciones, relación con el precio, diferencias entre ciudades y tipos de vivienda, atípicos y solapamiento de las cinco variables de ubicación (sección 7.3).
3. **Preparación de las variables (05).** Se crean la zona combinada con la ciudad (hay 62 nombres de zona repetidos en varias ciudades), los logaritmos de superficie, baños y habitaciones y la frecuencia de cada zona, y se guardan los datos en `data/gold/`. Lo que usa el precio (el precio medio por zona, subzona y ciudad, con *target encoding*) va dentro del `Pipeline`, no en estos archivos, para que no haya fuga de información en la validación cruzada.
4. **Modelo base y modelos lineales (06).** El modelo base predice siempre la media. Después probamos una regresión lineal con seis variables, otra con la ubicación y las versiones Ridge, Lasso y ElasticNet, con búsqueda de `alpha` y `l1_ratio`.
5. **Random Forest (07).** Se estudia el número de árboles con el error *out-of-bag* y se buscan `max_features` (0,2 a 1,0) y `min_samples_leaf` (1, 3 y 5). Mejor combinación: `max_features = 0.5`, `min_samples_leaf = 3` y 300 árboles.
6. **Gradient boosting (08).** Con `HistGradientBoostingRegressor` se elige el número de árboles y la tasa de aprendizaje con la curva del error de validación (a partir de 1.500 árboles con `learning_rate = 0.05` el modelo empieza a sobreajustar) y se buscan `max_leaf_nodes` y `min_samples_leaf`. Mejor combinación: 31 hojas y al menos 50 anuncios por hoja.
7. **Comparación y selección (09).** Se comparan todos los modelos con las mismas métricas y los mismos pliegues, pliegue a pliegue y por ciudad y tipo de vivienda. Se elige el *gradient boosting*, que gana a todos los modelos en los cinco pliegues.
8. **Selección de variables (10).** Con el modelo elegido, se repite la validación cruzada quitando cada vez un grupo de variables (ablación), con una regla de decisión fijada de antemano. Las coordenadas, la distancia al centro, `frec_zona` y el precio medio de la zona aportan; el precio medio de la subzona y el de la ciudad no, y se quitan. Los ratios por habitación tampoco aportan.
9. **Evaluación final (11).** Se entrena el modelo final con todo el train y se evalúa una única vez en el test: error global, por ciudad, por tipo y por tramo de precio, residuos, mayores errores e importancia de las variables.

Cada búsqueda de hiperparámetros se hace en el notebook de su modelo, con los mismos pliegues, y el óptimo queda siempre dentro de la rejilla probada.

Las funciones comunes están en `src/`: `evaluacion.py` (carga del train, pliegues, métricas y guardado de resultados), `preprocesado.py` (variables y `Pipeline` de cada familia de modelos) y `graficos.py`. Además, `src/demo_terminal/` es una pequeña aplicación de terminal que usa el modelo final (apartado 8).

## 5. Resultados

### 5.1 Validación cruzada

Resultados en validación cruzada sobre el train (media de los 5 pliegues, ordenados de mejor a peor):

| Modelo | RMSE log | Error % mediano | MAE (€) | R² log |
| --- | --- | --- | --- | --- |
| **Modelo final** (*gradient boosting* con las variables del notebook 10) | **0,284** | **13,6 %** | **27.502** | **0,918** |
| *Gradient boosting* | 0,285 | 13,5 % | 27.379 | 0,918 |
| Random Forest | 0,290 | 13,4 % | 27.433 | 0,914 |
| *Gradient boosting* por defecto | 0,296 | 14,8 % | 29.084 | 0,911 |
| Random Forest por defecto | 0,298 | 13,6 % | 27.736 | 0,910 |
| Regresión lineal con ubicación | 0,355 | 19,2 % | 35.714 | 0,872 |
| Ridge | 0,355 | 19,2 % | 35.723 | 0,872 |
| Lasso | 0,355 | 19,2 % | 35.726 | 0,872 |
| ElasticNet | 0,355 | 19,2 % | 35.724 | 0,872 |
| Regresión lineal simple | 0,437 | 25,1 % | 44.303 | 0,806 |
| Media | 0,992 | 61,4 % | 97.732 | 0,000 |

La desviación del RMSE entre pliegues es de unas 0,008 (0,014 en la media). Las diferencias entre grupos de modelos (árboles, lineales y media) son mucho mayores. El *gradient boosting* gana al Random Forest en los cinco pliegues.

### 5.2 Evaluación final en test

El modelo final se entrena con todo el train y se evalúa una sola vez en el test (12.945 anuncios):

| | RMSE log | Error % mediano | MAE (€) | R² log |
| --- | --- | --- | --- | --- |
| Modelo final · validación cruzada | 0,284 | 13,6 % | 27.502 | 0,918 |
| **Modelo final · test** | **0,274** | **13,6 %** | **26.695** | **0,924** |
| Referencia: precio mediano del train · test | 0,998 | 63,6 % | 98.734 | ≈ 0 |

El error en test coincide con el de la validación cruzada, así que la estimación es honesta y no hay sobreajuste a los pliegues. Por ciudad, el error mediano va del 11,9 % de Islamabad al 17,8 % de Faisalabad. Por tipo, es del 12,8 % en las casas y del 16,2 % en los pisos.

## 6. Conclusiones

- **El modelo final predice el precio con un error mediano del 13,6 %** (R² de 0,924 en logaritmo), frente al 63,6 % de predecir siempre el precio mediano. Es suficiente para el uso planteado: dar en segundos una primera referencia de precio y detectar anuncios fuera de mercado. No sustituye a una tasación.
- **La ubicación y la superficie explican la mayor parte del precio.** La superficie es, con mucho, la variable más importante. Le siguen el precio medio de la zona, el tipo de vivienda y las coordenadas. En los modelos lineales, añadir la ubicación baja el error mediano del 25,1 % al 19,2 %.
- **La relación no es lineal.** Los modelos de árboles bajan el error del 19,2 % al 13,5 %. La regularización no ayuda a los modelos lineales, que apenas se sobreajustan: les falta capacidad, no les sobra varianza.
- **El *gradient boosting* es el mejor modelo individual.** Gana al Random Forest en los cinco pliegues, aunque por poco (0,005 de RMSE). La media de los dos mejoraba un poco más (0,283), pero preferimos un único modelo, más simple, porque la mejora era menor que la variación entre pliegues.
- **De las cinco variables de ubicación, que se solapan, aportan las coordenadas, la distancia al centro y la zona.** La subzona es redundante una vez que están la zona y las coordenadas, así que el modelo final no la usa. Esto también lo hace más fácil de usar con viviendas nuevas.
- **Limitaciones:**
  - los precios son de anuncio y no de venta;
  - los datos solo cubren 2018-2019;
  - las coordenadas son las de la subzona y no las de cada vivienda;
  - el modelo tiende a sobrevalorar las viviendas más baratas y a infravalorar las más caras (regresión hacia la media);
  - los pisos y Faisalabad tienen más error;
  - los mayores errores del test son anuncios con precios incoherentes que la limpieza no detectó.
- **Mejoras posibles:**
  - filtrar los precios por metro cuadrado incoherentes con su zona;
  - añadir variables del texto del anuncio;
  - reentrenar con datos recientes;
  - dar la predicción con un intervalo de error según la ciudad y el tipo de vivienda.

## 7. Estructura del repositorio

```
Practica-Machine-Learning/
├── data/                         # no se sube al repositorio (sí va en el ZIP de la entrega)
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
│   ├── 10_seleccion_variables.ipynb
│   └── 11_evaluacion_final.ipynb
├── src/
│   ├── evaluacion.py             # carga, pliegues, métricas y resultados
│   ├── preprocesado.py           # variables y pipelines
│   ├── graficos.py               # funciones de gráficos
│   └── demo_terminal/            # aplicación de terminal con el modelo final
├── resultados/
│   ├── 06_*.csv, 07_*.csv, 08_*.csv   # validación cruzada de cada modelo, por pliegue
│   ├── hiperparametros/          # hiperparámetros elegidos en cada notebook
│   ├── seleccion/                # selección de variables y modelo final (notebook 10)
│   ├── test/                     # evaluación final en test (notebook 11)
│   └── modelos/                  # modelo final entrenado (se genera con el 11; no se sube)
├── reports/                      # memoria en PDF
├── html/                         # notebooks exportados a HTML
├── requirements.txt
└── README.md
```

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
4. Ejecutar los notebooks en orden, del 01 al 11. Cada notebook guarda sus resultados en `resultados/`, y los siguientes los leen.
5. Opcional, la demo: desde la raíz del repositorio, `python -m src.demo_terminal`. Pide la ciudad, la zona, el tipo, la superficie (en m², marla o kanal), los baños, las habitaciones y el precio pedido, y responde con el precio estimado y un veredicto (barato, algo barato, en línea con el mercado, algo caro o caro). Los umbrales salen de la distribución del error del modelo en la validación cruzada. Usa el modelo que guarda el notebook 11; si no existe, lo entrena.

Las versiones de `requirements.txt` están fijadas porque la partición train/test y los pliegues de la validación cruzada (`StratifiedGroupKFold`) pueden cambiar entre versiones de scikit-learn. Con esas versiones se obtienen exactamente los resultados de este repositorio.

## 9. Referencias

[1] Eriksen, M. D., Fout, H. B., Palim, M. y Rosenblatt, E. (2020). Contract Price Confirmation Bias: Evidence from Repeat Appraisals. *The Journal of Real Estate Finance and Economics*, 60, 77–98. https://doi.org/10.1007/s11146-019-09716-w

[2] Lee, C.-C., Lee, H.-Y., Yeh, W.-C. y Yu, Z. (2022). The impacts of task complexity, overconfidence, confirmation bias, customer influence, and anchoring on variations in real estate valuations. *International Journal of Strategic Property Management*, 26(2). https://journals.vilniustech.lt/index.php/IJSPM/article/view/16704

[3] Khan, M. Z. (6 de marzo de 2022). New property values bring FBR rates 'down to earth'. *Dawn*. https://www.dawn.com/news/1678545

[4] Zameen.com (2019). FBR valuation tables 2019 – What's coming next? https://www.zameen.com/blog/fbr-valuation-tables-2019-whats-coming-next.html

[5] Stang, M., Krämer, B., Nagl, C. y Schäfers, W. (2022). From human business to machine learning: methods for automating real estate appraisals and their practical implications. *Zeitschrift für Immobilienökonomie*. https://doi.org/10.1365/s41056-022-00063-1
