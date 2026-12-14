# Funciones de visualización para el EDA y para evaluar los modelos.

# Todas reciben un DataFrame para poder llamarlas desde cualquier notebook.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
COLOR = "steelblue"


# Añade un título al gráfico.
def _titulo(ax, texto):
    ax.set_title(texto, fontsize=12, fontweight="bold")


# Muestra el porcentaje de valores faltantes por columna.
def plot_valores_nulos(df: pd.DataFrame, figsize=(9, 4)):
    pct = (df.isna().mean() * 100).sort_values(ascending=False)
    pct = pct[pct > 0]
    fig, ax = plt.subplots(figsize=figsize)
    if pct.empty:
        ax.text(0.5, 0.5, "No hay valores nulos", ha="center", va="center")
        ax.axis("off")
    else:
        sns.barplot(x=pct.values, y=pct.index, ax=ax, color=COLOR)
        for i, v in enumerate(pct.values):
            ax.text(v, i, f" {v:.1f}%", va="center")
        ax.set_xlabel("% de nulos")
        _titulo(ax, "Valores faltantes por columna")
    plt.tight_layout()
    return fig


# Muestra el porcentaje de ceros por columna.
# En este dataset un 0 suele ser un dato no informado.
def plot_ceros(df: pd.DataFrame, cols=("baths", "bedrooms", "price"), figsize=(8, 4)):
    cols = [c for c in cols if c in df.columns]
    pct = pd.Series({c: (df[c] == 0).mean() * 100 for c in cols}).sort_values()
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=pct.values, y=pct.index, ax=ax, color="darkorange")
    for i, v in enumerate(pct.values):
        ax.text(v, i, f" {v:.1f}%", va="center")
    ax.set_xlabel("% de filas con valor 0")
    _titulo(ax, "Ceros por columna (posibles datos no informados)")
    plt.tight_layout()
    return fig


# Muestra el histograma y boxplot de una variable numérica.
# log=True aplica la transformación log1p.
def plot_distribucion_numerica(df: pd.DataFrame, col: str, bins=40, log=False,
                               figsize=(12, 4)):
    serie = df[col].dropna()
    etiqueta = col
    if log:
        serie = np.log1p(serie[serie >= 0])
        etiqueta = f"log1p({col})"
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    sns.histplot(serie, bins=bins, kde=True, ax=axes[0], color=COLOR)
    axes[0].set_xlabel(etiqueta)
    _titulo(axes[0], f"Distribución de {etiqueta}")
    sns.boxplot(x=serie, ax=axes[1], color=COLOR)
    axes[1].set_xlabel(etiqueta)
    _titulo(axes[1], f"Boxplot de {etiqueta}")
    plt.tight_layout()
    return fig


# Crea una cuadrícula de histogramas para varias variables numéricas.
def plot_distribuciones_numericas(df: pd.DataFrame, cols=None, ncols=3, bins=40):
    cols = cols or df.select_dtypes(include="number").columns.tolist()
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, col in zip(axes, cols):
        sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax, color=COLOR)
        ax.set_title(col)
    for ax in axes[len(cols):]:
        ax.axis("off")
    plt.tight_layout()
    return fig


# Muestra las categorías más frecuentes y su porcentaje.
def plot_categorica(df: pd.DataFrame, col: str, top_n=15, figsize=(8, 5)):
    vc = df[col].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(x=vc.values, y=vc.index.astype(str), ax=ax, color=COLOR)
    total = len(df)
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v:,} ({v / total:.1%})", va="center")
    ax.set_xlabel("Nº de anuncios")
    _titulo(ax, f"Frecuencia de {col} (top {top_n})")
    plt.tight_layout()
    return fig


# Muestra una matriz triangular de correlaciones.
def plot_correlaciones(df: pd.DataFrame, cols=None, figsize=(9, 7), annot=True,
                       method="spearman"):
    num = df[cols] if cols else df.select_dtypes(include="number")
    corr = num.corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr, mask=mask, annot=annot, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax)
    _titulo(ax, f"Matriz de correlación ({method})")
    plt.tight_layout()
    return fig


# Muestra un boxplot de una variable numérica según una categoría.
def plot_boxplot_por_categoria(df: pd.DataFrame, cat: str, num: str, top_n=10,
                               log=True, figsize=(10, 5)):
    orden = df[cat].value_counts().head(top_n).index
    datos = df[df[cat].isin(orden)]
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=datos, x=cat, y=num, order=orden, ax=ax, color=COLOR)
    if log:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45)
    _titulo(ax, f"{num} por {cat}" + (" (escala log)" if log else ""))
    plt.tight_layout()
    return fig


# Muestra la relación entre dos variables mediante un gráfico de dispersión.
# Utiliza una muestra aleatoria para agilizar el gráfico.
def plot_scatter(df: pd.DataFrame, x: str, y: str, hue=None, muestra=20000,
                 logx=False, logy=False, figsize=(8, 5)):
    datos = df.sample(min(muestra, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(data=datos, x=x, y=y, hue=hue, alpha=0.3, s=12, ax=ax)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    _titulo(ax, f"{y} vs {x}")
    plt.tight_layout()
    return fig


# Calcula y muestra el porcentaje de outliers por variable numérica.
# Utiliza la regla de 1.5 veces el rango intercuartílico (IQR).
def plot_outliers_iqr(df: pd.DataFrame, cols=None, figsize=(9, 4)):
    num = df[cols] if cols else df.select_dtypes(include="number")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    pct = (((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).mean() * 100)
    pct = pct[pct > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=figsize)
    if pct.empty:
        ax.text(0.5, 0.5, "No se detectan outliers", ha="center", va="center")
        ax.axis("off")
    else:
        sns.barplot(x=pct.values, y=pct.index, ax=ax, color="indianred")
        for i, v in enumerate(pct.values):
            ax.text(v, i, f" {v:.1f}%", va="center")
        ax.set_xlabel("% de outliers (IQR)")
        _titulo(ax, "Outliers por variable")
    plt.tight_layout()
    return fig


# Muestra la ubicación geográfica de los anuncios mediante longitud y latitud.
# Permite detectar coordenadas erróneas.
def plot_mapa_coordenadas(df: pd.DataFrame, hue="city", muestra=30000, figsize=(7, 7)):
    datos = df.sample(min(muestra, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=figsize)
    sns.scatterplot(data=datos, x="longitude", y="latitude", hue=hue, s=6,
                    alpha=0.5, ax=ax)
    ax.legend(loc="best", fontsize=8, markerscale=2)
    _titulo(ax, "Ubicación de los anuncios")
    plt.tight_layout()
    return fig


# Muestra el número de anuncios publicados por periodo.
# Convierte la fecha al formato indicado si está almacenada como texto.
def plot_serie_temporal(df: pd.DataFrame, fecha="date_added", freq="M",
                        formato="%m-%d-%Y", figsize=(10, 4)):
    f = pd.to_datetime(df[fecha], format=formato, errors="coerce")
    s = f.dropna().dt.to_period(freq).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(s.index.astype(str), s.values, marker="o", color=COLOR)
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylabel("Nº de anuncios")
    _titulo(ax, "Anuncios publicados por periodo")
    plt.tight_layout()
    return fig


# =====================================================================
# Gráficos para evaluar modelos
# Reciben lo que devuelve src/evaluacion.py:
#   - resultados: tabla de cargar_resultados() o de evaluar_modelo()
#     (columnas modelo, fold, rmse_log, mae_log, error_pct_mediano, mae_eur, r2_log).
#   - pred: predicciones fuera de fold de evaluar_modelo()
#     (columnas city, property_type, real_log, pred_log).
#     Se puede pasar un diccionario {nombre: pred} para comparar varios modelos.
# =====================================================================

NOMBRES_GRUPOS = {"city": "ciudad", "property_type": "tipo de vivienda"}

ETIQUETAS_METRICAS = {
    "rmse_log": "RMSE (log del precio)",
    "mae_log": "MAE (log del precio)",
    "error_pct_mediano": "Error porcentual mediano (%)",
    "mae_eur": "MAE (€)",
    "r2_log": "R² (log del precio)",
}


def _como_diccionario(pred, nombre="Modelo"):
    return pred if isinstance(pred, dict) else {nombre: pred}


# Compara los modelos con la media de una métrica y su desviación entre folds.
# Ordena de mejor a peor (en R² más alto es mejor; en el resto, más bajo).
def plot_comparacion_modelos(resultados: pd.DataFrame, metrica="rmse_log", figsize=(8, 4.5)):
    media = resultados[resultados["fold"] == "media"].set_index("modelo")[metrica]
    desv = resultados[resultados["fold"] == "desv"].set_index("modelo")[metrica]
    mayor_es_mejor = metrica == "r2_log"
    media = media.sort_values(ascending=mayor_es_mejor)   # el mejor queda arriba en barh
    desv = desv.reindex(media.index)

    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(media.index, media.values, xerr=desv.values, color=COLOR, capsize=3)
    for i, v in enumerate(media.values):   # valor dentro de la barra, para no tapar la desviación
        texto = f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}".replace(",", ".")
        ax.text(v * 0.98, i, texto, va="center", ha="right", color="white", fontsize=9,
                fontweight="bold")
    ax.set_xlabel(f"{ETIQUETAS_METRICAS.get(metrica, metrica)} en validación")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("¿Qué modelo se equivoca menos?\n"
                 "Media de los 5 folds de validación, con su desviación", loc="left")
    plt.tight_layout()
    return fig


# Compara el precio real con el predicho, en log o en euros (escala log en los ejes).
# Cada punto es un anuncio; lo ideal es que queden sobre la diagonal.
def plot_real_vs_predicho(pred, muestra=20000, figsize=None):
    preds = _como_diccionario(pred)
    figsize = figsize or (5.5 * len(preds), 5)
    fig, axes = plt.subplots(1, len(preds), figsize=figsize, squeeze=False)
    for ax, (nombre, p) in zip(axes[0], preds.items()):
        datos = p.dropna(subset=["pred_log"])
        datos = datos.sample(min(muestra, len(datos)), random_state=42)
        real, predicho = np.exp(datos["real_log"]), np.exp(datos["pred_log"])
        ax.scatter(real, predicho, s=5, alpha=0.2, color=COLOR)
        limites = [min(real.min(), predicho.min()), max(real.max(), predicho.max())]
        ax.plot(limites, limites, color="indianred", lw=1.5, label="predicción perfecta")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Precio real (€, escala log)")
        ax.set_ylabel("Precio predicho (€, escala log)")
        ax.set_title(nombre, loc="left")
        ax.legend(frameon=False, loc="upper left")
        ax.grid(alpha=0.3)
    fig.suptitle("¿Se acercan las predicciones al precio real?\n"
                 "Precio real frente a predicho en validación (muestra de anuncios)",
                 x=0.02, ha="left")
    plt.tight_layout()
    return fig


# Muestra los residuos (predicho - real, en log):
# a la izquierda frente al precio predicho, para ver si el error depende del precio;
# a la derecha su distribución. Un residuo de +0,1 es predecir un 10 % de más, aprox.
def plot_residuos(pred, muestra=20000, figsize=(12, 4.5), nombre="Modelo"):
    preds = _como_diccionario(pred, nombre)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for i, (nom, p) in enumerate(preds.items()):
        datos = p.dropna(subset=["pred_log"])
        residuo = datos["pred_log"] - datos["real_log"]
        color = COLOR if len(preds) == 1 else None
        m = datos.sample(min(muestra, len(datos)), random_state=42).index
        axes[0].scatter(np.exp(datos.loc[m, "pred_log"]), residuo.loc[m], s=5, alpha=0.2,
                        color=color or f"C{i}", label=nom)
        axes[1].hist(residuo, bins=80, range=(-1.5, 1.5), histtype="step" if len(preds) > 1 else "bar",
                     color=color or f"C{i}", lw=1.5, alpha=0.9, label=f"{nom} (mediana {residuo.median():+.3f})")
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Precio predicho (€, escala log)")
    axes[0].set_ylabel("Residuo (predicho − real, log)")
    axes[1].axvline(0, color="black", lw=1)
    axes[1].set_xlabel("Residuo (predicho − real, log)")
    axes[1].set_ylabel("Nº de anuncios")
    axes[1].legend(frameon=False, fontsize=8)
    if len(preds) > 1:
        axes[0].legend(frameon=False, markerscale=3)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("¿Se equivoca el modelo igual en todos los precios?\n"
                 "Residuos en validación: frente al precio predicho y su distribución",
                 x=0.02, ha="left")
    plt.tight_layout()
    return fig


# Calcula el error de cada grupo (ciudad, tipo de vivienda...) a partir de las predicciones.
def error_por_grupo(pred, grupo="city") -> pd.DataFrame:
    filas = []
    for nombre, p in _como_diccionario(pred).items():
        datos = p.dropna(subset=["pred_log"])
        for valor, d in datos.groupby(grupo, observed=True):
            error = d["pred_log"] - d["real_log"]
            filas.append({
                grupo: valor,
                "modelo": nombre,
                "anuncios": len(d),
                "rmse_log": np.sqrt((error ** 2).mean()),
                "error_pct_mediano": ((np.exp(error) - 1).abs() * 100).median(),
                "sesgo_mediano_pct": (np.exp(error.median()) - 1) * 100,
            })
    return pd.DataFrame(filas)


# Muestra el error de cada grupo (por defecto, el error porcentual mediano por ciudad).
# Con varios modelos, una barra por modelo. Debajo de cada grupo, el número de anuncios.
def plot_error_por_grupo(pred, grupo="city", metrica="error_pct_mediano", figsize=(9, 4.5)):
    tabla = error_por_grupo(pred, grupo)
    orden = (tabla.groupby(grupo, observed=True)[metrica].mean()
             .sort_values(ascending=False).index)
    anuncios = tabla.groupby(grupo, observed=True)["anuncios"].first()

    fig, ax = plt.subplots(figsize=figsize)
    modelos = tabla["modelo"].unique()
    sns.barplot(data=tabla, x=grupo, y=metrica, hue="modelo" if len(modelos) > 1 else None,
                order=orden, color=COLOR if len(modelos) == 1 else None, ax=ax)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f" if metrica == "error_pct_mediano" else "%.3f", fontsize=8)
    ax.set_xticks(range(len(orden)),
                  [f"{v}\n({anuncios[v]:,} anuncios)".replace(",", ".") for v in orden])
    ax.set_xlabel("")
    ax.set_ylabel(ETIQUETAS_METRICAS.get(metrica, metrica))
    if len(modelos) > 1:
        ax.legend(frameon=False, title=None)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"¿Dónde se equivoca más el modelo?\n"
                 f"{ETIQUETAS_METRICAS.get(metrica, metrica)} en validación por "
                 f"{NOMBRES_GRUPOS.get(grupo, grupo)}", loc="left")
    plt.tight_layout()
    return fig
