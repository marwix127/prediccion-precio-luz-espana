"""
Entrenamiento y evaluación de los modelos — versión v3 (con gas).

Lee data/features/dataset y compara 6 configuraciones:
  1. Referencia: precio de ayer a la misma hora (persistencia)
  2. Ridge con todas las variables
  3. XGBoost con calendario + retardos
  4. XGBoost con calendario + retardos + meteorología
  5. XGBoost con calendario + retardos + meteorología + previsiones de REE   (era el v2)
  6. XGBoost con todo lo anterior + gas (MIBGAS)                              (modelo v3)

Reentreno mensual (walk-forward): para predecir cada mes se entrena con todo lo
anterior. El modelo aprende la desviación respecto a la media de precios de los
7 días anteriores y luego se le suma esa media.

Hiperparámetros FIJOS (los de la versión A de comparar_gas_v2.py). La búsqueda
automática resultó poco fiable, así que solo se ejecuta si AJUSTAR = True.

Resultados en data/results/<VERSION>/:
  metricas.csv, metricas_por_mes.csv, predicciones.parquet,
  importancia_variables.csv, modelo_xgb.json

Uso (desde cualquier carpeta):
    python src/entrenar.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# --- Configuración -----------------------------------------------------------

VERSION = "v3_diario"

RAIZ = Path(__file__).resolve().parent.parent
FEATURES = RAIZ / "data" / "features" / "dataset"
RESULTADOS = RAIZ / "data" / "results" / VERSION

# Periodo de prueba. Noviembre y diciembre de 2026 se reservan como comprobación
# final: no los incluyas hasta tener el gas de esos meses y haber cerrado el modelo.
INICIO_PRUEBA = pd.Timestamp("2025-11-01", tz="UTC")
FIN_PRUEBA = pd.Timestamp("2026-11-01", tz="UTC")   # exclusivo
OBJETIVO = "precio"
SEMILLA = 42

# Cada cuánto se reentrena el modelo: "mensual", "semanal" o "diaria"
FRECUENCIA = "diaria"
# False = solo referencia, Ridge, XGBoost final y la media (mucho más rápido;
# útil con reentreno diario). True = también los XGBoost intermedios.
COMPLETO = False

PARAMS = {
    "subsample": 1.0,
    "n_estimators": 200,
    "min_child_weight": 10,
    "max_depth": 5,
    "learning_rate": 0.05,
    "colsample_bytree": 0.85,
}
AJUSTAR = False   # True = buscar hiperparámetros otra vez (lento y poco fiable)

CALENDARIO = ["hora_local", "dia_semana", "mes", "es_finde", "incluye_autoconsumo"]
RETARDOS = ["precio_lag_24", "precio_lag_168", "precio_media_7d"]
METEO = ["temp_media", "viento_medio", "radiacion_media"]
PREVISIONES = ["demanda_prev", "eolica_prev", "solar_prev"]
GAS = ["gas_d2", "gas_media_7d"]

CONJUNTOS = {
    "calendario + retardos": CALENDARIO + RETARDOS,
    "+ meteorología": CALENDARIO + RETARDOS + METEO,
    "+ previsiones REE": CALENDARIO + RETARDOS + METEO + PREVISIONES,
    "+ gas": CALENDARIO + RETARDOS + METEO + PREVISIONES + GAS,
}
TODAS = CONJUNTOS["+ gas"]

# Columna de predicción de cada configuración -> (modelo, variables)
MODELOS = {
    "pred_referencia": ("Referencia (precio de ayer)", "precio_lag_24"),
    "pred_ridge": ("Ridge", "todas"),
    "pred_xgb_calendario": ("XGBoost", "calendario + retardos"),
    "pred_xgb_meteo": ("XGBoost", "+ meteorología"),
    "pred_xgb_ree": ("XGBoost", "+ previsiones REE"),
    "pred_xgboost": ("XGBoost", "+ gas"),
    "pred_media": ("Media Ridge + XGBoost", "+ gas (modelo de producción)"),
}
COLUMNA_XGB = {
    "calendario + retardos": "pred_xgb_calendario",
    "+ meteorología": "pred_xgb_meteo",
    "+ previsiones REE": "pred_xgb_ree",
    "+ gas": "pred_xgboost",
}


# --- Datos -------------------------------------------------------------------

def cargar_datos():
    df = pd.read_parquet(FEATURES).sort_values("hora_utc").reset_index(drop=True)
    if df["hora_utc"].dt.tz is None:
        df["hora_utc"] = df["hora_utc"].dt.tz_localize("UTC")

    # Huecos sueltos en las previsiones: interpolación lineal (máx. 3 horas seguidas)
    df[PREVISIONES] = df[PREVISIONES].interpolate(limit=3)

    # Nivel reciente: media de las 168 h que terminan 24 h antes (ya conocidas al
    # predecir el día siguiente). Se calcula antes de quitar filas.
    df["precio_media_7d"] = df[OBJETIVO].shift(24).rolling(168, min_periods=150).mean()

    antes = len(df)
    df = df[df["hora_utc"] < FIN_PRUEBA]
    df = df.dropna(subset=[OBJETIVO] + TODAS)
    print(f"Filas utilizables: {len(df)} de {antes}")

    # Aviso si alguna variable (normalmente el gas) no llega al final de la prueba
    ultima = df["hora_utc"].max()
    if ultima < FIN_PRUEBA - pd.Timedelta(hours=1):
        print(f"AVISO: los datos completos terminan el {ultima:%d/%m/%Y %H:%M} UTC; "
              f"la prueba se corta ahí (¿falta gas reciente?)")
    return df


def periodos_prueba():
    """
    (inicio, fin) en UTC de cada bloque que se predice; antes de cada uno se reentrena.

    Los cortes se hacen a medianoche de MADRID, no de UTC: la subasta del día D
    cubre de 00:00 a 24:00 hora local, y al predecirlo (12:00 de D-1) solo se
    conocen los precios hasta las 24:00 de D-1. Con cortes en UTC, la hora 00:00
    local de D (23:00 UTC de D-1) se colaría en el entrenamiento.
    """
    paso = {"mensual": "MS", "semanal": "W-MON", "diaria": "D"}[FRECUENCIA]
    ini = pd.Timestamp(INICIO_PRUEBA.strftime("%Y-%m-%d"), tz="Europe/Madrid")
    fin = pd.Timestamp(FIN_PRUEBA.strftime("%Y-%m-%d"), tz="Europe/Madrid")
    cortes = pd.date_range(ini, fin, freq=paso)
    cortes = sorted({ini, *cortes, fin})
    cortes = [c.tz_convert("UTC") for c in cortes]
    return [(a, b) for a, b in zip(cortes[:-1], cortes[1:]) if a < b]


def metricas(real, pred):
    return (round(mean_absolute_error(real, pred), 2),
            round(float(np.sqrt(mean_squared_error(real, pred))), 2),
            round(float(np.mean(pred - real)), 2))


# --- Modelos -----------------------------------------------------------------

def crear_ridge():
    # Las variables de calendario son categorías: la hora 23 no es "23 veces" la hora 1
    categoricas = ["hora_local", "dia_semana", "mes"]
    numericas = [c for c in TODAS if c not in categoricas]
    preparacion = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
        ("num", StandardScaler(), numericas),
    ])
    return Pipeline([("prep", preparacion), ("ridge", Ridge(alpha=1.0))])


def ajustar_xgboost(X, y):
    """Búsqueda de hiperparámetros con validación temporal (solo si AJUSTAR = True)."""
    busqueda = RandomizedSearchCV(
        XGBRegressor(objective="reg:squarederror", random_state=SEMILLA, n_jobs=-1),
        param_distributions={
            "n_estimators": [200, 400, 600, 800],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.02, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 5, 10],
        },
        n_iter=20,
        cv=TimeSeriesSplit(n_splits=4),
        scoring="neg_mean_absolute_error",
        random_state=SEMILLA,
    )
    busqueda.fit(X, y)
    print(f"MAE en validación cruzada: {-busqueda.best_score_:.2f} €/MWh")
    return busqueda.best_params_


def predecir_bloque(entreno, prueba, params):
    """Entrena todos los modelos con `entreno` y devuelve sus predicciones en `prueba`."""
    y_entreno = entreno[OBJETIVO] - entreno["precio_media_7d"]
    nivel = prueba["precio_media_7d"].values
    salida = prueba[["hora_utc", OBJETIVO]].copy()

    salida["pred_referencia"] = prueba["precio_lag_24"].values

    ridge = crear_ridge().fit(entreno[TODAS], y_entreno)
    salida["pred_ridge"] = ridge.predict(prueba[TODAS]) + nivel

    modelo_final = None
    conjuntos = CONJUNTOS if COMPLETO else {"+ gas": CONJUNTOS["+ gas"]}
    for nombre, columnas in conjuntos.items():
        modelo = XGBRegressor(objective="reg:squarederror", random_state=SEMILLA,
                              n_jobs=-1, **params)
        modelo.fit(entreno[columnas], y_entreno)
        salida[COLUMNA_XGB[nombre]] = modelo.predict(prueba[columnas]) + nivel
        if nombre == "+ gas":
            modelo_final = modelo
    salida["pred_media"] = (salida["pred_ridge"] + salida["pred_xgboost"]) / 2
    return salida, modelo_final


# --- Ejecución ---------------------------------------------------------------

if __name__ == "__main__":
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    df = cargar_datos()
    print(f"Versión: {VERSION} | reentreno {FRECUENCIA} | {'todos los modelos' if COMPLETO else 'solo modelos finales'} | prueba {INICIO_PRUEBA:%m/%Y} - {FIN_PRUEBA:%m/%Y} (exclusivo)")

    params = PARAMS
    if AJUSTAR:
        print("\nAjustando XGBoost (puede tardar unos minutos)...")
        inicial = df[df["hora_utc"] < INICIO_PRUEBA]
        params = ajustar_xgboost(inicial[TODAS], inicial[OBJETIVO] - inicial["precio_media_7d"])
    print(f"Hiperparámetros: {params}")

    bloques, modelo_final = [], None
    for inicio, fin in periodos_prueba():
        entreno = df[df["hora_utc"] < inicio]
        prueba = df[(df["hora_utc"] >= inicio) & (df["hora_utc"] < fin)]
        if prueba.empty:
            print(f"Bloque {inicio:%m/%Y}: sin datos de prueba, se omite")
            continue
        local = inicio.tz_convert("Europe/Madrid")
        if FRECUENCIA == "mensual" or local.day <= 7 and local.weekday() == 0:
            print(f"Bloque {local:%d/%m/%Y}: entrena con {len(entreno)} filas, predice {len(prueba)}")
        salida, modelo_final = predecir_bloque(entreno, prueba, params)
        bloques.append(salida)

    predicciones = pd.concat(bloques, ignore_index=True)

    # Métricas globales
    filas = []
    modelos = {c: v for c, v in MODELOS.items() if c in predicciones.columns}
    for col, (modelo, variables) in modelos.items():
        mae, rmse, sesgo = metricas(predicciones[OBJETIVO], predicciones[col])
        filas.append({"modelo": modelo, "variables": variables,
                      "MAE": mae, "RMSE": rmse, "sesgo": sesgo})
    tabla = pd.DataFrame(filas)

    # MAE por mes (en UTC, para no crear un "mes" suelto con la última hora)
    mes = predicciones["hora_utc"].dt.strftime("%Y-%m").rename("mes")
    por_mes = pd.DataFrame({
        col: (predicciones[col] - predicciones[OBJETIVO]).abs().groupby(mes).mean()
        for col in modelos
    }).round(1)

    importancia = (
        pd.DataFrame({"variable": TODAS, "importancia": modelo_final.feature_importances_})
        .sort_values("importancia", ascending=False)
    )

    tabla.to_csv(RESULTADOS / "metricas.csv", index=False)
    por_mes.to_csv(RESULTADOS / "metricas_por_mes.csv")
    predicciones.to_parquet(RESULTADOS / "predicciones.parquet", index=False)
    importancia.to_csv(RESULTADOS / "importancia_variables.csv", index=False)
    modelo_final.save_model(RESULTADOS / "modelo_xgb.json")

    pd.set_option("display.width", 200)
    print("\n--- Resultados en prueba (€/MWh) ---")
    print("(sesgo negativo = el modelo se queda corto)\n")
    print(tabla.to_string(index=False))
    print("\n--- MAE por mes (€/MWh) ---\n")
    print(por_mes.to_string())
    print("\n--- Importancia de variables (último XGBoost con gas) ---\n")
    print(importancia.to_string(index=False))
    print(f"\nGuardado en {RESULTADOS}")