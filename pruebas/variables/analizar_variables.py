"""
Análisis de variables: ¿qué aporta cada una al modelo final (XGBoost completo)?

Usa el mismo esquema que entrenar.py (reentreno mensual, objetivo = desviación
respecto a la media de 7 días, prueba nov-2025 a oct-2026) y responde a tres preguntas:

  1. Ruido: ¿cuánto varía el MAE solo por cambiar la semilla aleatoria?
     Cualquier mejora menor que esto no es fiable.
  2. Importancia por permutación: si desordeno una variable en el periodo de
     prueba, ¿cuánto empeora el MAE? Mide lo que el modelo usa de verdad.
  3. Ablación por grupos: si reentreno SIN un grupo de variables, ¿empeora,
     mejora o se queda igual? Detecta grupos redundantes o que sobran.

Resultados en data/results/analisis_variables/.

Uso (desde cualquier carpeta):
    python src/analizar_variables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

# --- Configuración -----------------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent
FEATURES = RAIZ / "data" / "features" / "dataset"
SALIDA = RAIZ / "data" / "results" / "analisis_variables"

INICIO_PRUEBA = pd.Timestamp("2025-11-01", tz="UTC")
FIN_PRUEBA = pd.Timestamp("2026-11-01", tz="UTC")   # exclusivo
OBJETIVO = "precio"

PARAMS = {
    'subsample': 1.0,
    'n_estimators': 200,
    'min_child_weight': 10,
    'max_depth': 5,
    'learning_rate': 0.05,
    'colsample_bytree': 0.85
}
SEMILLAS = [0, 1, 2]          # más semillas = estimación de ruido más fiable, más lento
REPETICIONES_PERMUTACION = 3

GRUPOS = {
    "calendario": ["hora_local", "dia_semana", "mes", "es_finde", "incluye_autoconsumo"],
    "retardos": ["precio_lag_24", "precio_lag_168", "precio_media_7d"],
    "meteorologia": ["temp_media", "viento_medio", "radiacion_media"],
    "previsiones_REE": ["demanda_prev", "eolica_prev", "solar_prev"],
}
TODAS = [c for cols in GRUPOS.values() for c in cols]
PREVISIONES = GRUPOS["previsiones_REE"]


# --- Datos y entrenamiento ---------------------------------------------------

def cargar_datos():
    df = pd.read_parquet(FEATURES).sort_values("hora_utc").reset_index(drop=True)
    if df["hora_utc"].dt.tz is None:
        df["hora_utc"] = df["hora_utc"].dt.tz_localize("UTC")
    df[PREVISIONES] = df[PREVISIONES].interpolate(limit=3)
    df["precio_media_7d"] = df[OBJETIVO].shift(24).rolling(168, min_periods=150).mean()
    df = df.dropna(subset=[OBJETIVO] + TODAS)
    return df[df["hora_utc"] < FIN_PRUEBA].reset_index(drop=True)


def bloques(df):
    """(entreno, prueba) de cada mes del periodo de prueba, como en entrenar.py."""
    for inicio in pd.date_range(INICIO_PRUEBA, FIN_PRUEBA, freq="MS", inclusive="left"):
        fin = inicio + pd.offsets.MonthBegin(1)
        yield (df[df["hora_utc"] < inicio],
               df[(df["hora_utc"] >= inicio) & (df["hora_utc"] < fin)])


def walk_forward(df, columnas, semilla):
    """Reentrena mes a mes. Devuelve el MAE y los modelos con su bloque de prueba."""
    errores, modelos = [], []
    for entreno, prueba in bloques(df):
        modelo = XGBRegressor(objective="reg:squarederror", random_state=semilla,
                              n_jobs=-1, **PARAMS)
        modelo.fit(entreno[columnas], entreno[OBJETIVO] - entreno["precio_media_7d"])
        pred = modelo.predict(prueba[columnas]) + prueba["precio_media_7d"].values
        errores.append(np.abs(pred - prueba[OBJETIVO].values))
        modelos.append((modelo, prueba))
    return float(np.concatenate(errores).mean()), modelos


def mae_permutado(modelos, columnas, variable, rng):
    """MAE en prueba desordenando `variable` dentro de cada mes (sin reentrenar)."""
    errores = []
    for modelo, prueba in modelos:
        X = prueba[columnas].copy()
        X[variable] = rng.permutation(X[variable].values)
        pred = modelo.predict(X) + prueba["precio_media_7d"].values
        errores.append(np.abs(pred - prueba[OBJETIVO].values))
    return float(np.concatenate(errores).mean())


# --- Ejecución ---------------------------------------------------------------

if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    df = cargar_datos()
    print(f"Filas: {len(df)} | prueba {INICIO_PRUEBA:%m/%Y} - {FIN_PRUEBA:%m/%Y} (exclusivo)")

    # 1. Ruido entre semillas
    print("\n=== 1. Modelo completo con distintas semillas ===")
    base, modelos_base = {}, None
    for s in SEMILLAS:
        base[s], modelos = walk_forward(df, TODAS, s)
        if modelos_base is None:
            modelos_base = modelos
        print(f"  semilla {s}: MAE {base[s]:.2f}")
    mae_base = np.mean(list(base.values()))
    ruido = np.std(list(base.values()))
    print(f"  media {mae_base:.2f} | desviación entre semillas {ruido:.2f}")
    print(f"  -> diferencias menores de ~{max(2 * ruido, 0.1):.2f} €/MWh no son fiables")

    # 2. Importancia por permutación (con los modelos de la primera semilla)
    print("\n=== 2. Importancia por permutación (cuánto sube el MAE al desordenar) ===")
    rng = np.random.default_rng(42)
    mae_ref = base[SEMILLAS[0]]
    filas = []
    for var in TODAS:
        subidas = [mae_permutado(modelos_base, TODAS, var, rng) - mae_ref
                   for _ in range(REPETICIONES_PERMUTACION)]
        grupo = next(g for g, cols in GRUPOS.items() if var in cols)
        filas.append({"variable": var, "grupo": grupo,
                      "subida_MAE": round(np.mean(subidas), 2),
                      "desv": round(np.std(subidas), 2)})
    perm = pd.DataFrame(filas).sort_values("subida_MAE", ascending=False)
    print(perm.to_string(index=False))
    perm.to_csv(SALIDA / "importancia_permutacion.csv", index=False)

    # 3. Ablación por grupos (reentrenando sin cada grupo)
    print("\n=== 3. Reentrenando sin cada grupo de variables ===")
    filas = []
    for grupo, cols in GRUPOS.items():
        columnas = [c for c in TODAS if c not in cols]
        maes = [walk_forward(df, columnas, s)[0] for s in SEMILLAS]
        cambio = np.mean(maes) - mae_base
        if abs(cambio) <= max(2 * ruido, 0.1):
            veredicto = "sin efecto claro"
        elif cambio > 0:
            veredicto = "aporta (quitarlo empeora)"
        else:
            veredicto = "sobra (quitarlo mejora)"
        filas.append({"sin_grupo": grupo, "MAE": round(np.mean(maes), 2),
                      "cambio": round(cambio, 2), "veredicto": veredicto})
        print(f"  sin {grupo:<16} MAE {np.mean(maes):.2f} ({cambio:+.2f})  {veredicto}")
    abl = pd.DataFrame(filas)
    abl.to_csv(SALIDA / "ablacion_grupos.csv", index=False)

    print(f"\nGuardado en {SALIDA}")