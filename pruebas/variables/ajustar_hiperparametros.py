"""
Ajuste de hiperparámetros de XGBoost (modelo con gas) SIN usar el periodo de prueba.

  1. Validación: cada combinación se evalúa con reentreno mensual sobre el año
     anterior a la prueba (nov-2024 a oct-2025), igual que se usa el modelo.
  2. Las 3 mejores se repiten con 3 semillas, para no elegir una por suerte.
  3. La ganadora y los parámetros actuales se evalúan UNA sola vez en la prueba
     (nov-2025 a oct-2026). Ese es el resultado honesto.

Reutiliza funciones de analizar_variables.py (misma carpeta).
Tarda bastante (cientos de entrenamientos): ve mirando el progreso.

Uso:
    python src/ajustar_hiperparametros.py
"""

import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import pruebas.variables.analizar_variables as av

GAS = ["gas_d2", "gas_media_7d"]
COLUMNAS = av.TODAS + GAS

VAL_INICIO = pd.Timestamp("2024-11-01", tz="UTC")
VAL_FIN = pd.Timestamp("2025-11-01", tz="UTC")      # = inicio de la prueba
PRUEBA_INICIO = av.INICIO_PRUEBA                    # 2025-11-01
PRUEBA_FIN = av.FIN_PRUEBA                          # 2026-11-01

ACTUALES = {"subsample": 1.0, "n_estimators": 200, "min_child_weight": 10,
            "max_depth": 5, "learning_rate": 0.05, "colsample_bytree": 0.85}
REJILLA = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.02, 0.05, 0.1],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "min_child_weight": [1, 5, 10],
}
N_CANDIDATOS = 20     # combinaciones al azar (más los parámetros actuales)
N_FINALISTAS = 3
SEMILLAS = [0, 1, 2]


def bloques(df, inicio, fin):
    for i in pd.date_range(inicio, fin, freq="MS", inclusive="left"):
        f = i + pd.offsets.MonthBegin(1)
        yield df[df["hora_utc"] < i], df[(df["hora_utc"] >= i) & (df["hora_utc"] < f)]


def mae_walk_forward(df, params, inicio, fin, semilla):
    errores = []
    for entreno, prueba in bloques(df, inicio, fin):
        modelo = XGBRegressor(objective="reg:squarederror", random_state=semilla,
                              n_jobs=-1, **params)
        modelo.fit(entreno[COLUMNAS], entreno[av.OBJETIVO] - entreno["precio_media_7d"])
        pred = modelo.predict(prueba[COLUMNAS]) + prueba["precio_media_7d"].values
        errores.append(np.abs(pred - prueba[av.OBJETIVO].values))
    return float(np.concatenate(errores).mean())


def candidatos():
    rng = np.random.default_rng(42)
    vistos, lista = {tuple(sorted(ACTUALES.items()))}, [dict(ACTUALES)]
    while len(lista) < N_CANDIDATOS + 1:
        p = {k: v[rng.integers(len(v))] for k, v in REJILLA.items()}
        p = {k: (int(v) if isinstance(v, (np.integer, int)) else float(v)) for k, v in p.items()}
        clave = tuple(sorted(p.items()))
        if clave not in vistos:
            vistos.add(clave)
            lista.append(p)
    return lista


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = av.cargar_datos()
    df = df.dropna(subset=GAS).reset_index(drop=True)
    print(f"Filas: {len(df)} | datos desde {df['hora_utc'].min():%d/%m/%Y}")
    print(f"Validación: {VAL_INICIO:%m/%Y} - {VAL_FIN:%m/%Y} | prueba: {PRUEBA_INICIO:%m/%Y} - {PRUEBA_FIN:%m/%Y}")

    # 1. Todas las combinaciones en validación, una semilla
    lista = candidatos()
    print(f"\n=== 1. {len(lista)} combinaciones en validación (semilla 0) ===")
    filas, t0 = [], time.time()
    for i, p in enumerate(lista, 1):
        mae = mae_walk_forward(df, p, VAL_INICIO, VAL_FIN, 0)
        filas.append({**p, "MAE_val": round(mae, 2), "actuales": p == ACTUALES})
        marca = "  <- actuales" if p == ACTUALES else ""
        print(f"  [{i:>2}/{len(lista)}] MAE {mae:.2f}  {p}{marca}  ({time.time() - t0:.0f} s)")
    tabla = pd.DataFrame(filas).sort_values("MAE_val").reset_index(drop=True)

    # 2. Las mejores, con varias semillas
    print(f"\n=== 2. Las {N_FINALISTAS} mejores con {len(SEMILLAS)} semillas (validación) ===")
    finalistas = []
    for _, f in tabla.head(N_FINALISTAS).iterrows():
        p = {k: f[k] for k in REJILLA}
        p = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v))
             for k, v in p.items()}
        maes = [mae_walk_forward(df, p, VAL_INICIO, VAL_FIN, s) for s in SEMILLAS]
        finalistas.append((np.mean(maes), np.std(maes), p))
        print(f"  MAE {np.mean(maes):.2f} ± {np.std(maes):.2f}  {p}")
    if not any(p == ACTUALES for _, _, p in finalistas):
        maes = [mae_walk_forward(df, ACTUALES, VAL_INICIO, VAL_FIN, s) for s in SEMILLAS]
        print(f"  MAE {np.mean(maes):.2f} ± {np.std(maes):.2f}  {ACTUALES}  <- actuales (referencia)")
    elegidos = min(finalistas, key=lambda x: x[0])[2]
    print(f"\nElegidos en validación: {elegidos}")

    # 3. Evaluación única en la prueba
    print(f"\n=== 3. Prueba (una sola vez), {len(SEMILLAS)} semillas ===")
    resultados = {}
    for nombre, p in [("actuales", ACTUALES), ("elegidos", elegidos)]:
        if nombre == "elegidos" and p == ACTUALES:
            print("  Los elegidos son los actuales: no hay nada que cambiar.")
            break
        maes = [mae_walk_forward(df, p, PRUEBA_INICIO, PRUEBA_FIN, s) for s in SEMILLAS]
        resultados[nombre] = maes
        print(f"  {nombre:<9} MAE {np.mean(maes):.2f} ({' / '.join(f'{m:.2f}' for m in maes)})")

    if len(resultados) == 2:
        cambio = np.mean(resultados["elegidos"]) - np.mean(resultados["actuales"])
        ruido = max(2 * max(np.std(v) for v in resultados.values()), 0.1)
        v = "sin efecto claro" if abs(cambio) <= ruido else ("MEJORA" if cambio < 0 else "empeora")
        print(f"\nElegidos respecto a actuales en prueba: {cambio:+.2f} (umbral ~{ruido:.2f})  {v}")

    av.SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(av.SALIDA / "ajuste_hiperparametros_validacion.csv", index=False)
    print(f"\nGuardado en {av.SALIDA}")