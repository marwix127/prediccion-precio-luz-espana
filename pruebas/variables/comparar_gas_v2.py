"""
Siguientes pruebas con el gas:
  1. ¿Mejora si se reajustan los hiperparámetros con el gas incluido?
  2. ¿Mejora si se añade la variación del gas (gas_d2 - gas_media_7d)?

Versiones (todas con gas, mismo reentreno mensual y misma prueba, varias semillas):
  A. gas                     | hiperparámetros actuales (elegidos sin gas)
  B. gas + variación         | hiperparámetros actuales
  C. gas                     | hiperparámetros reajustados con gas
  D. gas + variación         | hiperparámetros reajustados con gas + variación

A es la referencia (lo que dio comparar_gas.py). Así se ve por separado qué
aporta la variable nueva (A->B, C->D) y qué aporta reajustar (A->C, B->D).

Uso:
    python src/comparar_gas_v2.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

import pruebas.variables.analizar_variables as av

GAS = ["gas_d2", "gas_media_7d"]
GAS_VAR = GAS + ["gas_var_7d"]


def buscar(df, columnas):
    """Misma búsqueda que entrenar.py, con la lista de variables que se le pase."""
    inicial = df[df["hora_utc"] < av.INICIO_PRUEBA]
    busqueda = RandomizedSearchCV(
        XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1),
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
        random_state=42,
    )
    busqueda.fit(inicial[columnas], inicial[av.OBJETIVO] - inicial["precio_media_7d"])
    return busqueda.best_params_


def errores(df, columnas, params, semilla):
    """Reentreno mensual; devuelve (hora_utc, error con signo) de cada hora de prueba."""
    salida = []
    for entreno, prueba in av.bloques(df):
        modelo = XGBRegressor(objective="reg:squarederror", random_state=semilla,
                              n_jobs=-1, **params)
        modelo.fit(entreno[columnas], entreno[av.OBJETIVO] - entreno["precio_media_7d"])
        pred = modelo.predict(prueba[columnas]) + prueba["precio_media_7d"].values
        salida.append(pd.DataFrame({"hora_utc": prueba["hora_utc"].values,
                                    "error": pred - prueba[av.OBJETIVO].values}))
    return pd.concat(salida, ignore_index=True)


def franja(hora):
    return "noche (0-6 h)" if hora < 7 else "sol (7-16 h)" if hora < 17 else "tarde (17-23 h)"


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = av.cargar_datos()
    if not set(GAS) <= set(df.columns):
        raise SystemExit("No hay columnas de gas: ejecuta antes procesamiento.py con tabla_gas().")
    df = df.dropna(subset=GAS).reset_index(drop=True)
    df["gas_var_7d"] = df["gas_d2"] - df["gas_media_7d"]

    print("Buscando hiperparámetros (3 búsquedas, puede tardar)...")
    params_actuales = av.PARAMS or av.buscar_params(df)     # los de siempre (sin gas)
    params_gas = buscar(df, av.TODAS + GAS)
    params_gas_var = buscar(df, av.TODAS + GAS_VAR)
    print(f"  actuales (sin gas):  {params_actuales}")
    print(f"  con gas:             {params_gas}")
    print(f"  con gas + variación: {params_gas_var}\n")

    versiones = {
        "A. gas | params actuales": (av.TODAS + GAS, params_actuales),
        "B. gas+var | params actuales": (av.TODAS + GAS_VAR, params_actuales),
        "C. gas | params reajustados": (av.TODAS + GAS, params_gas),
        "D. gas+var | params reajustados": (av.TODAS + GAS_VAR, params_gas_var),
    }

    resumen, franjas = [], {}
    for nombre, (columnas, params) in versiones.items():
        tablas = [errores(df, columnas, params, s) for s in av.SEMILLAS]
        maes = [t["error"].abs().mean() for t in tablas]
        resumen.append({"version": nombre, "MAE": round(np.mean(maes), 2),
                        "desv": round(np.std(maes), 2),
                        "sesgo": round(np.mean([t["error"].mean() for t in tablas]), 2)})
        print(f"  {nombre:<32} MAE {np.mean(maes):.2f} "
              f"({' / '.join(f'{m:.2f}' for m in maes)}) | sesgo {resumen[-1]['sesgo']:+.2f}")

        err = np.mean([t["error"].abs().values for t in tablas], axis=0)
        hora = pd.to_datetime(tablas[0]["hora_utc"], utc=True).dt.tz_convert("Europe/Madrid").dt.hour
        franjas[nombre[:2].strip(". ")] = pd.Series(err).groupby(hora.map(franja).values).mean()

    tabla = pd.DataFrame(resumen)
    ruido = max(2 * tabla["desv"].max(), 0.1)
    base = tabla.loc[0, "MAE"]
    print(f"\nCambios respecto a A (umbral de ruido ~{ruido:.2f} €/MWh):")
    for _, f in tabla.iloc[1:].iterrows():
        c = f["MAE"] - base
        v = "sin efecto claro" if abs(c) <= ruido else ("MEJORA" if c < 0 else "empeora")
        print(f"  {f['version']:<32} {c:+.2f}  {v}")

    print("\n--- MAE por franja horaria (hora de Madrid) ---")
    print(pd.DataFrame(franjas).round(1).to_string())

    av.SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(av.SALIDA / "comparar_gas_v2.csv", index=False)
    print(f"\nGuardado en {av.SALIDA}")