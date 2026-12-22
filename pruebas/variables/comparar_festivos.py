"""
¿Mejora el modelo con la variable es_festivo?

Compara XGBoost completo con y sin es_festivo (mismo reentreno mensual, misma
prueba, mismos hiperparámetros, varias semillas). Además del MAE global, da el
MAE solo en los días festivos: son pocos días al año, así que una mejora clara
en ellos casi no se nota en el MAE global.

Necesita haber ejecutado procesamiento.py con los festivos.
Reutiliza las funciones de analizar_variables.py (misma carpeta).

Uso:
    python src/comparar_festivos.py
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import pruebas.variables.analizar_variables as av


def predicciones(df, columnas, semilla):
    """Reentreno mensual; devuelve una tabla con el error de cada hora de prueba."""
    salida = []
    for entreno, prueba in av.bloques(df):
        modelo = XGBRegressor(objective="reg:squarederror", random_state=semilla,
                              n_jobs=-1, **av.PARAMS)
        modelo.fit(entreno[columnas], entreno[av.OBJETIVO] - entreno["precio_media_7d"])
        pred = modelo.predict(prueba[columnas]) + prueba["precio_media_7d"].values
        salida.append(pd.DataFrame({
            "es_festivo": prueba["es_festivo"].values,
            "error_abs": np.abs(pred - prueba[av.OBJETIVO].values),
        }))
    return pd.concat(salida, ignore_index=True)


if __name__ == "__main__":
    df = av.cargar_datos()
    if "es_festivo" not in df.columns:
        raise SystemExit("No hay columna es_festivo: ejecuta antes procesamiento.py con los festivos.")

    prueba = df[df["hora_utc"] >= av.INICIO_PRUEBA]
    dias = prueba.loc[prueba["es_festivo"] == 1, "hora_utc"].dt.tz_convert("Europe/Madrid").dt.date.unique()
    print(f"Festivos en el periodo de prueba: {len(dias)} días "
          f"({(prueba['es_festivo'] == 1).sum()} horas de {len(prueba)})")
    print("  " + ", ".join(d.strftime("%d/%m/%Y") for d in sorted(dias)))

    if av.PARAMS is None:
        print("\nBuscando hiperparámetros (unos minutos)...")
        av.PARAMS = av.buscar_params(df)
    print(f"Hiperparámetros: {av.PARAMS}\n")

    versiones = {
        "A. sin festivos": av.TODAS,
        "B. con es_festivo": av.TODAS + ["es_festivo"],
    }
    filas = []
    for nombre, columnas in versiones.items():
        glob, fest = [], []
        for s in av.SEMILLAS:
            p = predicciones(df, columnas, s)
            glob.append(p["error_abs"].mean())
            fest.append(p.loc[p["es_festivo"] == 1, "error_abs"].mean())
        filas.append({"version": nombre,
                      "MAE": round(np.mean(glob), 2), "desv": round(np.std(glob), 2),
                      "MAE_festivos": round(np.mean(fest), 2), "desv_fest": round(np.std(fest), 2)})
        print(f"  {nombre:<20} MAE {np.mean(glob):.2f} | MAE en festivos {np.mean(fest):.2f}")

    tabla = pd.DataFrame(filas)
    ruido = max(2 * tabla["desv"].max(), 0.1)
    ruido_f = max(2 * tabla["desv_fest"].max(), 0.1)
    cambio = tabla.loc[1, "MAE"] - tabla.loc[0, "MAE"]
    cambio_f = tabla.loc[1, "MAE_festivos"] - tabla.loc[0, "MAE_festivos"]

    def veredicto(c, r):
        return "sin efecto claro" if abs(c) <= r else ("MEJORA" if c < 0 else "empeora")

    print(f"\nCon es_festivo respecto a sin:")
    print(f"  global:   {cambio:+.2f}  (umbral ~{ruido:.2f})  {veredicto(cambio, ruido)}")
    print(f"  festivos: {cambio_f:+.2f}  (umbral ~{ruido_f:.2f})  {veredicto(cambio_f, ruido_f)}")

    av.SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(av.SALIDA / "comparar_festivos.csv", index=False)
    print(f"\nGuardado en {av.SALIDA}")