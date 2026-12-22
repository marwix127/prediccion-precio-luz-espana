"""
¿Mejora el modelo con el precio del gas (MIBGAS)?

Compara XGBoost completo sin y con gas_d2 + gas_media_7d (mismo reentreno mensual,
misma prueba, mismos hiperparámetros, varias semillas). Como el gas debería
corregir sobre todo el nivel del precio, muestra también el sesgo, el MAE por mes
y el MAE por franja horaria.

Necesita haber ejecutado procesamiento.py con tabla_gas().
Reutiliza las funciones de analizar_variables.py (misma carpeta).

Uso:
    python src/comparar_gas.py
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import pruebas.variables.analizar_variables as av

GAS = ["gas_d2", "gas_media_7d"]


def predicciones(df, columnas, semilla):
    """Reentreno mensual; devuelve una tabla con la predicción de cada hora de prueba."""
    salida = []
    for entreno, prueba in av.bloques(df):
        modelo = XGBRegressor(objective="reg:squarederror", random_state=semilla,
                              n_jobs=-1, **av.PARAMS)
        modelo.fit(entreno[columnas], entreno[av.OBJETIVO] - entreno["precio_media_7d"])
        salida.append(pd.DataFrame({
            "hora_utc": prueba["hora_utc"].values,
            "real": prueba[av.OBJETIVO].values,
            "pred": modelo.predict(prueba[columnas]) + prueba["precio_media_7d"].values,
        }))
    return pd.concat(salida, ignore_index=True)


def franja(hora):
    if hora < 7:
        return "1 noche (0-6 h)"
    if hora < 17:
        return "2 sol (7-16 h)"
    return "3 tarde (17-23 h)"


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = av.cargar_datos()
    if not set(GAS) <= set(df.columns):
        raise SystemExit("No hay columnas de gas: ejecuta antes procesamiento.py con tabla_gas().")
    df = df.dropna(subset=GAS).reset_index(drop=True)

    if av.PARAMS is None:
        print("Buscando hiperparámetros (unos minutos)...")
        av.PARAMS = av.buscar_params(df)
    print(f"Hiperparámetros: {av.PARAMS}\n")

    versiones = {"A. sin gas": av.TODAS, "B. con gas": av.TODAS + GAS}
    resumen, por_mes, por_franja = [], {}, {}
    for nombre, columnas in versiones.items():
        tablas = [predicciones(df, columnas, s) for s in av.SEMILLAS]
        maes = [(t["pred"] - t["real"]).abs().mean() for t in tablas]
        sesgos = [(t["pred"] - t["real"]).mean() for t in tablas]
        resumen.append({"version": nombre, "MAE": round(np.mean(maes), 2),
                        "desv": round(np.std(maes), 2), "sesgo": round(np.mean(sesgos), 2),
                        "MAEs": " / ".join(f"{m:.2f}" for m in maes)})
        print(f"  {nombre:<11} MAE {np.mean(maes):.2f} ({resumen[-1]['MAEs']}) | sesgo {np.mean(sesgos):+.2f}")

        # Detalle con la media de las semillas
        t = tablas[0][["hora_utc", "real"]].copy()
        t["pred"] = np.mean([x["pred"].values for x in tablas], axis=0)
        t["err"] = (t["pred"] - t["real"]).abs()
        local = pd.to_datetime(t["hora_utc"], utc=True).dt.tz_convert("Europe/Madrid")
        # mes en UTC, para que la última hora (00:00 del 1/11 en Madrid) no cree un "mes" suelto
        mes_utc = pd.to_datetime(t["hora_utc"], utc=True).dt.strftime("%Y-%m").rename("mes")
        por_mes[nombre] = t["err"].groupby(mes_utc).mean()
        por_franja[nombre] = t["err"].groupby(local.dt.hour.map(franja)).mean()

    tabla = pd.DataFrame(resumen)
    ruido = max(2 * tabla["desv"].max(), 0.1)
    cambio = tabla.loc[1, "MAE"] - tabla.loc[0, "MAE"]
    veredicto = "sin efecto claro" if abs(cambio) <= ruido else ("MEJORA" if cambio < 0 else "empeora")
    print(f"\nCon gas respecto a sin gas: {cambio:+.2f} (umbral ~{ruido:.2f})  {veredicto}")

    print("\n--- MAE por mes ---")
    mes = pd.DataFrame(por_mes).round(1)
    mes["cambio"] = (mes["B. con gas"] - mes["A. sin gas"]).round(1)
    print(mes.to_string())

    print("\n--- MAE por franja horaria (hora de Madrid) ---")
    fr = pd.DataFrame(por_franja).round(1)
    fr["cambio"] = (fr["B. con gas"] - fr["A. sin gas"]).round(1)
    print(fr.to_string())

    av.SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(av.SALIDA / "comparar_gas.csv", index=False)
    mes.to_csv(av.SALIDA / "comparar_gas_por_mes.csv")
    print(f"\nGuardado en {av.SALIDA}")
    