"""
¿Mejora el modelo si usa cada punto meteorológico por separado en vez de la media?

Compara tres versiones de XGBoost completo (mismo reentreno mensual, misma prueba,
mismos hiperparámetros, varias semillas):
  A. Actual: medias de viento y radiación
  B. Medias + columnas por punto (viento_p_*, rad_p_*)
  C. Solo columnas por punto (sin las medias)

Necesita haber ejecutado procesamiento.py con leer_openmeteo_por_punto().
Reutiliza las funciones de analizar_variables.py (tiene que estar en la misma carpeta).

Uso:
    python src/comparar_puntos.py
"""

import numpy as np
import pandas as pd

import pruebas.variables.analizar_variables as av

if __name__ == "__main__":
    df = av.cargar_datos()
    puntos = [c for c in df.columns if c.startswith(("viento_p_", "rad_p_"))]
    if not puntos:
        raise SystemExit("No hay columnas viento_p_* / rad_p_*: ejecuta antes procesamiento.py "
                         "con leer_openmeteo_por_punto().")
    df = df.dropna(subset=puntos).reset_index(drop=True)
    print(f"Filas: {len(df)} | columnas por punto: {', '.join(puntos)}")

    if av.PARAMS is None:
        print("\nBuscando hiperparámetros (unos minutos)...")
        av.PARAMS = av.buscar_params(df)
    print(f"Hiperparámetros: {av.PARAMS}")

    medias = ["viento_medio", "radiacion_media"]
    versiones = {
        "A. medias (actual)": av.TODAS,
        "B. medias + puntos": av.TODAS + puntos,
        "C. solo puntos": [c for c in av.TODAS if c not in medias] + puntos,
    }

    print()
    filas = []
    for nombre, columnas in versiones.items():
        maes = [av.walk_forward(df, columnas, s)[0] for s in av.SEMILLAS]
        filas.append({"version": nombre, "n_variables": len(columnas),
                      "MAE_medio": round(np.mean(maes), 2),
                      "desv_semillas": round(np.std(maes), 2),
                      "MAEs": " / ".join(f"{m:.2f}" for m in maes)})
        print(f"  {nombre:<20} MAE {np.mean(maes):.2f}  ({filas[-1]['MAEs']})")

    tabla = pd.DataFrame(filas)
    base = tabla.loc[0, "MAE_medio"]
    ruido = max(2 * tabla["desv_semillas"].max(), 0.1)
    tabla["cambio"] = (tabla["MAE_medio"] - base).round(2)
    print(f"\nCambios respecto a A (umbral de ruido ~{ruido:.2f} €/MWh):")
    for _, f in tabla.iloc[1:].iterrows():
        veredicto = ("sin efecto claro" if abs(f["cambio"]) <= ruido
                     else "MEJORA" if f["cambio"] < 0 else "empeora")
        print(f"  {f['version']:<20} {f['cambio']:+.2f}  {veredicto}")

    av.SALIDA.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(av.SALIDA / "comparar_puntos.csv", index=False)
    print(f"\nGuardado en {av.SALIDA}")