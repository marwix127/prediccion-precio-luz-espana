"""
Carga inicial del histórico en Supabase. Se ejecuta UNA vez, en local.

Antes de subir nada comprueba que las variables de producción (pandas) son
iguales a las de data/features (Spark). Si no coinciden, se detiene.

Uso:
    python produccion/cargar_historico.py
"""

import numpy as np
import pandas as pd

import comun

COLUMNAS = ["precio", *comun.PREVISIONES, *comun.METEO]


def leer_parquet(capa):
    df = pd.read_parquet(comun.RAIZ / "data" / capa / "dataset")
    df["hora_utc"] = pd.to_datetime(df["hora_utc"], utc=True)
    return df.sort_values("hora_utc").reset_index(drop=True)


def leer_gas():
    tablas = []
    for f in sorted((comun.RAIZ / "data" / "raw" / "mibgas").glob("MIBGAS_Data_*.csv")):
        t = pd.read_csv(f, sep=";", skiprows=1, dtype=str, encoding="utf-8-sig")
        t = t[t["Product"] == "GDAES_D+1"]
        tablas.append(pd.DataFrame({
            "fecha_negociacion": pd.to_datetime(t["Trading day"], format="%d/%m/%Y").dt.date,
            "precio": pd.to_numeric(t.iloc[:, 6], errors="coerce")}))
    if not tablas:
        raise SystemExit("No hay ficheros en data/raw/mibgas/")
    return (pd.concat(tablas).dropna()
            .drop_duplicates("fecha_negociacion", keep="last")
            .sort_values("fecha_negociacion").reset_index(drop=True))


def comprobar(datos, gas):
    spark = leer_parquet("features").set_index("hora_utc")
    nuevo = comun.construir_features(datos, gas).set_index("hora_utc")
    # precio_media_7d y la interpolación las hace entrenar.py, no están en features
    cols = [c for c in comun.TODAS if c in spark.columns and c not in comun.PREVISIONES]
    if "gas_d2" not in cols:
        raise SystemExit("data/features no tiene gas: ejecuta antes src/procesamiento.py")
    comunes = spark.index.intersection(nuevo.index)
    print(f"Comparando {len(cols)} variables en {len(comunes)} horas con data/features...")
    malas = {}
    for c in cols:
        a = spark.loc[comunes, c].astype(float)
        b = nuevo.loc[comunes, c].astype(float)
        # solo donde Spark tiene dato (el gas de producción se alarga unos días)
        distintos = int((~np.isclose(a, b, atol=1e-6) & a.notna()).sum())
        if distintos:
            malas[c] = distintos
    if malas:
        raise SystemExit(f"NO coinciden, no se sube nada. Horas distintas: {malas}")
    print("Las variables coinciden.")


if __name__ == "__main__":
    datos = leer_parquet("clean")[["hora_utc", *COLUMNAS]]
    datos = datos.dropna(subset=COLUMNAS, how="all").reset_index(drop=True)
    gas = leer_gas()
    comprobar(datos, gas)
    with comun.conectar() as conn:
        # si la tarea diaria ya ha guardado previsiones, no se pisan
        comun.guardar(conn, "datos_horarios", datos, "hora_utc",
                      conservar=comun.PREVISIONES + comun.METEO)
        comun.guardar(conn, "gas_diario", gas, "fecha_negociacion")
        n = comun.leer(conn, "select count(*) n, min(hora_utc) ini, max(hora_utc) fin "
                             "from datos_horarios where precio is not null").iloc[0]
    print(f"Subido: {n['n']} horas con precio, del {n['ini']:%d/%m/%Y} al {n['fin']:%d/%m/%Y}; "
          f"{len(gas)} días de gas.")
