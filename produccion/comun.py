"""
Piezas compartidas por los scripts de esta carpeta:
base de datos, variables del modelo y modelos.

Las variables tienen que ser IDÉNTICAS a las de src/procesamiento.py y
src/entrenar.py. cargar_historico.py lo comprueba contra data/features.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

RAIZ = Path(__file__).resolve().parent.parent
MADRID = "Europe/Madrid"
FECHA_AUTOCONSUMO = pd.Timestamp("2025-12-11", tz="UTC")

CALENDARIO = ["hora_local", "dia_semana", "mes", "es_finde", "incluye_autoconsumo"]
RETARDOS = ["precio_lag_24", "precio_lag_168", "precio_media_7d"]
METEO = ["temp_media", "viento_medio", "radiacion_media"]
PREVISIONES = ["demanda_prev", "eolica_prev", "solar_prev"]
GAS = ["gas_d2", "gas_media_7d"]
TODAS = CALENDARIO + RETARDOS + METEO + PREVISIONES + GAS
# Predicción a dos días: mismas columnas, pero con el tiempo y el gas de un día antes
SIN_REE = CALENDARIO + RETARDOS + METEO + GAS

PARAMS = {"subsample": 1.0, "n_estimators": 200, "min_child_weight": 10,
          "max_depth": 5, "learning_rate": 0.05, "colsample_bytree": 0.85}


# --- Base de datos -----------------------------------------------------------

def conectar():
    load_dotenv(RAIZ / ".env")
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        raise SystemExit("Falta SUPABASE_DB_URL (cadena 'Session pooler' de Supabase)")
    return psycopg.connect(url, connect_timeout=30)


def guardar(conn, tabla, df, clave, conservar=()):
    """
    Inserta o actualiza `df`. Un valor nulo nunca borra uno que ya existía.
    En las columnas de `conservar` manda el valor que ya estaba guardado.
    """
    if df.empty:
        return
    cols = list(df.columns)
    lista = ", ".join(cols)
    asignar = ", ".join(
        f"{c} = coalesce({tabla}.{c}, excluded.{c})" if c in conservar
        else f"{c} = coalesce(excluded.{c}, {tabla}.{c})"
        for c in cols if c != clave)
    datos = df.astype(object).where(df.notna(), None)
    with conn.cursor() as cur:
        cur.execute(f"create temp table _carga as select {lista} from public.{tabla} limit 0")
        with cur.copy(f"copy _carga ({lista}) from stdin") as copia:
            for fila in datos.itertuples(index=False, name=None):
                copia.write_row(fila)
        cur.execute(f"insert into public.{tabla} ({lista}) select {lista} from _carga "
                    f"on conflict ({clave}) do update set {asignar}")
        cur.execute("drop table _carga")


def leer(conn, consulta):
    with conn.cursor() as cur:
        cur.execute(consulta)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


# --- Días en hora de Madrid --------------------------------------------------

def limites_dia(dia):
    """(inicio, fin) en UTC del día local `dia`. Dura 23 o 25 h en los cambios de hora."""
    ini = pd.Timestamp(dia, tz=MADRID)
    fin = pd.Timestamp(dia + pd.Timedelta(days=1), tz=MADRID)
    return ini.tz_convert("UTC"), fin.tz_convert("UTC")


def horas_dia(dia):
    ini, fin = limites_dia(dia)
    return pd.date_range(ini, fin, freq="h", inclusive="left")


# --- Variables ---------------------------------------------------------------

def construir_features(datos, gas):
    """
    datos: hora_utc (con zona UTC), precio, previsiones y meteorología
    gas:   fecha_negociacion (date), precio
    """
    df = datos.copy()
    df["hora_utc"] = pd.to_datetime(df["hora_utc"], utc=True).astype("datetime64[us, UTC]")
    df = df.set_index("hora_utc").sort_index()
    # Todas las horas seguidas: así desplazar 24 filas es desplazar 24 horas
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", name="hora_utc"))
    df = df.astype(float)

    local = df.index.tz_convert(MADRID)
    df["hora_local"] = local.hour
    df["dia_semana"] = (local.dayofweek + 1) % 7 + 1      # 1 = domingo, como en Spark
    df["mes"] = local.month
    df["es_finde"] = (local.dayofweek >= 5).astype(int)
    df["incluye_autoconsumo"] = (df.index >= FECHA_AUTOCONSUMO).astype(int)

    df[PREVISIONES] = df[PREVISIONES].interpolate(limit=3)
    df["precio_lag_24"] = df["precio"].shift(24)
    df["precio_lag_168"] = df["precio"].shift(168)
    df["precio_media_7d"] = df["precio_lag_24"].rolling(168, min_periods=150).mean()

    # Gas: lo negociado el día T se usa para la luz del día T + 2
    g = pd.Series(gas["precio"].astype(float).values,
                  index=pd.to_datetime(gas["fecha_negociacion"])).sort_index()
    # se alarga 3 días para cubrir un retraso puntual de MIBGAS con el último valor
    g = g.reindex(pd.date_range(g.index.min(), g.index.max() + pd.Timedelta(days=3))).ffill()
    dia_gas = local.tz_localize(None).normalize() - pd.Timedelta(days=2)
    df["gas_d2"] = g.reindex(dia_gas).values
    df["gas_media_7d"] = g.rolling(7, min_periods=1).mean().reindex(dia_gas).values
    return df.reset_index()


def construir_features_dos_dias(datos, previsiones, gas, dia):
    """
    Variables para predecir `dia` en la tarde de dos días antes. Igual que
    construir_features, salvo que:
      - el tiempo es el que se preveía dos días antes (`previsiones`)
      - el gas es el que en la predicción normal corresponde al día anterior
      - las previsiones de REE de `dia` son las publicadas ahora
    """
    prev = previsiones.set_index("hora_utc")
    d = datos.set_index("hora_utc")
    d = d.reindex(d.index.union(horas_dia(dia)))
    objetivo = horas_dia(dia)
    d.loc[objetivo, PREVISIONES] = prev[PREVISIONES].reindex(objetivo).to_numpy(dtype=float)
    df = construir_features(d.rename_axis("hora_utc").reset_index(), gas)

    for c in METEO:
        df[c] = df["hora_utc"].map(prev[c].astype(float))
    fecha = df["hora_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()
    por_dia = df.groupby(fecha)[GAS].first()
    por_dia.index += pd.Timedelta(days=1)
    for c in GAS:
        df[c] = fecha.map(por_dia[c])
    return df


# --- Modelos -----------------------------------------------------------------

def crear_ridge(variables=TODAS):
    categoricas = ["hora_local", "dia_semana", "mes"]
    return Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("num", StandardScaler(), [c for c in variables if c not in categoricas]),
        ])),
        ("ridge", Ridge(alpha=1.0)),
    ])


def predecir_dia(features, dia, variables=TODAS):
    """Entrena con todo lo anterior a `dia` y predice sus horas con los 4 modelos."""
    ini, fin = limites_dia(dia)
    entreno = features[features["hora_utc"] < ini].dropna(subset=["precio"] + variables)
    x = features[(features["hora_utc"] >= ini) & (features["hora_utc"] < fin)].copy()

    # El día de 25 horas (octubre), el retardo de 24 h de la última hora cae en el
    # propio día que se predice y no se conoce: se usa el precio de 48 h antes
    if len(x) == 25:
        previo = features.set_index("hora_utc")["precio"]
        x.loc[x.index[-1], "precio_lag_24"] = previo[x["hora_utc"].iloc[-1] - pd.Timedelta(hours=48)]

    nulos = x[variables].isna().sum()
    if nulos.any():
        raise RuntimeError(f"Faltan variables para {dia}: {nulos[nulos > 0].to_dict()}")

    y = entreno["precio"] - entreno["precio_media_7d"]
    nivel = x["precio_media_7d"].values
    ridge = crear_ridge(variables).fit(entreno[variables], y).predict(x[variables]) + nivel
    xgb = XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=-1, **PARAMS)
    xgb = xgb.fit(entreno[variables], y).predict(x[variables]).astype(float) + nivel
    print(f"Entrenado con {len(entreno)} horas, hasta {entreno['hora_utc'].max():%d/%m/%Y %H:%M} UTC")

    ancho = pd.DataFrame({"hora_utc": x["hora_utc"].values,
                          "referencia": x["precio_lag_24"].values,
                          "ridge": ridge, "xgboost": xgb, "media": (ridge + xgb) / 2})
    ancho["hora_utc"] = pd.to_datetime(ancho["hora_utc"], utc=True)
    return ancho.melt("hora_utc", var_name="modelo", value_name="prediccion")
