"""
¿Se puede predecir PASADO MAÑANA con un error razonable?

La predicción actual sale por la mañana y el precio oficial se publica unas horas
después. Esta prueba simula otra: por la tarde del día D-2, cuando ya se conoce el
precio de D-1, predecir el día D.

Lo que cambia respecto al modelo actual:
  - Tiempo: previsión emitida un día antes. Horas locales 0-12 -> previous_day2;
    horas 13-23 -> previous_day3 (ahora son day1 y day2).
  - Gas: precio negociado en D-3 (ahora D-2).
  - Previsiones de REE: no está claro que existan con dos días de antelación, así
    que se prueba con y sin ellas.
Los precios anteriores son los mismos, porque por la tarde ya se conoce D-1.

Compara, con reentreno diario y los mismos 12 meses de prueba:
  - actual           el modelo de producción, para comparar
  - dos_dias         tiempo y gas de dos días antes, SIN previsiones de REE
  - dos_dias_ree     lo mismo CON previsiones de REE. Es optimista: usa la última
                     versión publicada, no la que habría dos días antes

Al empezar pregunta a ESIOS si las previsiones de pasado mañana ya están publicadas.
Para que esa respuesta sirva, ejecútalo por la tarde, después de las 14:00.

Reutiliza funciones de entrenar.py (misma carpeta). Tarda varios minutos.
Resultados en data/results/dos_dias/.

Uso:
    python src/probar_dos_dias.py
"""

import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import entrenar as base

MADRID = "Europe/Madrid"
METEO_CRUDO = base.RAIZ / "data" / "raw" / "openmeteo_dos_dias"
RESULTADOS = base.RAIZ / "data" / "results" / "dos_dias"
URL_METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Mismo periodo y misma frecuencia que el resultado de referencia (MAE 14,40)
base.INICIO_PRUEBA = pd.Timestamp("2025-11-01", tz="UTC")
base.FIN_PRUEBA = pd.Timestamp("2026-11-01", tz="UTC")
base.FRECUENCIA = "diaria"

# grupo de config/ciudades.json -> (variable de Open-Meteo, columna del modelo)
GRUPOS = {
    "temperatura": ("temperature_2m", "temp_media"),
    "viento": ("wind_speed_100m", "viento_medio"),
    "solar": ("shortwave_radiation", "radiacion_media"),
}
INDICADORES_REE = {460: "demanda", 541: "eólica", 542: "solar"}

COMUNES = base.CALENDARIO + base.RETARDOS
METEO_2D = [f"{c}_2d" for c in base.METEO]
GAS_2D = ["gas_d3", "gas_media_7d_2d"]
VARIANTES = {
    "actual": COMUNES + base.METEO + base.PREVISIONES + base.GAS,
    "dos_dias": COMUNES + METEO_2D + GAS_2D,
    "dos_dias_ree": COMUNES + METEO_2D + base.PREVISIONES + GAS_2D,
}


# --- ¿Publica REE las previsiones con dos días de antelación? -----------------

def comprobar_ree():
    load_dotenv(base.RAIZ / ".env")
    clave = os.getenv("ESIOS_API_KEY")
    ahora = pd.Timestamp.now(tz=MADRID)
    dia = (ahora.normalize() + pd.DateOffset(days=2))
    print(f"Previsiones de REE para {dia:%d/%m/%Y}, consultadas el {ahora:%d/%m %H:%M}")
    if not clave:
        print("  Falta ESIOS_API_KEY en .env: no se puede comprobar")
        return
    cabeceras = {"Accept": "application/json; application/vnd.esios-api-v1+json",
                 "x-api-key": clave}
    for indicador, nombre in INDICADORES_REE.items():
        try:
            r = requests.get(
                f"https://api.esios.ree.es/indicators/{indicador}", headers=cabeceras, timeout=60,
                params={"start_date": dia.isoformat(),
                        "end_date": (dia + pd.DateOffset(days=1) - pd.Timedelta(minutes=1)).isoformat(),
                        "time_trunc": "hour", "time_agg": "average"})
            r.raise_for_status()
            horas = {v["datetime_utc"] for v in r.json()["indicator"]["values"]
                     if v["value"] is not None}
            print(f"  {nombre:<8} {len(horas):>2} horas publicadas")
        except (requests.RequestException, KeyError, ValueError) as e:
            print(f"  {nombre:<8} no se ha podido consultar ({type(e).__name__})")


# --- Datos --------------------------------------------------------------------

def descargar_meteo():
    with open(base.RAIZ / "config" / "ciudades.json", encoding="utf-8") as f:
        puntos = json.load(f)["puntos"]
    METEO_CRUDO.mkdir(parents=True, exist_ok=True)
    fin = base.FIN_PRUEBA.date()
    for grupo, (variable, _) in GRUPOS.items():
        suyos = [p for p in puntos if p["grupo"] == grupo]
        for anio in range(2024, fin.year + 1):
            fichero = METEO_CRUDO / f"{grupo}_{anio}.json"
            if fichero.exists():
                continue
            print(f"  descargando {grupo} {anio}...")
            params = {
                "latitude": ",".join(str(p["latitud"]) for p in suyos),
                "longitude": ",".join(str(p["longitud"]) for p in suyos),
                "start_date": f"{anio}-01-01",
                "end_date": min(f"{anio}-12-31", fin.isoformat()),
                "hourly": f"{variable}_previous_day2,{variable}_previous_day3",
                "timezone": "GMT",
            }
            for intento in range(1, 4):
                try:
                    r = requests.get(URL_METEO, params=params, timeout=120)
                    r.raise_for_status()
                    break
                except requests.RequestException as e:
                    print(f"    intento {intento} fallido: {e}")
                    if intento == 3:
                        raise
                    time.sleep(10 * intento)
            datos = r.json()
            datos = datos if isinstance(datos, list) else [datos]
            fichero.write_text(json.dumps(datos), encoding="utf-8")
            time.sleep(1)


def leer_meteo():
    """Media de los puntos de cada grupo, con la previsión disponible en D-2."""
    columnas = []
    for grupo, (variable, columna) in GRUPOS.items():
        partes = []
        for fichero in sorted(METEO_CRUDO.glob(f"{grupo}_*.json")):
            for punto in json.loads(fichero.read_text(encoding="utf-8")):
                h = punto["hourly"]
                partes.append(pd.DataFrame({
                    "hora_utc": pd.to_datetime(h["time"], utc=True),
                    "d2": pd.to_numeric(pd.Series(h[f"{variable}_previous_day2"]), errors="coerce"),
                    "d3": pd.to_numeric(pd.Series(h[f"{variable}_previous_day3"]), errors="coerce"),
                }))
        media = pd.concat(partes).groupby("hora_utc")[["d2", "d3"]].mean()
        manana = media.index.tz_convert(MADRID).hour <= 12
        columnas.append(media["d2"].where(manana, media["d3"]).rename(f"{columna}_2d"))
    return pd.concat(columnas, axis=1).reset_index()


def anadir_gas(df):
    """El gas que se conoce para D en la tarde de D-2 es el que ahora se usa para D-1."""
    dia = df["hora_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()
    por_dia = df.groupby(dia)[base.GAS].first()
    por_dia.index = por_dia.index + pd.Timedelta(days=1)
    for origen, destino in zip(base.GAS, GAS_2D):
        df[destino] = dia.map(por_dia[origen])
    return df


def cargar():
    df = base.cargar_datos()
    df["hora_utc"] = df["hora_utc"].astype("datetime64[ns, UTC]")
    meteo = leer_meteo()
    meteo["hora_utc"] = meteo["hora_utc"].astype("datetime64[ns, UTC]")
    df = anadir_gas(df.merge(meteo, on="hora_utc", how="left"))
    antes = len(df)
    # Las tres variantes se comparan con exactamente las mismas horas
    df = df.dropna(subset=METEO_2D + GAS_2D).reset_index(drop=True)
    print(f"Horas con datos para las tres variantes: {len(df)} de {antes} "
          f"(desde {df['hora_utc'].min():%d/%m/%Y})")
    return df


# --- Modelos ------------------------------------------------------------------

def predecir(entreno, prueba, variables):
    """Media de Ridge y XGBoost, igual que en producción."""
    y = entreno[base.OBJETIVO] - entreno["precio_media_7d"]
    categoricas = ["hora_local", "dia_semana", "mes"]
    ridge = make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("num", StandardScaler(), [c for c in variables if c not in categoricas]),
        ]), Ridge(alpha=1.0))
    xgb = XGBRegressor(objective="reg:squarederror", random_state=base.SEMILLA,
                       n_jobs=-1, **base.PARAMS)
    ridge.fit(entreno[variables], y)
    xgb.fit(entreno[variables], y)
    desviacion = (ridge.predict(prueba[variables]) + xgb.predict(prueba[variables])) / 2
    return desviacion + prueba["precio_media_7d"].to_numpy()


if __name__ == "__main__":
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    comprobar_ree()

    print("\nPrevisiones del tiempo con dos y tres días de antelación")
    descargar_meteo()
    df = cargar()

    print("\nPrueba con reentreno diario")
    bloques, mes_actual = [], None
    for inicio, fin in base.periodos_prueba():
        entreno = df[df["hora_utc"] < inicio]
        prueba = df[(df["hora_utc"] >= inicio) & (df["hora_utc"] < fin)]
        if prueba.empty:
            continue
        mes = f"{inicio.tz_convert(MADRID):%m/%Y}"
        if mes != mes_actual:
            mes_actual = mes
            print(f"  {mes}...", flush=True)
        salida = prueba[["hora_utc", base.OBJETIVO]].copy()
        salida["referencia"] = prueba["precio_lag_24"]
        for nombre, variables in VARIANTES.items():
            salida[nombre] = predecir(entreno, prueba, variables)
        bloques.append(salida)

    pred = pd.concat(bloques, ignore_index=True)
    real = pred[base.OBJETIVO]
    columnas = ["referencia", *VARIANTES]
    mes = pred["hora_utc"].dt.strftime("%Y-%m").rename("mes")
    por_mes = pd.DataFrame({c: (pred[c] - real).abs().groupby(mes).mean() for c in columnas})
    por_mes = por_mes[real.groupby(mes).size() > 24]   # quita la hora suelta del cambio de mes

    filas = []
    for c in columnas:
        mae, rmse, sesgo = base.metricas(real, pred[c])
        filas.append({"variante": c, "MAE": mae, "RMSE": rmse, "sesgo": sesgo})
    tabla = pd.DataFrame(filas)
    ref = tabla["MAE"].iloc[0]
    tabla["mejora_%"] = ((1 - tabla["MAE"] / ref) * 100).round(1)
    tabla["meses_ganados"] = [int((por_mes[c] < por_mes["referencia"]).sum()) for c in columnas]

    tabla.to_csv(RESULTADOS / "metricas.csv", index=False)
    por_mes.round(2).to_csv(RESULTADOS / "metricas_por_mes.csv")
    pred.to_parquet(RESULTADOS / "predicciones.parquet", index=False)

    pd.set_option("display.width", 200)
    print(f"\n--- Resultados ({len(pred)} horas, €/MWh) ---\n")
    print(tabla.to_string(index=False))
    print(f"\nmeses_ganados: de {len(por_mes)}, frente a la referencia")
    print("\n--- MAE por mes ---\n")
    print(por_mes.round(1).to_string())
    print(f"\nGuardado en {RESULTADOS}")
