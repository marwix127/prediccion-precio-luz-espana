"""
Predicción del precio de mañana. La ejecuta GitHub Actions cada mañana.

  1. Descarga lo que falta desde la última hora guardada (ESIOS, MIBGAS, Open-Meteo).
  2. Guarda las previsiones de mañana TAL COMO ESTÁN AHORA y no las vuelve a tocar.
  3. Reentrena con todo el histórico y predice las horas de mañana.
  4. Guarda las predicciones y rellena el precio real de las anteriores.

Todo va en una transacción: si algo falla, no se guarda nada a medias.

Uso:
    python produccion/prediccion_diaria.py             # ejecución normal
    python produccion/prediccion_diaria.py --simular   # hace todo y al final lo deshace
"""

import argparse
import io
import json
import os
import time

import numpy as np
import pandas as pd
import requests

import comun

ESIOS = {600: "precio", 460: "demanda_prev", 541: "eolica_prev", 542: "solar_prev"}
METEO = {   # grupo de ciudades.json -> (variable de Open-Meteo, columna)
    "temperatura": ("temperature_2m", "temp_media"),
    "viento": ("wind_speed_100m", "viento_medio"),
    "solar": ("shortwave_radiation", "radiacion_media"),
}
OPENMETEO_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MIBGAS_URL = ("https://www.mibgas.es/index.php/es/file-access/"
              "MIBGAS_Data_{a}.csv?path=AGNO_{a}/XLS")


def pedir(url, params=None, headers=None, intentos=4):
    for i in range(1, intentos + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            print(f"  intento {i}/{intentos} fallido: {e}")
            if i == intentos:
                raise
            time.sleep(10 * i)


# --- Descargas ---------------------------------------------------------------

def bajar_esios(ini, fin):
    """Precio y previsiones de REE entre ini (incluido) y fin (excluido)."""
    token = os.getenv("ESIOS_API_KEY")
    if not token:
        raise SystemExit("Falta ESIOS_API_KEY")
    cab = {"Accept": "application/json; application/vnd.esios-api-v1+json", "x-api-key": token}
    series = {}
    for ind, col in ESIOS.items():
        trozos, a = [], ini
        while a < fin:                      # de 30 en 30 días, por si hay que recuperar mucho
            b = min(a + pd.Timedelta(days=30), fin)
            params = {"start_date": f"{a:%Y-%m-%dT%H:%M:%SZ}",
                      "end_date": f"{b - pd.Timedelta(seconds=1):%Y-%m-%dT%H:%M:%SZ}",
                      "time_trunc": "hour", "time_agg": "average"}
            if ind == 600:
                params["geo_ids[]"] = 3     # España
            trozos += pedir(f"https://api.esios.ree.es/indicators/{ind}",
                            params, cab).json()["indicator"]["values"]
            a = b
        t = pd.DataFrame(trozos, columns=["datetime_utc", "value", "geo_name"])
        if t["geo_name"].nunique() > 1:
            t = t[t["geo_name"] == "Península"]
        t["hora_utc"] = pd.to_datetime(t["datetime_utc"], utc=True)
        series[col] = t.groupby("hora_utc")["value"].mean()
    return pd.DataFrame(series)


def bajar_meteo(ini, fin, ini_objetivo, dias=(1, 2)):
    """
    Hasta hoy: la previsión que existía al cerrar cada subasta (misma regla que
    procesamiento.py). Para el día que se predice: la previsión más reciente.
    `dias` son los días de antelación para las horas 0-12 y 13-23.
    """
    with open(comun.RAIZ / "config" / "ciudades.json", encoding="utf-8") as f:
        puntos = json.load(f)["puntos"]
    series = {}
    for grupo, (var, col) in METEO.items():
        g = [p for p in puntos if p["grupo"] == grupo]
        data = pedir(OPENMETEO_URL, {
            "latitude": ",".join(str(p["latitud"]) for p in g),
            "longitude": ",".join(str(p["longitud"]) for p in g),
            "start_date": f"{ini:%Y-%m-%d}",
            "end_date": f"{fin - pd.Timedelta(hours=1):%Y-%m-%d}",
            "hourly": f"{var},{var}_previous_day{dias[0]},{var}_previous_day{dias[1]}",
            "timezone": "GMT"}).json()
        por_punto = []
        for res in data if isinstance(data, list) else [data]:
            h = pd.DataFrame(res["hourly"])
            h.index = pd.to_datetime(h.pop("time"), utc=True)
            h = h.astype(float)
            d1, d2 = (h[f"{var}_previous_day{n}"] for n in dias)
            pasado = d1.fillna(d2).where(h.index.tz_convert(comun.MADRID).hour <= 12, d2)
            por_punto.append(h[var].fillna(pasado).where(h.index >= ini_objetivo, pasado))
        if len(por_punto) != len(g):
            raise RuntimeError(f"Open-Meteo {grupo}: {len(por_punto)} puntos, esperados {len(g)}")
        tabla = pd.concat(por_punto, axis=1)
        series[col] = tabla.mean(axis=1)
    m = pd.DataFrame(series)
    return m[(m.index >= ini) & (m.index < fin)]


def bajar_gas(desde, hoy):
    """Precio diario del gas negociado desde `desde` hasta ayer."""
    tablas = []
    for a in sorted({desde.year, hoy.year}):
        try:
            texto = pedir(MIBGAS_URL.format(a=a)).content.decode("utf-8-sig")
        except requests.RequestException:
            # los primeros días de enero el fichero nuevo puede no existir todavía
            print(f"  MIBGAS {a}: no disponible")
            continue
        t = pd.read_csv(io.StringIO(texto), sep=";", skiprows=1, dtype=str)
        t = t[t["Product"] == "GDAES_D+1"]
        tablas.append(pd.DataFrame({
            "fecha_negociacion": pd.to_datetime(t["Trading day"], format="%d/%m/%Y").dt.date,
            "precio": pd.to_numeric(t.iloc[:, 6], errors="coerce")}))
    if not tablas:
        print("AVISO: MIBGAS no responde; se usará el último gas guardado")
        return pd.DataFrame(columns=["fecha_negociacion", "precio"])
    g = pd.concat(tablas).dropna().drop_duplicates("fecha_negociacion", keep="last")
    return g[(g["fecha_negociacion"] >= desde) & (g["fecha_negociacion"] < hoy)]


# --- Proceso diario ----------------------------------------------------------

def reloj():
    return pd.Timestamp.now(tz="UTC")


def ejecutar(conn):
    ahora = reloj()
    hoy = ahora.tz_convert(comun.MADRID).date()
    manana = hoy + pd.Timedelta(days=1)
    ini, fin = comun.limites_dia(manana)
    cierre = pd.Timestamp(f"{hoy} 12:00", tz=comun.MADRID)
    print(f"Ahora: {ahora.tz_convert(comun.MADRID):%d/%m/%Y %H:%M} | se predice el {manana:%d/%m/%Y}")

    ya = comun.leer(conn, f"select count(*) n from predicciones where hora_utc = '{ini}'")
    if ya["n"][0]:
        print("Ya hay predicción para ese día: no se hace nada.")
        return

    ultima = comun.leer(conn, "select max(hora_utc) m from datos_horarios "
                              "where precio is not null")["m"][0]
    if ultima is None or pd.isna(ultima):
        raise SystemExit("La base de datos está vacía: ejecuta antes cargar_historico.py")
    desde = (pd.Timestamp(ultima).tz_convert("UTC") - pd.Timedelta(days=3)).normalize()

    # 1. Descargar
    print(f"Descargando desde el {desde:%d/%m/%Y}...")
    datos = bajar_esios(desde, fin).join(bajar_meteo(desde, fin, ini), how="outer")
    datos.loc[datos.index >= ini, "precio"] = np.nan    # mañana aún no se conoce
    esperadas = comun.horas_dia(hoy)
    faltan = datos["precio"].reindex(esperadas).isna().sum()
    if faltan:
        raise RuntimeError(f"Faltan {faltan} horas del precio de hoy")
    for c in comun.PREVISIONES + comun.METEO:
        n = datos[c].reindex(comun.horas_dia(manana)).isna().sum()
        if n > (3 if c in comun.PREVISIONES else 0):
            raise RuntimeError(f"Faltan {n} horas de {c} para mañana")

    # 2. Guardar. Las previsiones ya guardadas no se pisan: son las que había al predecir
    datos["previsiones_emitidas_en"] = pd.Series(pd.NaT, index=datos.index, dtype="datetime64[us, UTC]")
    datos.loc[datos.index >= ini, "previsiones_emitidas_en"] = ahora.as_unit("us")
    datos = datos.rename_axis("hora_utc").reset_index()
    comun.guardar(conn, "datos_horarios", datos, "hora_utc",
                  conservar=comun.PREVISIONES + comun.METEO + ["previsiones_emitidas_en"])
    ultimo_gas = comun.leer(conn, "select max(fecha_negociacion) m from gas_diario")["m"][0]
    comun.guardar(conn, "gas_diario",
                  bajar_gas(ultimo_gas - pd.Timedelta(days=3), hoy), "fecha_negociacion")

    # 3. Entrenar y predecir con lo que hay en la base de datos
    gas = comun.leer(conn, "select fecha_negociacion, precio from gas_diario order by 1")
    if gas["fecha_negociacion"].max() < hoy - pd.Timedelta(days=1):
        print(f"AVISO: el último gas es del {gas['fecha_negociacion'].max()}; se arrastra ese valor")
    columnas = ", ".join(["hora_utc", "precio", *comun.PREVISIONES, *comun.METEO])
    historico = comun.leer(conn, f"select {columnas} from datos_horarios order by 1")
    pred = comun.predecir_dia(comun.construir_features(historico, gas), manana)

    # 4. Guardar predicciones y completar los precios reales
    emitida = reloj()
    valida = bool(emitida < cierre)
    with conn.cursor() as cur:
        cur.executemany(
            "insert into predicciones (hora_utc, modelo, prediccion, emitida_en, valida) "
            "values (%s, %s, %s, %s, %s) on conflict do nothing",
            [(r.hora_utc.to_pydatetime(), r.modelo, float(r.prediccion),
              emitida.to_pydatetime(), valida) for r in pred.itertuples()])
        cur.execute("update predicciones p set precio_real = d.precio from datos_horarios d "
                    "where d.hora_utc = p.hora_utc and d.precio is not null "
                    "and p.precio_real is distinct from d.precio")
    if not valida:
        print("AVISO: emitida después de las 12:00. Se guarda, pero no cuenta en las métricas.")

    media = pred[pred["modelo"] == "media"].copy()
    media["hora"] = media["hora_utc"].dt.tz_convert(comun.MADRID).dt.strftime("%H:%M")
    print(f"\nPredicción (media Ridge + XGBoost) para el {manana:%d/%m/%Y}, €/MWh:")
    print("  " + "  ".join(f"{r.hora} {r.prediccion:.1f}" for r in media.itertuples()))
    print(f"  Media del día: {media['prediccion'].mean():.1f}")
    resumen = comun.leer(conn, "select modelo, round(mae::numeric, 2) mae, dias "
                               "from resumen_modelos order by mae")
    if len(resumen):
        print("\nError acumulado en vivo (MAE, €/MWh):\n" + resumen.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simular", action="store_true", help="no guarda nada")
    args = p.parse_args()
    with comun.conectar() as conn:
        ejecutar(conn)
        if args.simular:
            conn.rollback()
            print("\nSimulación: no se ha guardado nada.")
