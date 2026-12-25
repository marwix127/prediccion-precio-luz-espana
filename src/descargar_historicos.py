"""
Descarga de datos históricos a data/raw/ (respuestas JSON tal cual).

- ESIOS: precio (600) y previsiones de REE (460, 541, 542), mes a mes.
- Open-Meteo: PREVISIONES meteorológicas archivadas (Previous Runs API), año a año.
  Para cada hora se guardan dos versiones:
    *_previous_day1: previsión emitida 24 h antes de esa hora
    *_previous_day2: previsión emitida 48 h antes de esa hora
  En el procesamiento se elige, para cada hora, la que ya existía cuando se
  cierra la subasta del mercado diario (12:00 del día anterior).

Si un fichero ya existe no se vuelve a descargar, salvo el del periodo que
contiene la fecha FIN (puede estar incompleto y se refresca en cada ejecución).
"""

import calendar
import json
import os
import time
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv

# Configuración

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"

INICIO = date(2024, 1, 1)
FIN = date(2026, 12, 17)

load_dotenv(RAIZ / ".env")
ESIOS_TOKEN = os.getenv("ESIOS_API_KEY")

ESIOS_HEADERS = {
    "Accept": "application/json; application/vnd.esios-api-v1+json",
    "Content-Type": "application/json",
    "x-api-key": ESIOS_TOKEN,
}

ESIOS_INDICADORES = {
    600: ("precio", 3),
    460: ("prevision_demanda", None),
    541: ("prevision_eolica", None),
    542: ("prevision_solar", None),
}

# grupo de config/ciudades.json -> variable horaria de Open-Meteo
OPENMETEO_VARIABLES = {
    "temperatura": "temperature_2m",
    "viento": "wind_speed_100m",
    "solar": "shortwave_radiation",
}
OPENMETEO_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPENMETEO_CARPETA = RAW / "openmeteo_prev"   # la carpeta antigua (tiempo real) no se toca
HORIZONTES = ["previous_day1", "previous_day2"]

MIBGAS_URL = ("https://www.mibgas.es/index.php/es/file-access/"
              "MIBGAS_Data_{a}.csv?path=AGNO_{a}/XLS")

PAUSA = 1.0
REINTENTOS = 3


# Utilidades

def pedir(url, params, headers=None):
    """GET con reintentos. Devuelve el JSON o lanza el último error."""
    for intento in range(1, REINTENTOS + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"    intento {intento} fallido: {e}")
            if intento == REINTENTOS:
                raise
            time.sleep(5 * intento)


def guardar(data, fichero):
    fichero.parent.mkdir(parents=True, exist_ok=True)
    with open(fichero, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def meses(inicio, fin):
    """Genera (año, mes) de inicio a fin"""
    a, m = inicio.year, inicio.month
    while (a, m) <= (fin.year, fin.month):
        yield a, m
        a, m = (a + 1, 1) if m == 12 else (a, m + 1)


def hay_que_descargar(fichero, fin_periodo):
    """Descarga si no existe o si el periodo llega hasta FIN (puede estar incompleto)."""
    return not fichero.exists() or fin_periodo >= FIN


# ESIOS

def descargar_esios():
    if not ESIOS_TOKEN:
        raise SystemExit("Falta ESIOS_API_KEY en el fichero .env")

    for id_ind, (nombre, geo) in ESIOS_INDICADORES.items():
        print(f"\nESIOS {id_ind} ({nombre})")
        for a, m in meses(INICIO, FIN):
            fin_mes = min(FIN, date(a, m, calendar.monthrange(a, m)[1]))
            fichero = RAW / "esios" / f"{nombre}_{a}-{m:02d}.json"
            if not hay_que_descargar(fichero, fin_mes):
                continue

            params = {
                "start_date": f"{a}-{m:02d}-01T00:00:00Z",
                "end_date": f"{fin_mes.isoformat()}T23:59:59Z",
                "time_trunc": "hour",
                "time_agg": "average",
            }
            if geo is not None:
                params["geo_ids[]"] = geo

            data = pedir(f"https://api.esios.ree.es/indicators/{id_ind}",
                         params, ESIOS_HEADERS)
            guardar(data, fichero)

            n = len(data["indicator"]["values"])
            esperado = fin_mes.day * 24
            aviso = "" if n == esperado else f"  <-- esperado {esperado}"
            print(f"  {a}-{m:02d}: {n} valores{aviso}")
            time.sleep(PAUSA)

def descargar_mibgas():
    """
    Ficheros anuales de MIBGAS (CSV). Se guardan tal cual en data/raw/mibgas/.
    El del año que contiene FIN se vuelve a descargar siempre: MIBGAS lo actualiza a diario.
    Se baja también el año anterior a INICIO, para tener la media de 7 días del gas
    desde el primer día.
    """
    print("\nMIBGAS")
    for a in range(INICIO.year - 1, FIN.year + 1):
        fichero = RAW / "mibgas" / f"MIBGAS_Data_{a}.csv"
        if not hay_que_descargar(fichero, date(a, 12, 31)):
            continue
        for intento in range(1, REINTENTOS + 1):
            try:
                r = requests.get(MIBGAS_URL.format(a=a), timeout=60)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(f"    intento {intento} fallido: {e}")
                if intento == REINTENTOS:
                    raise
                time.sleep(5 * intento)
        fichero.parent.mkdir(parents=True, exist_ok=True)
        fichero.write_bytes(r.content)   # se guarda tal cual, sin tocar
        n = sum(1 for linea in r.text.splitlines() if ";GDAES_D+1;" in linea)
        print(f"  {a}: {n} días de producto diario (GDAES_D+1)")
        time.sleep(PAUSA)
# Open-Meteo (previsiones archivadas)

def descargar_openmeteo():
    with open(RAIZ / "config" / "ciudades.json", encoding="utf-8") as f:
        puntos = json.load(f)["puntos"]

    for grupo, variable in OPENMETEO_VARIABLES.items():
        del_grupo = [p for p in puntos if p["grupo"] == grupo]
        columnas = [f"{variable}_{h}" for h in HORIZONTES]
        print(f"\nOpen-Meteo {grupo} ({', '.join(columnas)}): {len(del_grupo)} puntos")

        for a in range(INICIO.year, FIN.year + 1):
            inicio = max(INICIO, date(a, 1, 1))
            fin = min(FIN, date(a, 12, 31))
            fichero = OPENMETEO_CARPETA / f"{grupo}_{a}.json"
            if not hay_que_descargar(fichero, fin):
                continue

            params = {
                "latitude": ",".join(str(p["latitud"]) for p in del_grupo),
                "longitude": ",".join(str(p["longitud"]) for p in del_grupo),
                "start_date": inicio.isoformat(),
                "end_date": fin.isoformat(),
                "hourly": ",".join(columnas),
                "timezone": "GMT",
            }
            data = pedir(OPENMETEO_URL, params)
            if isinstance(data, dict):
                data = [data]
            guardar(data, fichero)

            esperado = ((fin - inicio).days + 1) * 24
            for p, res in zip(del_grupo, data):
                n = len(res["hourly"]["time"])
                nulos = ", ".join(
                    f"{c.rsplit('_', 1)[-1]}: {sum(v is None for v in res['hourly'][c])} nulos"
                    for c in columnas
                )
                aviso = "" if n == esperado else f"  <-- esperado {esperado}"
                print(f"  {a} {p['id']}: {n} valores ({nulos}){aviso}")
            time.sleep(PAUSA)


if __name__ == "__main__":
    descargar_esios()
    descargar_openmeteo()
    descargar_mibgas()
    print("\nDescarga terminada.")