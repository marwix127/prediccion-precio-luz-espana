"""
Pipeline de procesamiento con PySpark.

raw (JSON de ESIOS y Open-Meteo)
  -> clean    : una fila por hora UTC con precio, previsiones y meteorología
  -> features : clean + variables de calendario y retardos del precio

"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
import holidays
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
from pyspark.sql import SparkSession, functions as F, Window

#Configuración

RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "data" / "raw"
CLEAN = RAIZ / "data" / "clean" / "dataset"
FEATURES = RAIZ / "data" / "features" / "dataset"

INICIO = "2024-01-01 00:00:00"
FIN = "2026-12-17 23:00:00"


FECHA_AUTOCONSUMO = "2025-12-11 00:00:00"

spark = (
    SparkSession.builder
    .appName("tfm-precio-electricidad")
    .master("local[*]")
    .config("spark.sql.session.timeZone", "UTC")   
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")


#Lectura de ESIOS

def leer_esios(nombre, columna, zona=None):
    """Lee todos los meses de un indicador y devuelve (hora_utc, columna)."""
    ruta = str(RAW / "esios" / f"{nombre}_*.json")
    df = (
        spark.read.option("multiLine", True).json(ruta)
        .select(F.explode("indicator.values").alias("v"))
        .select("v.*")
    )

    zonas = [r["geo_name"] for r in df.select("geo_name").distinct().collect()]
    print(f"ESIOS {nombre}: zonas encontradas {zonas}")
    if zona:
        df = df.filter(F.col("geo_name") == zona)
    elif len(zonas) > 1:
        raise SystemExit(f"{nombre} trae varias zonas {zonas}: indica cuál usar con zona=...")

    return (
        df.withColumn("hora_utc", F.col("datetime_utc").cast("timestamp"))
        .groupBy("hora_utc")
        .agg(F.avg("value").alias(columna))
    )


#Lectura de Open-Meteo

def leer_openmeteo(grupo, variable, columna):
    """
    Lee las previsiones archivadas de un grupo y devuelve la media de sus puntos por hora.

    Para cada hora del día D se usa la previsión que ya existía al cerrar la
    subasta del mercado diario (12:00 del día D-1, hora de Madrid):
      - horas locales 0-12  -> previsión emitida 24 h antes (previous_day1)
      - horas locales 13-23 -> previsión emitida 48 h antes (previous_day2),
        porque la de 24 h antes se emitió después de la subasta
    """
    ruta = str(RAW / "openmeteo_prev" / f"{grupo}_[0-9][0-9][0-9][0-9].json")
    df = (
        spark.read.option("multiLine", True).json(ruta)   # una fila por punto
        .select(
            F.col("hourly.time").alias("t"),
            F.col(f"hourly.{variable}_previous_day1").alias("d1"),
            F.col(f"hourly.{variable}_previous_day2").alias("d2"),
        )
        .select(F.explode(F.arrays_zip("t", "d1", "d2")).alias("z"))
        .select(
            F.to_timestamp("z.t", "yyyy-MM-dd'T'HH:mm").alias("hora_utc"),
            F.col("z.d1").cast("double").alias("d1"),
            F.col("z.d2").cast("double").alias("d2"),
        )
    )
    hora_local = F.hour(F.from_utc_timestamp("hora_utc", "Europe/Madrid"))
    df = df.withColumn(
        "valor",
        # si falta la de 24 h, la de 48 h también es válida (es más antigua);
        # al revés no: la de 24 h no existía todavía para las horas de la tarde
        F.when(hora_local <= 12, F.coalesce("d1", "d2")).otherwise(F.col("d2")),
    )

    n_puntos = df.groupBy("hora_utc").count().agg(F.max("count")).first()[0]
    nulos = df.filter(F.col("valor").isNull()).count()
    print(f"Open-Meteo {grupo} (previsión): {n_puntos} puntos por hora, {nulos} valores nulos")

    return df.groupBy("hora_utc").agg(F.avg("valor").alias(columna))

def leer_openmeteo_por_punto(grupo, variable, prefijo):
    """
    Igual que leer_openmeteo(), pero sin hacer la media: devuelve una columna por
    punto (por ejemplo viento_p_lugo, viento_p_zaragoza...).

    Se lee con Python en vez de Spark porque la respuesta de Open-Meteo no trae el
    nombre del punto: se identifica por el orden, que es el de config/ciudades.json.
    Son pocos datos (unas 25.000 horas x 4 puntos), así que no hay problema de volumen.
    """
    with open(RAIZ / "config" / "ciudades.json", encoding="utf-8") as f:
        puntos = [p for p in json.load(f)["puntos"] if p["grupo"] == grupo]

    tablas = []
    for fichero in sorted((RAW / "openmeteo_prev").glob(f"{grupo}_[0-9][0-9][0-9][0-9].json")):
        with open(fichero, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = [data]
        for p, res in zip(puntos, data):
            h = res["hourly"]
            t = pd.to_datetime(h["time"], utc=True)
            d1 = pd.Series(h[f"{variable}_previous_day1"], dtype="float64")
            d2 = pd.Series(h[f"{variable}_previous_day2"], dtype="float64")
            # Misma regla que leer_openmeteo(): previsión que existía al cerrar la subasta
            hora_local = t.tz_convert("Europe/Madrid").hour
            valor = np.where(hora_local <= 12, d1.fillna(d2), d2)
            tablas.append(pd.DataFrame({
                "hora_utc": t.tz_localize(None),   # la sesión de Spark está en UTC
                "columna": f"{prefijo}_{p['id']}",
                "valor": valor,
            }))

    ancho = (pd.concat(tablas)
             .pivot_table(index="hora_utc", columns="columna", values="valor")
             .reset_index())
    columnas = [c for c in ancho.columns if c != "hora_utc"]
    print(f"Open-Meteo {grupo} por punto: {', '.join(columnas)}")

    df = spark.createDataFrame(ancho)
    # pandas guarda los huecos como NaN; en Spark los queremos como nulos
    for c in columnas:
        df = df.withColumn(c, F.when(F.isnan(c), None).otherwise(F.col(c)))
    return df
#Capa clean

def construir_clean():
   
    horas = spark.sql(f"""
        SELECT explode(sequence(
            to_timestamp('{INICIO}'), to_timestamp('{FIN}'), interval 1 hour
        )) AS hora_utc
    """)

    fuentes = [
        leer_esios("precio", "precio"),
        leer_esios("prevision_demanda", "demanda_prev"),
        leer_esios("prevision_eolica", "eolica_prev"),
        leer_esios("prevision_solar", "solar_prev"),
        leer_openmeteo("temperatura", "temperature_2m", "temp_media"),
        leer_openmeteo("viento", "wind_speed_100m", "viento_medio"),
        leer_openmeteo("solar", "shortwave_radiation", "radiacion_media"),
        leer_openmeteo_por_punto("viento", "wind_speed_100m", "viento_p"),
        leer_openmeteo_por_punto("solar", "shortwave_radiation", "rad_p"),
    ]
    

    df = horas
    for fuente in fuentes:
        df = df.join(fuente, on="hora_utc", how="left")
    return df.orderBy("hora_utc")


def controles_calidad(df):
    print("\n--- Controles de calidad ---")
    total = df.count()
    esperado = spark.sql(f"""
        SELECT size(sequence(to_timestamp('{INICIO}'), to_timestamp('{FIN}'),
                    interval 1 hour)) AS n
    """).first()["n"]
    print(f"Filas: {total} (esperado {esperado})")
    print(f"Horas duplicadas: {total - df.select('hora_utc').distinct().count()}")

    print("Nulos por columna:")
    nulos = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first()
    for c in df.columns:
        print(f"  {c:<16} {nulos[c]}")

    print(f"Precios <= 0: {df.filter(F.col('precio') <= 0).count()}")
    print(f"Viento negativo: {df.filter(F.col('viento_medio') < 0).count()}")
    print(f"Radiación negativa: {df.filter(F.col('radiacion_media') < 0).count()}")


#Capa features

def construir_features(df):
    # El consumo sigue la hora local, así que el calendario se calcula en hora de Madrid
    local = F.from_utc_timestamp("hora_utc", "Europe/Madrid")
    orden = Window.orderBy("hora_utc")

    df = (
        df.withColumn("hora_local", F.hour(local))
        .withColumn("dia_semana", F.dayofweek(local))   # 1 = domingo, 7 = sábado
        .withColumn("mes", F.month(local))
        .withColumn("es_finde", F.dayofweek(local).isin(1, 7).cast("int"))
        .withColumn(
            "incluye_autoconsumo",
            (F.col("hora_utc") >= F.to_timestamp(F.lit(FECHA_AUTOCONSUMO))).cast("int"),
        )
        # Precio de la misma hora el día anterior y la semana anterior
        .withColumn("precio_lag_24", F.lag("precio", 24).over(orden))
        .withColumn("precio_lag_168", F.lag("precio", 168).over(orden))
    )

    # Festivos nacionales (fecha en hora de Madrid)
    df = (
        df.withColumn("fecha_local", F.to_date(local))
        .join(F.broadcast(tabla_festivos()), on="fecha_local", how="left")
        .withColumn("es_festivo", F.col("nombre_festivo").isNotNull().cast("int"))
        .join(F.broadcast(tabla_gas()), on="fecha_local", how="left")
        .drop("fecha_local", "nombre_festivo")
    )
    return df

def tabla_festivos():
    """Festivos nacionales de España (fecha local) para todo el rango de datos."""
    anios = range(int(INICIO[:4]), int(FIN[:4]) + 1)
    festivos = holidays.Spain(years=anios)   # sin comunidad autónoma: solo los nacionales
    print(f"Festivos nacionales {anios.start}-{anios.stop - 1}: {len(festivos)}")
    return spark.createDataFrame(
        [(fecha, nombre) for fecha, nombre in sorted(festivos.items())],
        "fecha_local date, nombre_festivo string",
    )

def tabla_gas():
    """
    Precio del gas (MIBGAS, producto diario GDAES_D+1 del PVB, €/MWh) que se conoce
    para cada día de luz.

    Cada fila de los ficheros de MIBGAS tiene la fecha de negociación (Trading day)
    y la de entrega (First Day Delivery = negociación + 1). El precio negociado el
    día T se publica al cierre de T. La subasta de la luz del día D se cierra a las
    12:00 de D-1, así que el último precio conocido es el negociado en D-2.

    Devuelve (fecha_local, gas_d2, gas_media_7d):
      gas_d2       precio negociado en D-2
      gas_media_7d media de los precios negociados de D-8 a D-2

    Se lee con pandas porque los ficheros son pequeños y tienen una primera línea
    ("Fecha Emisión...") que no es parte de la tabla.
    """
    tablas = []
    for fichero in sorted((RAW / "mibgas").glob("MIBGAS_Data_*.csv")):
        t = pd.read_csv(fichero, sep=";", skiprows=1, dtype=str, encoding="utf-8-sig")
        t = t[t["Product"] == "GDAES_D+1"]
        tablas.append(pd.DataFrame({
            "fecha": pd.to_datetime(t["Trading day"], format="%d/%m/%Y").dt.date,
            "gas": pd.to_numeric(t.iloc[:, 6], errors="coerce"),   # MIBGAS Daily Price
        }))
    if not tablas:
        raise SystemExit("No hay ficheros en data/raw/mibgas/: ejecuta descargar_historico.py")
    gas = (pd.concat(tablas)
           .dropna()
           .drop_duplicates("fecha", keep="last")   # los ficheros anuales pueden solaparse
           .sort_values("fecha"))

    # Calendario completo: si falta algún día, se arrastra el último precio conocido
    dias = pd.date_range(gas["fecha"].min(), gas["fecha"].max(), freq="D").date
    gas = gas.set_index("fecha").reindex(dias)
    huecos = int(gas["gas"].isna().sum())
    gas = gas.ffill()
    gas["gas_media_7d"] = gas["gas"].rolling(7, min_periods=1).mean()
    print(f"MIBGAS: precios negociados del {dias[0]} al {dias[-1]} ({len(dias)} días, {huecos} sin dato rellenados con el anterior)")

    # El precio negociado el día T se usa para la luz del día T + 2
    salida = pd.DataFrame({
        "fecha_local": [d + pd.Timedelta(days=2) for d in gas.index],
        "gas_d2": gas["gas"].values,
        "gas_media_7d": gas["gas_media_7d"].values,
    })
    return spark.createDataFrame(salida, "fecha_local date, gas_d2 double, gas_media_7d double")
# Ejecución 

if __name__ == "__main__":
    clean = construir_clean().cache()
    controles_calidad(clean)
    clean.coalesce(1).write.mode("overwrite").parquet(str(CLEAN))
    print(f"\nGuardado clean en {CLEAN}")

    features = construir_features(clean)
    features.coalesce(1).write.mode("overwrite").parquet(str(FEATURES)) 
    print(f"Guardado features en {FEATURES}")

    features.orderBy(F.desc("hora_utc")).limit(5).orderBy("hora_utc").show(truncate=False)
    spark.stop()