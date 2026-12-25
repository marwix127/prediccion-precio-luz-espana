"""
Predicción del precio de PASADO MAÑANA. La ejecuta GitHub Actions cada tarde,
cuando ya se ha publicado el precio de mañana.

  1. Completa el precio de mañana y el gas.
  2. Guarda las previsiones de pasado mañana TAL COMO ESTÁN AHORA.
  3. Reentrena y predice las horas de pasado mañana, sin y con las previsiones de REE.
  4. Guarda las predicciones y rellena el precio real de las anteriores.

La primera vez descarga también las previsiones del tiempo archivadas desde 2024.
Todo va en una transacción: si algo falla, no se guarda nada a medias.

Uso:
    python produccion/prediccion_dos_dias.py             # ejecución normal
    python produccion/prediccion_dos_dias.py --simular   # hace todo y al final lo deshace
"""

import argparse

import pandas as pd

import comun
import prediccion_diaria as diaria

INICIO_ARCHIVO = pd.Timestamp("2024-01-01", tz="UTC")


def actualizar_precios(conn, hoy, manana):
    """Guarda el precio publicado hasta mañana, incluido. Solo el precio: las
    previsiones las guarda la tarea de la mañana y aquí no se tocan."""
    ultima = comun.leer(conn, "select max(hora_utc) m from datos_horarios "
                              "where precio is not null")["m"][0]
    if ultima is None or pd.isna(ultima):
        raise SystemExit("La base de datos está vacía: ejecuta antes cargar_historico.py")
    desde = (pd.Timestamp(ultima).tz_convert("UTC") - pd.Timedelta(days=3)).normalize()
    esios = diaria.bajar_esios(desde, comun.limites_dia(manana + pd.Timedelta(days=1))[1])

    faltan = esios["precio"].reindex(comun.horas_dia(manana)).isna().sum()
    if faltan:
        raise RuntimeError(f"Aún faltan {faltan} horas del precio de mañana ({manana:%d/%m/%Y})")
    precio = esios.loc[esios.index < comun.limites_dia(manana)[1], ["precio"]].dropna()
    comun.guardar(conn, "datos_horarios",
                  precio.rename_axis("hora_utc").reset_index(), "hora_utc")

    ultimo_gas = comun.leer(conn, "select max(fecha_negociacion) m from gas_diario")["m"][0]
    if ultimo_gas < hoy - pd.Timedelta(days=1):
        comun.guardar(conn, "gas_diario",
                      diaria.bajar_gas(ultimo_gas - pd.Timedelta(days=3), hoy), "fecha_negociacion")
    return esios


def actualizar_previsiones(conn, esios, dia, ahora):
    """Guarda lo que se prevé hoy para `dia`. Devuelve si están las previsiones de REE."""
    ini, fin = comun.limites_dia(dia)
    ultima = comun.leer(conn, "select max(hora_utc) m from previsiones_dos_dias")["m"][0]
    if ultima is None or pd.isna(ultima):
        desde = INICIO_ARCHIVO
        print("Primera vez: descargando las previsiones del tiempo archivadas...")
    else:
        desde = (pd.Timestamp(ultima).tz_convert("UTC") - pd.Timedelta(days=3)).normalize()

    trozos, a = [], desde
    while a < fin:                                      # de año en año
        b = min(pd.Timestamp(f"{a.year + 1}-01-01", tz="UTC"), fin)
        trozos.append(diaria.bajar_meteo(a, b, ini, dias=(2, 3)))
        a = b
    prev = pd.concat(trozos).dropna()
    horas = comun.horas_dia(dia)
    faltan = len(horas) - prev.index.isin(horas).sum()
    if faltan:
        raise RuntimeError(f"Faltan {faltan} horas de la previsión del tiempo")

    ree = esios[comun.PREVISIONES].reindex(horas)
    hay_ree = bool((ree.isna().sum() <= 3).all())
    prev = prev.join(ree)
    prev["emitidas_en"] = pd.Series(pd.NaT, index=prev.index, dtype="datetime64[us, UTC]")
    prev.loc[prev.index >= ini, "emitidas_en"] = ahora.as_unit("us")
    comun.guardar(conn, "previsiones_dos_dias", prev.rename_axis("hora_utc").reset_index(),
                  "hora_utc", conservar=[*comun.METEO, *comun.PREVISIONES, "emitidas_en"])
    return hay_ree


def ejecutar(conn):
    ahora = diaria.reloj()
    hoy = ahora.tz_convert(comun.MADRID).date()
    manana, dia = hoy + pd.Timedelta(days=1), hoy + pd.Timedelta(days=2)
    print(f"Ahora: {ahora.tz_convert(comun.MADRID):%d/%m/%Y %H:%M} | se predice el {dia:%d/%m/%Y}")

    ya = comun.leer(conn, "select count(*) n from predicciones_dos_dias "
                          f"where hora_utc = '{comun.limites_dia(dia)[0]}'")
    if ya["n"][0]:
        print("Ya hay predicción para ese día: no se hace nada.")
        return

    # 1 y 2. Descargar y guardar
    esios = actualizar_precios(conn, hoy, manana)
    hay_ree = actualizar_previsiones(conn, esios, dia, ahora)

    # 3. Entrenar y predecir con lo que hay en la base de datos
    columnas = ", ".join(["hora_utc", "precio", *comun.PREVISIONES, *comun.METEO])
    limite = comun.limites_dia(manana)[1]
    datos = comun.leer(conn, f"select {columnas} from datos_horarios "
                             f"where hora_utc < '{limite}' order by 1")
    previsiones = comun.leer(conn, "select * from previsiones_dos_dias order by 1")
    gas = comun.leer(conn, "select fecha_negociacion, precio from gas_diario order by 1")
    features = comun.construir_features_dos_dias(datos, previsiones, gas, dia)

    pred = comun.predecir_dia(features, dia, comun.SIN_REE)
    pred = pred[pred["modelo"].isin(["referencia", "media"])].replace({"modelo": {"media": "sin_ree"}})
    if hay_ree:
        con = comun.predecir_dia(features, dia, comun.TODAS)
        con = con[con["modelo"] == "media"].assign(modelo="con_ree")
        pred = pd.concat([pred, con])
    else:
        print("AVISO: REE aún no ha publicado sus previsiones; solo se guarda la versión sin ellas")

    # 4. Guardar predicciones y completar los precios reales de las dos tablas
    emitida = diaria.reloj().to_pydatetime()
    with conn.cursor() as cur:
        cur.executemany(
            "insert into predicciones_dos_dias (hora_utc, modelo, prediccion, emitida_en) "
            "values (%s, %s, %s, %s) on conflict do nothing",
            [(r.hora_utc.to_pydatetime(), r.modelo, float(r.prediccion), emitida)
             for r in pred.itertuples()])
        for tabla in ("predicciones", "predicciones_dos_dias"):
            cur.execute(f"update {tabla} p set precio_real = d.precio from datos_horarios d "
                        "where d.hora_utc = p.hora_utc and d.precio is not null "
                        "and p.precio_real is distinct from d.precio")

    ancho = pred.pivot(index="hora_utc", columns="modelo", values="prediccion")
    ancho.index = ancho.index.tz_convert(comun.MADRID).strftime("%H:%M")
    print(f"\nPredicción para el {dia:%d/%m/%Y}, €/MWh:\n{ancho.round(1).to_string()}")
    print(f"\nMedia del día: {ancho['sin_ree'].mean():.1f}")
    resumen = comun.leer(conn, "select modelo, round(mae::numeric, 2) mae, dias "
                               "from resumen_dos_dias order by mae")
    if len(resumen):
        print("\nError acumulado en vivo a dos días (MAE, €/MWh):\n" + resumen.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--simular", action="store_true", help="no guarda nada")
    args = p.parse_args()
    with comun.conectar() as conn:
        ejecutar(conn)
        if args.simular:
            conn.rollback()
            print("\nSimulación: no se ha guardado nada.")
