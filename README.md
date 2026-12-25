# Predicción del precio de la luz en España

[![Predicción diaria](https://github.com/marwix127/Proyecto-IA-BigData/actions/workflows/prediccion-diaria.yml/badge.svg)](https://github.com/marwix127/Proyecto-IA-BigData/actions/workflows/prediccion-diaria.yml)

Cada mañana, este proyecto predice el precio de la electricidad de las 24 horas del día siguiente en la España peninsular. Lo hace antes de que cierre la subasta que fija ese precio, y después mide cuánto se ha equivocado. Por la tarde, cuando ese precio ya es público, adelanta una estimación para pasado mañana.

**[Ver la predicción](https://prediccion-electricidad.vercel.app/)**

Nació como proyecto final del curso de especialización en IA y Big Data de Ilerna. Después mejoré el modelo y lo automaticé para que funcione solo.

## Resultados

En 12 meses de prueba, la predicción se equivoca de media en **14,40 €/MWh, un 29 % menos** que suponer que mañana se repetirá el precio de hoy. Esa suposición es la referencia a batir.

| Modelo | MAE, nov 2025 – oct 2026 | RMSE | MAE, nov – 17 dic 2026 | RMSE |
|---|---:|---:|---:|---:|
| Referencia: repetir el precio de ayer | 20,36 | 31,63 | 36,62 | 57,04 |
| Ridge | 16,95 | 22,38 | 27,12 | 37,08 |
| XGBoost | **13,67** | **18,91** | 28,18 | 37,32 |
| **Media de los dos (en producción)** | 14,40 | 19,39 | **25,52** | **34,95** |

*Errores en €/MWh. El MAE es el error medio y el RMSE penaliza más los fallos grandes. Los modelos se reentrenan cada día.*

![Error medio por mes de la predicción y de la referencia](docs/error-por-mes.png)

XGBoost gana en el primer periodo, pero la media aguanta mejor cuando los precios se disparan, como en noviembre de 2026. Por eso es la que está en producción. En el gráfico, diciembre de 2026 llega hasta el día 17.

### Con dos días de antelación

El precio oficial de mañana se publica hacia las 13:00, así que por la tarde la predicción ya no aporta nada a quien consulta la web. Por eso hay una segunda, para pasado mañana. En los mismos 12 meses:

| Predicción | MAE | RMSE | Frente a la referencia |
|---|---:|---:|---:|
| Con un día de antelación | 14,39 | 19,43 | −29 % |
| **Con dos días (publicada)** | **16,83** | **23,04** | **−17 %** |
| Con dos días y previsiones de Red Eléctrica | 14,52 | 19,61 | −29 % |

La última fila es optimista: usa la versión final de esas previsiones, no la que hay dos días antes. Por eso publico la versión sin ellas y guardo la otra en paralelo, para compararlas con datos reales.

### Hasta dónde fiarse de estas cifras

- **El error en vivo puede ser mayor.** Las pruebas usan la última versión publicada de las previsiones de Red Eléctrica, que puede ser más precisa que la disponible antes de la subasta.
- **Elegí la media después de ver el segundo periodo**, así que ese periodo ya no sirve como prueba independiente.
- **No siempre gana.** En febrero de 2026, repetir el precio de ayer funcionó mejor (11,4 frente a 14,0).

La prueba válida es la que se hace en directo: cada predicción se guarda antes de la subasta, no se modifica después y [su error se publica en la web](https://prediccion-electricidad.vercel.app/).

## Cómo funciona

```mermaid
flowchart LR
    A["Red Eléctrica<br>precio y previsiones"] --> D
    B["MIBGAS<br>precio del gas"] --> D
    C["Open-Meteo<br>previsión del tiempo"] --> D
    D["GitHub Actions<br>reentrena y predice"] <--> E[("Supabase<br>PostgreSQL")]
    E --> F["Web en Vercel<br>React"]
```

1. A las 9:17, GitHub Actions descarga los datos nuevos. Hay un segundo intento a las 10:23 por si el primero falla.
2. Guarda las previsiones tal como están en ese momento.
3. Reentrena los dos modelos con todo el histórico y predice las horas del día siguiente.
4. Guarda la predicción antes de las 12:00.
5. A las 14:23, con el precio de mañana ya publicado, completa los precios reales y predice pasado mañana. El segundo intento es a las 17:41.

Cada ejecución va en una sola transacción: si algo falla, no se guarda nada a medias. Una predicción emitida después de las 12:00, cuando cierra la subasta, se marca como no válida y no cuenta en los resultados.

## El modelo

No predice el precio directamente, sino **cuánto se aparta cada hora de la media de los 7 días anteriores**. Los precios cambiaron mucho de nivel en 2026, y un modelo entrenado una sola vez llegaba a perder contra la referencia. Con este cambio y el reentreno frecuente pasó a ganarle.

| Variables | Fuente |
|---|---|
| Precio de 1 y 7 días antes, y media de 7 días | Red Eléctrica (ESIOS) |
| Previsión de demanda, eólica y solar | Red Eléctrica (ESIOS) |
| Previsión de temperatura, viento a 100 m y radiación solar | Open-Meteo |
| Último precio del gas y su media de 7 días | MIBGAS |
| Hora, día de la semana, mes y fin de semana | Calendario |

Un indicador adicional marca desde cuándo la previsión de demanda incluye el autoconsumo (11 de diciembre de 2025).

### Solo datos disponibles antes de la subasta

Es fácil obtener buenos resultados usando sin querer información del futuro. Para evitarlo:

- **Tiempo:** se usan previsiones archivadas, no el tiempo que hizo. Para las horas de la tarde se toma la emitida 48 horas antes, porque la de 24 aún no existía a las 12:00.
- **Gas:** se usa el precio negociado dos días antes, el último publicado.
- **Entrenamiento:** cada día se predice con un modelo entrenado solo con datos anteriores.

La excepción son las previsiones de Red Eléctrica, como se explica en los resultados.

### Qué redujo el error

| Cambio | MAE a 12 meses |
|---|---:|
| Referencia | 20,36 |
| XGBoost con tiempo, demanda y renovables, reentreno mensual | 17,11 |
| Añadir el precio del gas | 16,52 |
| Combinarlo con Ridge y reentrenar cada semana | 15,20 |
| Reentrenar cada día | **14,40** |

También hubo pruebas sin mejora: ajustar los hiperparámetros dio 16,68 frente a 16,52, una diferencia menor que la que produce cambiar la semilla aleatoria. Me quedé con los que tenía.

## Tecnologías

- **Datos:** PySpark, pandas y Parquet
- **Modelos:** scikit-learn y XGBoost
- **Producción:** GitHub Actions y PostgreSQL en Supabase
- **Visualización:** React y Vite en la web, y Power BI en la entrega académica

Spark procesa el histórico durante la investigación. En producción uso pandas, porque añadir un día de datos no necesita más. Antes de cargar el histórico, un script comprueba que ambos calculan las mismas variables.

## Estructura

```
.github/workflows/   ejecución diaria
config/              puntos meteorológicos
dashboard/           cuadro de mando de Power BI
docs/                imágenes de este documento
produccion/          predicción diaria y esquema de la base de datos
src/                 descarga, procesamiento, entrenamiento y experimentos
web/                 página pública
```

Los datos no están en el repositorio. Se generan en `data/` al ejecutar los scripts.

## Ejecutarlo en tu ordenador

Necesitas Python 3.14, Java 17 o 21 para Spark y una [clave gratuita de ESIOS](https://www.esios.ree.es/es/token). En Windows, Spark también necesita `winutils.exe` y `hadoop.dll` en `%HADOOP_HOME%\bin`.

```powershell
git clone https://github.com/marwix127/Proyecto-IA-BigData.git
cd Proyecto-IA-BigData
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Crea un fichero `.env` en la raíz con tu clave:

```
ESIOS_API_KEY=tu_clave
```

Y ejecuta los scripts en este orden:

```powershell
python src/descargar_historico.py   # descarga los datos en data/raw
python src/procesamiento.py         # limpia y crea las variables
python src/entrenar.py              # entrena, evalúa y guarda las métricas
python src/probar_dos_dias.py       # prueba con dos días de antelación (opcional)
```

El periodo de prueba y la frecuencia de reentreno se cambian al principio de `src/entrenar.py`. Para obtener la tabla de resultados, usa `FRECUENCIA = "diaria"`.

<details>
<summary><b>Montar la predicción diaria y la web</b></summary>

1. Crea un proyecto en Supabase y ejecuta `produccion/esquema.sql` en su editor SQL.
2. Añade a `.env` la cadena de conexión **Session pooler**, con el nombre `SUPABASE_DB_URL`.
3. Carga el histórico una sola vez:

   ```powershell
   pip install -r produccion/requirements.txt
   python produccion/cargar_historico.py
   ```

4. En GitHub, guarda `ESIOS_API_KEY` y `SUPABASE_DB_URL` como *repository secrets*.
5. Lanza a mano los workflows **Predicción diaria** y, por la tarde, **Predicción a dos días**. Por defecto simulan: hacen todo el proceso sin guardar nada.
6. Importa el repositorio en Vercel con `web` como *Root Directory*, y define `VITE_SUPABASE_URL` y `VITE_SUPABASE_KEY` con la clave *publishable*, nunca la secreta.

Para trabajar en la web en local, copia `web/.env.example` como `web/.env.local`, rellénalo y ejecuta `npm install` y `npm run dev` dentro de `web/`.

</details>

## Fuentes de datos

- [ESIOS, Red Eléctrica](https://www.esios.ree.es/): indicadores 600 (precio), 460 (demanda), 541 (eólica) y 542 (solar)
- [MIBGAS](https://www.mibgas.es/): producto diario GDAES_D+1
- [Open-Meteo](https://open-meteo.com/): previsiones archivadas, con licencia CC BY 4.0

El precio es el del mercado mayorista. No es el de la factura, que añade peajes, cargos, impuestos y el margen de la comercializadora. Las predicciones son orientativas.

## Autor

Marcel, desarrollador fullstack en Barcelona. [GitHub](https://github.com/marwix127)
