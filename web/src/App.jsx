import { useEffect, useState } from 'react'
import { cargar, enMadrid } from './datos.js'
import { POR_MES, MEJORAS, DOS_DIAS } from './pruebas.js'
import { BarrasDia, Lineas, Leyenda, Tabla, num, hh } from './graficos.jsx'

const REPO = import.meta.env.VITE_REPO_URL
const DIAS_FIABLES = 21

const fecha = (f, opciones) =>
  new Date(`${f}T12:00:00Z`).toLocaleDateString('es-ES', { timeZone: 'UTC', ...opciones })
const media = (v) => v.reduce((a, b) => a + b, 0) / v.length

const MODELO = { clave: 'media', nombre: 'Predicción', clase: 'modelo' }
const REAL = { clave: 'real', nombre: 'Precio real', clase: 'real' }
const REFERENCIA = { clave: 'referencia', nombre: 'Repetir el precio de ayer', clase: 'referencia' }

/** 'Hoy', 'Mañana', 'Pasado mañana' o null si la fecha ya ha pasado. */
function cuandoEs(dia) {
  const [hoy, manana, pasado] = [0, 1, 2].map((n) => enMadrid(Date.now() + n * 864e5).fecha)
  return { [hoy]: 'Hoy', [manana]: 'Mañana', [pasado]: 'Pasado mañana' }[dia] ?? null
}

function Selector({ dias, elegido, elegir }) {
  return (
    <div className="selector" role="radiogroup" aria-label="Día que quieres ver">
      <i style={{ transform: `translateX(${dias.findIndex((d) => d.fecha === elegido) * 100}%)` }} />
      {dias.map((d) => (
        <label key={d.fecha}>
          <input type="radio" name="dia" checked={d.fecha === elegido} onChange={() => elegir(d.fecha)} />
          <span>{cuandoEs(d.fecha)}</span>
        </label>
      ))}
    </div>
  )
}

function Dia({ dias }) {
  // Al entrar se ve mañana, que está todo el día: primero como predicción y luego con el precio oficial
  const [elegido, elegir] = useState(() => (dias.find((d) => cuandoEs(d.fecha) === 'Mañana') ?? dias.at(-1)).fecha)
  const { horas, aDosDias } = dias.find((d) => d.fecha === elegido)
  const largo = fecha(elegido, { weekday: 'long', day: 'numeric', month: 'long' }).replace(',', '')
  const cuando = cuandoEs(elegido)
  const conReal = horas.every((h) => h.real != null)
  const precio = (h) => (conReal ? h.real : h.media)
  const barata = horas.reduce((a, b) => (precio(b) < precio(a) ? b : a))
  const cara = horas.reduce((a, b) => (precio(b) > precio(a) ? b : a))
  const previsto = media(horas.map((h) => h.media))
  const promedio = cuando ? media(horas.map(precio)) : previsto
  const verbo = cuando === 'Hoy' ? 'cuesta' : 'costará'
  const extremos = `La hora más barata ${cuando === 'Hoy' ? 'es' : 'será'} la de las ${hh(barata.hora)} y la más cara, la de las ${hh(cara.hora)}.`
  return (
    <section className="dia">
      {dias.length > 1 && <Selector {...{ dias, elegido, elegir }} />}
      <h1>{cuando
        ? `${cuando}, ${largo}, la luz ${verbo} de media ${num(promedio)} €/MWh`
        : `Para el ${largo} preveía una media de ${num(promedio)} €/MWh`}</h1>
      <p className="entrada">
        {!cuando && 'Es la última predicción disponible.'}
        {cuando && conReal && `Es el precio oficial. La predicción fue de ${num(previsto)}. `}
        {cuando && !conReal && 'Es una predicción. '}
        {cuando && extremos}
      </p>
      <Leyenda series={conReal ? [MODELO, REAL] : [{ ...MODELO, nombre: 'Precio previsto para cada hora, en €/MWh' }]} />
      <BarrasDia horas={horas} comparar={dias.flatMap((d) => d.horas)} />
      {aDosDias && cuando && !conReal && (
        <p className="nota">
          Es una primera estimación, hecha con dos días de antelación. En las pruebas, su error medio fue
          de {num(DOS_DIAS.mae, 1)} €/MWh, frente a {num(DOS_DIAS.unDia, 1)} con un solo día. La mañana anterior se
          sustituye por una nueva, con previsiones más recientes.
        </p>
      )}
      <p className="nota">
        Es el precio del mercado mayorista, no el de tu factura, que suma peajes, cargos, impuestos y el margen de
        la comercializadora. {num(promedio)} €/MWh son {num(promedio / 10, 1)} céntimos por kWh.
      </p>
      <Tabla columnas={['Hora', 'Previsto', ...(conReal ? ['Real'] : [])]}
        filas={horas.map((h) => [hh(h.hora), num(h.media, 1), ...(conReal ? [num(h.real, 1)] : [])])} />
    </section>
  )
}

function EnVivo({ pasado, resumen, resumenDosDias }) {
  const m = resumen.media, r = resumen.referencia
  if (!m || !r) {
    return (
      <section>
        <h2>Cuánto se equivoca</h2>
        <p>
          El sistema acaba de ponerse en marcha. Cada predicción se guarda antes de que se conozca el precio y no se
          modifica después. El primer error aparecerá aquí cuando se publique el primer precio oficial.
        </p>
      </section>
    )
  }
  const mejora = 1 - m.mae / r.mae
  const unDia = m.dias === 1
  const m2 = resumenDosDias.sin_ree, r2 = resumenDosDias.referencia
  return (
    <section>
      <h2>En vivo, se equivoca de media en {num(m.mae, 1)} €/MWh</h2>
      <p>
        {unDia ? 'Es el resultado de un solo día.' : `Es el resultado de ${m.dias} días.`} Repetir sin más el precio
        del día anterior habría dado un error de {num(r.mae, 1)}: la predicción
        es un {num(Math.abs(mejora) * 100)} % {mejora >= 0 ? 'mejor' : 'peor'}.
        {m.dias < DIAS_FIABLES && ' Todavía son pocos días para sacar conclusiones.'}
      </p>
      {m2 && r2 && (
        <p>
          Con dos días de antelación, el error es de {num(m2.mae, 1)}, frente a {num(r2.mae, 1)} de repetir el precio
          del día anterior ({m2.dias === 1 ? 'un solo día' : `${m2.dias} días`}).
        </p>
      )}
      {pasado.length > 1 && (
        <>
          <Leyenda series={[REAL, MODELO]} />
          <Lineas filas={pasado} series={[REAL, MODELO]}
            descripcion="Precio real y predicción, hora a hora, de los últimos días."
            romperSi={(a, b) => b.instante - a.instante > 36e5}
            marcaX={(f, i, ancho) => {
              if (i > 0 && pasado[i - 1].fecha === f.fecha) return null
              if (pasado.length - i < 12) return null
              return fecha(f.fecha, ancho < 560 && pasado.length > 100 ? { day: 'numeric' } : { weekday: 'short', day: 'numeric' })
            }}
            titulo={(f) => `${fecha(f.fecha, { weekday: 'long', day: 'numeric' })}, ${hh(f.hora)}`} />
          <p className="nota">Últimos días, en €/MWh. Las predicciones emitidas después de las 12:00 no cuentan en el error.</p>
        </>
      )}
    </section>
  )
}

function Pruebas() {
  const tope = Math.max(...MEJORAS.map((p) => p.mae))
  return (
    <section>
      <h2>Antes de ponerlo en marcha, 14 meses de pruebas</h2>
      <p>
        Simulé cada día desde noviembre de 2025 entrenando solo con lo anterior. En los 12 primeros meses, el error
        fue un 29 % menor que el de repetir el precio de ayer. En noviembre y diciembre de 2026, con precios muy
        inestables, un 30 % menor.
      </p>
      <Leyenda series={[REFERENCIA, MODELO]} />
      <Lineas puntos filas={POR_MES} series={[REFERENCIA, MODELO]}
        descripcion="Error medio por mes de la predicción y de repetir el precio de ayer."
        marcaX={(f, i, ancho) => (ancho < 560 && i % 3 ? null
          : fecha(`${f.mes}-01`, { month: 'short' }) + (i === 0 || f.mes.endsWith('-01') ? ` ${f.mes.slice(2, 4)}` : ''))}
        titulo={(f) => fecha(`${f.mes}-01`, { month: 'long', year: 'numeric' })} />
      <p className="nota">
        Error medio (MAE) por mes, en €/MWh. Diciembre de 2026, hasta el día 17. En febrero ganó repetir el
        precio de ayer.
      </p>
      <Tabla columnas={['Mes', 'Repetir ayer', 'Predicción']}
        filas={POR_MES.map((f) => [fecha(`${f.mes}-01`, { month: 'long', year: 'numeric' }), num(f.referencia, 1), num(f.media, 1)])} />

      <h3>Qué hizo bajar el error</h3>
      <ol className="mejoras">
        {MEJORAS.map((p) => (
          <li key={p.nombre}>
            <span>{p.nombre}</span>
            <i className={p.tipo ?? 'modelo'} style={{ width: `${(p.mae / tope) * 100}%` }} />
            <b>{num(p.mae, 1)}</b>
          </li>
        ))}
      </ol>
      <p className="nota">Error medio en €/MWh de noviembre de 2025 a octubre de 2026.</p>

      <h3>Y con dos días de antelación</h3>
      <p>
        En esos mismos 12 meses, el error a dos días fue de {num(DOS_DIAS.mae, 1)}: peor que
        los {num(DOS_DIAS.unDia, 1)} de la víspera, pero mejor que los {num(DOS_DIAS.referencia, 1)} de repetir el
        precio del día anterior. Ganó en {DOS_DIAS.mesesGanados} de los 12 meses.
      </p>

      <h3>Por qué el resultado en vivo es el que cuenta</h3>
      <p>
        Las pruebas a un día usaron la última versión publicada de las previsiones de demanda y renovables, que puede ser más
        precisa que la disponible antes de la subasta. Además, elegí combinar los dos modelos viendo esos resultados. Por eso el
        error real puede ser mayor, y por eso se mide aquí cada día.
      </p>
    </section>
  )
}

function ComoFunciona() {
  return (
    <section>
      <h2>Qué pasa cada día</h2>
      <ol className="pasos">
        <li><b>Por la mañana, reúne los datos.</b> Precios y previsiones de Red Eléctrica, gas de MIBGAS y tiempo de Open-Meteo.</li>
        <li><b>Vuelve a aprender.</b> Entrena dos modelos, Ridge y XGBoost, con todas las horas desde principios de 2024.</li>
        <li><b>Predice mañana.</b> Promedia los dos y guarda el resultado antes de las 12:00, cuando cierra la subasta.</li>
        <li><b>Por la tarde, se corrige.</b> Compara cada hora con el precio oficial, que sale hacia las 13:00, y actualiza el error.</li>
        <li><b>Predice pasado mañana.</b> Con el precio de mañana ya conocido, adelanta una primera estimación.</li>
      </ol>
      <p>
        Los modelos no predicen el precio directamente, sino cuánto se aparta cada hora de la media de la última
        semana. Así se adaptan cuando el mercado cambia de nivel, como en 2026.
      </p>
      <p className="nota">
        Hecho con Python, Spark, scikit-learn, XGBoost, PostgreSQL en Supabase, GitHub Actions y React.
      </p>
    </section>
  )
}

export default function App() {
  const [estado, setEstado] = useState({ fase: 'cargando' })
  useEffect(() => {
    cargar().then(
      (datos) => setEstado({ fase: 'listo', ...datos }),
      (e) => { console.error(e); setEstado({ fase: 'error' }) },
    )
  }, [])

  return (
    <>
      <header>
        <span>Precio de la luz en España</span>
        {REPO && <a href={REPO}>Código en GitHub</a>}
      </header>
      <main>
        {estado.fase === 'cargando' && (
          <section className="dia vacio" aria-busy="true"><h1>El precio de la luz de mañana</h1><p>Cargando la predicción…</p></section>
        )}
        {(estado.fase === 'error' || (estado.fase === 'listo' && !estado.dias.length)) && (
          <section className="dia"><h1>El precio de la luz de mañana</h1>
            <p>{estado.fase === 'error'
              ? 'No se ha podido cargar la predicción. Recarga la página en unos minutos.'
              : 'Todavía no hay predicciones recientes. Se publican cada mañana antes de las 12:00.'}</p>
          </section>
        )}
        {estado.fase === 'listo' && estado.dias.length > 0 && <Dia dias={estado.dias} />}
        {estado.fase === 'listo' && <EnVivo {...estado} />}
        <Pruebas />
        <ComoFunciona />
      </main>
      <footer>
        Proyecto final de Marcel para el curso de IA y Big Data de Ilerna. Las predicciones son orientativas y no son consejo de inversión ni de contratación.
      </footer>
    </>
  )
}
