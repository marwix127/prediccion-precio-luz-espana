import { useEffect, useRef, useState } from 'react'

export const num = (v, dec = 0) =>
  v.toLocaleString('es-ES', { minimumFractionDigits: dec, maximumFractionDigits: dec })
export const hh = (h) => `${String(h).padStart(2, '0')}:00`

function useAncho() {
  const ref = useRef(null)
  const [ancho, setAncho] = useState(0)
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setAncho(Math.floor(e.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, ancho]
}

function escala(valores, alto, arriba, abajo, n = 4) {
  const max = Math.max(...valores, 1), min = Math.min(...valores, 0)
  const bruto = (max - min) / n, pot = 10 ** Math.floor(Math.log10(bruto))
  const paso = [1, 2, 2.5, 5, 10].map((k) => k * pot).find((k) => k >= bruto)
  const tope = Math.ceil(max / paso) * paso, base = Math.floor(min / paso) * paso
  const marcas = []
  for (let v = base; v <= tope + 1e-9; v += paso) marcas.push(v)
  const y = (v) => arriba + ((tope - v) / (tope - base)) * (alto - arriba - abajo)
  return { y, marcas }
}

/** Selección por ratón, dedo o flechas del teclado sobre `n` posiciones. */
function useSeleccion(n, indiceEn) {
  const [sel, setSel] = useState(null)
  const mover = (e) => {
    const r = e.currentTarget.getBoundingClientRect()
    setSel(Math.min(n - 1, Math.max(0, indiceEn(e.clientX - r.left))))
  }
  return [sel, {
    tabIndex: 0,
    onPointerMove: mover,
    onPointerDown: mover,
    onPointerLeave: (e) => e.pointerType === 'mouse' && setSel(null),
    onBlur: () => setSel(null),
    onKeyDown: (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
      if (e.key === 'Escape') setSel(null)
      if (!d) return
      e.preventDefault()
      setSel((s) => (s == null ? (d > 0 ? 0 : n - 1) : Math.min(n - 1, Math.max(0, s + d))))
    },
  }]
}

function Etiqueta({ x, ancho, titulo, filas }) {
  const izquierda = x > ancho / 2
  return (
    <div className="etiqueta" role="status"
      style={izquierda ? { right: ancho - x + 12 } : { left: x + 12 }}>
      <strong>{titulo}</strong>
      {filas.map((f) => (
        <div key={f.nombre}><i className={`marca ${f.clase}`} />{f.nombre}<b>{num(f.valor, 1)}</b></div>
      ))}
    </div>
  )
}

function Rejilla({ marcas, y, izq, ancho }) {
  return marcas.map((v) => (
    <g key={v}>
      <line x1={izq} x2={ancho} y1={y(v)} y2={y(v)} className={v === 0 ? 'eje' : 'rejilla'} />
      <text x={izq - 8} y={y(v) + 4} textAnchor="end">{num(v, Number.isInteger(v) ? 0 : 1)}</text>
    </g>
  ))
}

/** Precio previsto de las 24 horas de un día; si ya se conoce, el real encima. */
export function BarrasDia({ horas, comparar = horas }) {
  const [ref, ancho] = useAncho()
  const alto = ancho < 560 ? 260 : 340, izq = 40, arriba = 30, abajo = 28
  const banda = Math.max(0, ancho - izq) / horas.length
  const [sel, eventos] = useSeleccion(horas.length, (x) => Math.floor((x - izq) / banda))
  // El eje cubre todos los días que se pueden alternar, para compararlos a la misma escala
  const { y, marcas } = escala(comparar.flatMap((h) => [h.media, h.real ?? 0]), alto, arriba, abajo)
  const iMin = horas.reduce((m, h, i) => (h.media < horas[m].media ? i : m), 0)
  const iMax = horas.reduce((m, h, i) => (h.media > horas[m].media ? i : m), 0)
  const x = (i) => izq + i * banda
  const conReal = horas.every((h) => h.real != null)
  const cadaCuantas = ancho < 560 ? 4 : 2
  return (
    <div className="grafico" ref={ref}>
      {ancho > 0 && (
        <svg width={ancho} height={alto} role="img" {...eventos}
          aria-label={`Precio previsto por hora, de ${num(horas[iMin].media)} a ${num(horas[iMax].media)} €/MWh. Usa las flechas para recorrer las horas.`}>
          <Rejilla {...{ marcas, y, izq, ancho }} />
          {horas.map((h, i) => {
            const a = Math.min(y(h.media), y(0)), altura = Math.max(1, Math.abs(y(h.media) - y(0)))
            const r = Math.min(4, altura, banda / 2 - 1)
            const X = x(i) + 1, W = banda - 2, positivo = h.media >= 0
            const d = positivo
              ? `M${X},${a + altura}V${a + r}q0,${-r} ${r},${-r}h${W - 2 * r}q${r},0 ${r},${r}V${a + altura}z`
              : `M${X},${a}V${a + altura - r}q0,${r} ${r},${r}h${W - 2 * r}q${r},0 ${r},${-r}V${a}z`
            return <path key={h.instante} d={d} className="barra" opacity={sel == null || sel === i ? 1 : 0.45} />
          })}
          {conReal && <path className="linea real" d={horas.map((h, i) => `${i ? 'L' : 'M'}${x(i)},${y(h.real)}H${x(i + 1)}`).join('')} />}
          {!conReal && [iMin, iMax].map((i) => (
            <text key={i} className="valor" x={x(i) + banda / 2} y={y(Math.max(0, horas[i].media)) - 8} textAnchor="middle">
              {num(horas[i].media)}
            </text>
          ))}
          {horas.map((h, i) => i % cadaCuantas === 0 && (
            <text key={h.instante} x={x(i) + banda / 2} y={alto - 8} textAnchor="middle">{h.hora}</text>
          ))}
        </svg>
      )}
      {sel != null && horas[sel] && (
        <Etiqueta x={x(sel) + banda / 2} ancho={ancho} titulo={`De ${hh(horas[sel].hora)} a ${hh((horas[sel].hora + 1) % 24)}`}
          filas={[
            { nombre: 'Previsto', valor: horas[sel].media, clase: 'modelo' },
            ...(horas[sel].real != null ? [{ nombre: 'Real', valor: horas[sel].real, clase: 'real' }] : []),
          ]} />
      )}
    </div>
  )
}

/** Líneas sobre un eje común. series: [{ clave, nombre, clase }] */
export function Lineas({ filas, series, marcaX, titulo, puntos = false, descripcion, romperSi = () => false }) {
  const [ref, ancho] = useAncho()
  const alto = ancho < 560 ? 240 : 300, izq = 40, der = 12, arriba = 16, abajo = 28
  const paso = Math.max(0, ancho - izq - der) / Math.max(1, filas.length - 1)
  const [sel, eventos] = useSeleccion(filas.length, (x) => Math.round((x - izq) / paso))
  const { y, marcas } = escala(filas.flatMap((f) => series.map((s) => f[s.clave])), alto, arriba, abajo)
  const x = (i) => izq + i * paso
  return (
    <div className="grafico" ref={ref}>
      {ancho > 0 && (
        <svg width={ancho} height={alto} role="img" aria-label={`${descripcion} Usa las flechas para recorrerlo.`} {...eventos}>
          <Rejilla {...{ marcas, y, izq, ancho }} />
          {filas.map((f, i) => {
            const t = marcaX(f, i, ancho)
            return t && <text key={i} x={x(i)} y={alto - 8} textAnchor={puntos ? 'middle' : 'start'}>{t}</text>
          })}
          {sel != null && <line x1={x(sel)} x2={x(sel)} y1={arriba} y2={alto - abajo} className="cursor" />}
          {series.map((s) => (
            <g key={s.clave}>
              <path className={`linea ${s.clase}`}
                d={filas.map((f, i) => `${i && !romperSi(filas[i - 1], f) ? 'L' : 'M'}${x(i)},${y(f[s.clave])}`).join('')} />
              {filas.map((f, i) => (puntos || i === sel) && (
                <circle key={i} cx={x(i)} cy={y(f[s.clave])} r="4" className={`punto ${s.clase}`} />
              ))}
            </g>
          ))}
        </svg>
      )}
      {sel != null && filas[sel] && (
        <Etiqueta x={x(sel)} ancho={ancho} titulo={titulo(filas[sel])}
          filas={series.map((s) => ({ nombre: s.nombre, valor: filas[sel][s.clave], clase: s.clase }))} />
      )}
    </div>
  )
}

export function Leyenda({ series }) {
  return (
    <ul className="leyenda">
      {series.map((s) => <li key={s.clase}><i className={`marca ${s.clase}`} />{s.nombre}</li>)}
    </ul>
  )
}

export function Tabla({ columnas, filas }) {
  return (
    <details className="tabla">
      <summary>Ver los datos en una tabla</summary>
      <div>
        <table>
          <thead><tr>{columnas.map((c) => <th key={c} scope="col">{c}</th>)}</tr></thead>
          <tbody>{filas.map((f, i) => <tr key={i}>{f.map((v, j) => <td key={j}>{v}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </details>
  )
}
