import { createClient } from '@supabase/supabase-js'

// Supabase a veces muestra la dirección con /rest/v1 al final; aquí sobra
const url = import.meta.env.VITE_SUPABASE_URL?.trim().replace(/\/(rest\/v1\/?)?$/, '')
const clave = import.meta.env.VITE_SUPABASE_KEY?.trim()

const DIAS_ATRAS = 8

const partes = new Intl.DateTimeFormat('es-ES', {
  timeZone: 'Europe/Madrid', year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', hourCycle: 'h23',
})

/** Fecha y hora de Madrid de un instante, sea cual sea la zona de quien mira. */
export function enMadrid(instante) {
  const p = Object.fromEntries(partes.formatToParts(new Date(instante)).map((x) => [x.type, x.value]))
  return { fecha: `${p.year}-${p.month}-${p.day}`, hora: Number(p.hour) }
}

export async function cargar() {
  if (!url || !clave) {
    throw new Error('Faltan VITE_SUPABASE_URL y VITE_SUPABASE_KEY en la configuración.')
  }
  const supabase = createClient(url, clave, { auth: { persistSession: false } })
  const desde = new Date(Date.now() - DIAS_ATRAS * 864e5).toISOString()
  const [pred, resumen, pred2, resumen2] = await Promise.all([
    supabase.from('predicciones')
      .select('hora_utc, modelo, prediccion, precio_real, valida')
      .in('modelo', ['media', 'referencia'])
      .gte('hora_utc', desde)
      .order('hora_utc'),
    supabase.from('resumen_modelos').select('*'),
    supabase.from('predicciones_dos_dias')
      .select('hora_utc, prediccion, precio_real')
      .eq('modelo', 'sin_ree')
      .gte('hora_utc', desde)
      .order('hora_utc'),
    supabase.from('resumen_dos_dias').select('*'),
  ])
  if (pred.error || resumen.error) throw new Error((pred.error ?? resumen.error).message)

  // Una fila por hora, con la predicción, la referencia y el precio real
  const porHora = new Map()
  for (const f of pred.data) {
    const h = porHora.get(f.hora_utc) ?? {
      instante: Date.parse(f.hora_utc), ...enMadrid(f.hora_utc), real: f.precio_real, valida: f.valida,
    }
    h[f.modelo] = f.prediccion
    porHora.set(f.hora_utc, h)
  }
  const horas = [...porHora.values()].filter((h) => h.media != null)

  // La predicción a dos días es un añadido: si falla, la web sigue con la normal
  const dosDias = (pred2.data ?? []).map((f) => ({
    instante: Date.parse(f.hora_utc), ...enMadrid(f.hora_utc), media: f.prediccion, real: f.precio_real,
  }))

  // Un elemento por día. Si un día está en las dos, manda la predicción de un día.
  const porDia = new Map()
  for (const [filas, aDosDias] of [[dosDias, true], [horas, false]]) {
    for (const f of new Set(filas.map((h) => h.fecha))) {
      porDia.set(f, { fecha: f, aDosDias, horas: filas.filter((h) => h.fecha === f) })
    }
  }
  const todos = [...porDia.values()].sort((a, b) => a.fecha.localeCompare(b.fecha))
  const hoy = enMadrid(Date.now()).fecha
  const vigentes = todos.filter((d) => d.fecha >= hoy).slice(-2)
  return {
    // Por la mañana, hoy y mañana; por la tarde, mañana y pasado mañana.
    // Si la tarea lleva días parada, solo el último que haya.
    dias: vigentes.length ? vigentes : todos.slice(-1),
    pasado: horas.filter((h) => h.real != null),
    resumen: Object.fromEntries(resumen.data.map((r) => [r.modelo, r])),
    resumenDosDias: Object.fromEntries((resumen2.data ?? []).map((r) => [r.modelo, r])),
  }
}
