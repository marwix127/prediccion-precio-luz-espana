// Resultados de las pruebas con el pasado (src/entrenar.py, reentreno diario).
// MAE en €/MWh por mes. Referencia = repetir el precio del día anterior.
export const POR_MES = [
  ['2025-11', 22.0, 10.4], ['2025-12', 18.3, 10.7], ['2026-01', 19.8, 14.5],
  ['2026-02', 11.4, 14.0], ['2026-03', 20.2, 15.2], ['2026-04', 14.5, 11.0],
  ['2026-05', 15.1, 10.5], ['2026-06', 15.8, 13.1], ['2026-07', 19.5, 14.7],
  ['2026-08', 19.7, 17.0], ['2026-09', 30.0, 19.3], ['2026-10', 37.1, 22.4],
  ['2026-11', 50.2, 32.8], ['2026-12', 12.7, 12.7],
].map(([mes, referencia, media]) => ({ mes, referencia, media }))

// Los mismos 12 meses, prediciendo con dos días de antelación (src/probar_dos_dias.py)
export const DOS_DIAS = { mae: 16.83, unDia: 14.4, referencia: 20.36, mesesGanados: 11 }

// MAE en los 12 meses de prueba (nov 2025 - oct 2026) según se añadía cada mejora
export const MEJORAS = [
  ['Repetir el precio de ayer', 20.36, 'referencia'],
  ['Tiempo, demanda y renovables previstas', 17.11],
  ['Se añade el precio del gas', 16.52],
  ['Dos modelos combinados, reentrenados cada semana', 15.2],
  ['Reentrenados cada día', 14.4],
].map(([nombre, mae, tipo]) => ({ nombre, mae, tipo }))
