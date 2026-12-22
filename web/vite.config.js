import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Todo lo que empieza por VITE_ acaba siendo público: la clave secreta no puede estar ahí.
function esSecreta(clave = '') {
  if (clave.startsWith('sb_secret_')) return true
  try {
    return JSON.parse(Buffer.from(clave.split('.')[1], 'base64url')).role === 'service_role'
  } catch {
    return false
  }
}

export default defineConfig(({ mode }) => {
  const clave = loadEnv(mode, process.cwd(), 'VITE_').VITE_SUPABASE_KEY?.trim()
  if (esSecreta(clave)) {
    throw new Error('VITE_SUPABASE_KEY es la clave secreta de Supabase. Usa la publishable (o anon).')
  }
  return { plugins: [react()] }
})
