import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// The backend allows exactly this origin, so another port is only for test runs beside each other.
const port = Number(process.env.DEVRESOLVE_WEB_PORT || 5173)

export default defineConfig({
  plugins: [react()],
  server: { host: 'localhost', port, strictPort: true },
  preview: { host: 'localhost', port, strictPort: true },
  build: { license: { fileName: 'third-party-licenses.md' } },
  test: {
    environment: 'jsdom',
    setupFiles: ['src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
  },
})
