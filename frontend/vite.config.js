import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// The development proxy forwards only API paths. It never supplies credentials.
const target = 'http://127.0.0.1:8000';
const rule = () => ({ target, changeOrigin: false, followRedirects: false });
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    strictPort: true,
    proxy: { '/api/v1/': rule(), '^/health$': rule() }
  },
  build: { sourcemap: false }
});
