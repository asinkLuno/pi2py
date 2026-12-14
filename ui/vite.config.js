import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Built into the Python package; served by pi2py.harness.server at '/'.
export default defineConfig({
  plugins: [react()],
  build: { outDir: '../src/pi2py/harness/ui/dist', emptyOutDir: true },
  server: {
    // `yarn dev` talks to a running `h.serve(port=8765)` for the API
    proxy: { '/api': 'http://127.0.0.1:8765' },
  },
});
