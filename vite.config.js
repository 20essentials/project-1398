import { defineConfig } from 'vite';
import typegpuPlugin from 'unplugin-typegpu/vite';
import tailwindVite from '@tailwindcss/vite';

export default defineConfig({
  base: '/project-1398/',
  esbuild: {
    target: 'esnext',
  },
  build: {
    target: 'esnext',
  },
  optimizeDeps: {
    esbuildOptions: {
      target: 'esnext',
    },
  },
  plugins: [
    tailwindVite(),
    typegpuPlugin(),
  ],
});
