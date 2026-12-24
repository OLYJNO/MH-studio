import { defineConfig } from 'vite'

export default defineConfig({
  base: './',
  build: {
    target: 'chrome110',
    chunkSizeWarningLimit: 4000,
    rollupOptions: { input: 'motion.html' },
  },
})
