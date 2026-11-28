/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const backend = process.env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000";
const proxy = { "/api": backend, "/health": backend };

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy },
  preview: { port: 4173, proxy },
  build: { chunkSizeWarningLimit: 800, rollupOptions: { output: { manualChunks: { charts: ["recharts"] } } } },
  test: { environment: "jsdom", globals: false },
});
