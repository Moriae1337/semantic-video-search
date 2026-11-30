import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run build` writes web/dist, which the FastAPI app serves at "/" (see svs/api.py).
// `npm run dev` serves the UI on :5173 and forwards the API calls to uvicorn on :8000,
// so the browser sees one origin and no CORS is needed.
const API = process.env.SVS_API_BASE_URL ?? "http://localhost:8000";
const proxied = ["/search", "/videos", "/health", "/media", "/docs", "/openapi.json"];

export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", sourcemap: true },
  server: {
    port: 5173,
    proxy: Object.fromEntries(
      proxied.map((path) => [path, { target: API, changeOrigin: true }]),
    ),
  },
});
