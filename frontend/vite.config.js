import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/app/",
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/static": "http://127.0.0.1:8000",
      "/chat": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      // Admin console lives on FastAPI (api.py), not the Vite SPA
      "/admin": "http://127.0.0.1:8000",
    },
  },
});
