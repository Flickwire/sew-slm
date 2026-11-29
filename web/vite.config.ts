import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" makes the build work from any path, e.g. https://<user>.github.io/<repo>/
export default defineConfig({
  base: "./",
  plugins: [react()],
  worker: { format: "es" },
  build: { target: "es2022" },
  optimizeDeps: { exclude: ["@huggingface/transformers"] },
});
