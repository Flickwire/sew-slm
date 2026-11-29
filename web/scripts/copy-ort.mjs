// Copy the ONNX Runtime WebAssembly loader into public/ort/ so the site serves it itself
// instead of loading it from a CDN.
import { cpSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules", "onnxruntime-web", "dist");
const dst = join(root, "public", "ort");
mkdirSync(dst, { recursive: true });
for (const f of ["ort-wasm-simd-threaded.asyncify.mjs"]) {  // the .wasm is bundled by Vite
  cpSync(join(src, f), join(dst, f));
}
console.log("copied ONNX Runtime wasm to public/ort/");
