# SEW-SLM in the browser

A static React app that runs the model entirely in the visitor's browser (ONNX Runtime Web,
WebAssembly, 8-bit weights, ~14 MB). Tool calls go from the browser straight to the
Simple English Wikipedia API. There is no server.

```bash
npm install
npm run dev            # http://localhost:5173
npm test               # browser tools produce exactly the text the Python tools produce
npm run build          # static site in dist/
npm run preview        # serve dist/ on http://localhost:4173
npm run e2e            # headless Chromium end-to-end check against the preview server
                       # (RELAY_WIKI=1 if Wikimedia rate-limits your IP)
```

## Model files

`public/models/sew-slm/` holds the files the page loads: configs, tokenizer and
`onnx/model_quantized.onnx`. Regenerate them from a trained checkpoint with:

```bash
python -m sewslm.export_hf   --ckpt checkpoints/sft.pt --out hf_export
python -m sewslm.export_onnx --hf hf_export --out hf_export --web web/public/models/sew-slm
```

## How it works

- `src/worker.ts`: loads the model in a Web Worker and runs the tool loop. It stops at
  `<|/call|>`, calls the tool, appends `<|result|>…<|/result|>` and continues.
- `src/wiki.ts`: `search` and `read`, ported from `sew_tools`. It makes the same API requests,
  applies the same text clean-up and formats results the same way. The page identifies itself
  with the `Api-User-Agent` header, because browsers don't allow pages to set `User-Agent`.
- The ONNX Runtime WebAssembly files are served by the site itself, not by a CDN.

## Deployment

`.github/workflows/pages.yml` builds and deploys to GitHub Pages on pushes to `main`, or when
run by hand. Enable it once in the repository settings: **Settings → Pages → Build and
deployment → Source: GitHub Actions**.
