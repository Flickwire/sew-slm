# Plan

## 1. Training (in progress)
- [x] Extract Simple English Wikipedia dump (newest revision 2026-11-02) → 257,958 articles
- [x] Train 8,192-token BPE tokenizer on SEW text
- [x] Build 150k tool-use conversations from SEW articles
- [ ] Pretrain 13.8M-param model on SEW text (~77M tokens). **Runs on the owner's local GPU**
      (the cloud CPU run was stopped at step 1925, val loss 3.37)
- [ ] Tool-use fine-tuning (80% conversations / 20% pretraining text), also on the local GPU

## 1b. Failure handling (added to the fine-tuning data)
- [x] Tool errors (4%): result is `Error: <name>` → "I could not reach Simple English Wikipedia, ..."
- [x] Search misses (5%): results contain no article about the subject → `read:` the title → answer
- [x] No such article (4%): unrelated results and read fallback → "I could not find an article ..."
- [x] Nonsense queries (2%): "No results." → "I could not find an article ..."
- Relevance rule the model is taught: a result is about the subject if its title, without a
  `(...)` qualifier, equals the subject (ignoring case)

## 1c. GPU support
- [x] `--device auto|cuda|mps|cpu` in train, chat, evaluate and the HF `agent.py`
- [x] bf16 autocast on CUDA when supported, TF32, fused AdamW, optional `--compile` (CUDA)
- [ ] Not yet run on a real GPU (none in this environment)

## 2. Evaluation
- [ ] Offline: questions about random dump articles, answered via the dump tool
- [ ] Offline failure scenarios: search misses, nonexistent subjects, tool errors
- [ ] Live: questions about articles created on simple.wikipedia.org **after** the dump,
      answered via the live API (shows the tool supplies information the model never saw)
- [ ] Record results in the README and the model card

## 3. Hugging Face export
- [x] `sewslm/export_hf.py`: convert the checkpoint to `LlamaForCausalLM`
      (`tie_word_embeddings=True`, `rms_norm_eps=1e-6`, `intermediate_size=1024`, no biases)
  - Reorder q/k projection rows: this model applies RoPE to interleaved pairs
    (`x[..., ::2]`, `x[..., 1::2]`); HF Llama rotates halves (`rotate_half`).
  - [x] Verify: HF model and original model give the same logits (max abs diff < 1e-4; measured 2.6e-6 on a test checkpoint)
- [x] Save as `safetensors` with `config.json` and `generation_config.json`
- [x] Tokenizer: wrap `tokenizer.json` as `PreTrainedTokenizerFast` with the special tokens;
      add a `chat_template` that renders `<|user|>`, `<|assistant|>`, `<|call|>`, `<|result|>`
- [x] Ship `agent.py` in the HF repo: a standalone loop using `transformers` that stops at
      `<|/call|>`, calls Simple English Wikipedia, inserts `<|result|>…<|/result|>` and continues

## 4. Model card and licence
- Licence: **CC BY-SA 4.0**, the same licence as the training data
- Attribution: "Trained on text from Simple English Wikipedia
  (https://simple.wikipedia.org), by Wikipedia contributors, licensed under
  CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Dump:
  simplewiki-latest-pages-articles, newest revision 2026-11-02. Text was converted to
  plain text and tool-use conversations were built from it."
- [x] Model card template (`hf_template/MODEL_CARD.md`); evaluation table is filled in at export
- Card contents: architecture, data (SEW only, including the fixed question templates),
  training procedure and compute, tool-call format, evaluation results, limitations
- No Wikipedia/Wikimedia logos; state that the project is not affiliated with or endorsed
  by the Wikimedia Foundation
- [x] Apply the same licence and attribution to this repository's README

## 5. Upload
- [x] Hugging Face hosts allowed in the cloud environment; write token saved as a network secret
- [ ] Create the Hub repo `Flickwire/sew-slm` as **private** and upload; the owner makes it public
      after reviewing

## 6. Portable tool for other models
The tools (now `sew_tools/`) are plain Python with no dependency on this model.
What changes between models is only how they *express* a call, so:
- [x] Split the tools into a small package (`sew_tools/`) with no torch dependency
- [x] JSON Schema definitions for `search` and `read`, in the format used by OpenAI/Anthropic
      function calling and `transformers` `apply_chat_template(tools=...)`, plus a
      `dispatch(name, arguments)` function
- [x] MCP server (`python -m sew_tools.mcp_server`) exposing the same two tools, for
      Claude Desktop / Claude Code and other MCP clients
- [x] This SLM keeps its own `<|call|>` syntax via a thin adapter over the same tools
- [x] Tests against the offline dump backend, an MCP stdio round trip and a live smoke test
- [x] One API request per call, Retry-After handling and caching (Wikimedia rate-limits shared cloud IPs)

## 7. In-browser version (WASM/WebGPU), hosted on GitHub Pages
The whole model runs in the visitor's browser; tool calls go from the browser straight to
simple.wikipedia.org. No server.

- [x] `sewslm/export_onnx.py`: Hugging Face export → ONNX with KV cache
      (`text-generation-with-past`) plus an 8-bit quantised copy (~15 MB), in the layout
      transformers.js expects (`onnx/model.onnx`, `onnx/model_quantized.onnx`)
  - [x] Verify ONNX logits against PyTorch (1.6e-5 on a test checkpoint)
  - [ ] Check the quantised model's answers against full precision on the trained model
- [x] `web/`: React + TypeScript app built with Vite into static HTML/JS/CSS
  - transformers.js runs the model on WebAssembly with 8-bit weights (quantised ops are not
    reliably supported on WebGPU, and the model is small enough that WASM is fast: ~75 tokens/s
    in headless Chromium). ONNX Runtime's wasm is served by the site, not a CDN
  - Agent loop ported from `agent.py`: stop at `<|/call|>`, call the tool, append the
    result, continue; same `search`/`read` result formatting as training
  - Tools call the MediaWiki API with `origin=*` (CORS) and identify the client with the
    `Api-User-Agent` header (browsers do not allow setting `User-Agent`)
  - Simple but stylish UI: chat thread, example questions, model-loading progress,
    each tool call shown as a collapsible card linking to the article it used, light/dark
    themes, works on mobile
  - Footer: CC BY-SA 4.0 attribution to Simple English Wikipedia contributors, link to the
    repo and the Hugging Face model, not affiliated with Wikimedia
- [ ] Model files served from the same GitHub Pages site (no dependency on the Hub repo being
      public): commit the trained 8-bit model (~14 MB) to `web/public/models/sew-slm/`
- [x] GitHub Actions workflow: build `web/` and deploy to GitHub Pages on push to the default
      branch (repo owner enables Pages with source "GitHub Actions" once)
- [x] Text clean-up parity tests: TypeScript vs Python on real extracts (14 tests)
- [x] End-to-end test in headless Chromium (Playwright): model loads, a question triggers a
      live Wikipedia lookup, the answer is shown (passes with the smoke-test model)
- [ ] Re-run the end-to-end test with the trained model; screenshots
