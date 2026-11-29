# Plan

## 1. Training (in progress)
- [x] Extract Simple English Wikipedia dump (newest revision 2026-11-02) → 257,958 articles
- [x] Train 8,192-token BPE tokenizer on SEW text
- [x] Build 150k tool-use conversations from SEW articles
- [ ] Pretrain 13.8M-param model on SEW text (~77M tokens, 3h on 4 CPU cores)
- [ ] Tool-use fine-tuning (~1h, 80% conversations / 20% pretraining text)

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
