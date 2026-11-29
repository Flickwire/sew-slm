# CLAUDE.md

SEW-SLM: a 13.8M-parameter language model trained only on Simple English Wikipedia, which
answers by calling `search` / `read` tools against Simple English Wikipedia. See `README.md`
for details and `PLAN.md` for decisions and the training log.

## Hard rules

- **Simple English Wikipedia only.** The tokenizer, pretraining and fine-tuning data come from
  the Simple English Wikipedia dump and nothing else: no other corpus, pretrained weights or
  teacher model. Fine-tuning conversations may use only fixed template phrasings around SEW
  content; every fact must come from an SEW article.
- **The model always searches.** It never answers from memory. Every fine-tuning answer is
  grounded in a tool result; keep it that way in data, evals and the agent loops
  (`sewslm/chat.py`, `hf_template/agent.py`, `web/src/worker.ts`).
- **Licence and attribution.** Weights and derived data are CC BY-SA 4.0. Keep the attribution
  to Simple English Wikipedia contributors (with the licence link, dump source and changes) in
  the README, the model card (`hf_template/MODEL_CARD.md`) and the web footer.
- **Not affiliated.** State that the project is not affiliated with or endorsed by the Wikimedia
  Foundation. Don't use Wikipedia or Wikimedia logos.
- **Ask before** starting long runs (training, data rebuilds, full evals) or changing training
  config (model size, hyperparameters, data mix, tokenizer).

## Layout

- `sew_tools/`: model-independent tools (stdlib only): live API and local dump backends,
  JSON Schema + `dispatch()`, MCP server, shared text clean-up
- `sewslm/`: extract, tokenizer, prepare, make_sft, model, train, chat, evaluate, export_hf,
  export_onnx
- `hf_template/`: `agent.py` and model card for the Hugging Face export
- `web/`: in-browser demo (React + ONNX Runtime Web); `main` deploys it to GitHub Pages
- `tests/`, `eval_*.json` (results for the released model), `PLAN.md`

## Key commands

```bash
python -m sewslm.train --stage pretrain --out checkpoints/pretrain.pt --batch 64 --accum 1 --lr 1.5e-3 --steps 6000
python -m sewslm.train --stage sft --init checkpoints/pretrain.pt --out checkpoints/sft.pt --batch 64 --accum 1 --lr 5e-4 --warmup 50 --steps 2000
python -m sewslm.chat --ckpt checkpoints/sft.pt -q "What is a volcano?" --show-results
python -m sewslm.evaluate --ckpt checkpoints/sft.pt --offline data/articles.jsonl -n 200 --out eval_offline.json
python -m sewslm.export_hf --ckpt checkpoints/sft.pt --out hf_export --eval-json eval_offline.json eval_new_pages.json
python -m sewslm.export_onnx --hf hf_export --out hf_export --web web/public/models/sew-slm
python -m pytest tests                      # SEW_LIVE=1 adds live-site checks
cd web && npm test && npm run build         # web demo
```

Training runs locally on an AMD RX 7700 XT (ROCm PyTorch on Windows, Python 3.12, `.venv`).
Set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (fast attention) and `PYTHONUTF8=1`.
`--compile` doesn't work there (no Triton).

## Git

- Keep `data/`, `checkpoints/`, `logs/`, `hf_export/`, `*.pt` and `.env` out of git (all in
  `.gitignore`). The only model files committed are the 8-bit ONNX files in
  `web/public/models/sew-slm/` for the demo.
- `main` is the deploy branch: open a PR rather than pushing to it directly.
- The Hugging Face repo https://huggingface.co/Flickwire/sew-slm is public. Ask before uploading
  to it: a new upload changes the released model.
