# SEW-SLM

A small language model trained **only on Simple English Wikipedia**, that can
**call tools to look things up on Simple English Wikipedia** — so it can answer
about articles written or changed after it was trained.

- 13.8M parameters (6 layers, d=384, 6 heads, 512-token context, RoPE, RMSNorm, SwiGLU)
- 8,192-token byte-level BPE tokenizer, trained on the same corpus
- Pretraining takes about 26 minutes and fine-tuning about 9 minutes on a consumer GPU
  (AMD RX 7700 XT); it also runs on CPU, much more slowly
- **Try it in your browser:** https://flickwire.github.io/sew-slm/ (the model runs locally
  in the page; no server)
- On Hugging Face: https://huggingface.co/Flickwire/sew-slm (transformers + ONNX, with `agent.py`)

## Data: Simple English Wikipedia and nothing else

| Stage | Data |
|---|---|
| Tokenizer | Text of every article in the Simple English Wikipedia dump |
| Pretraining | The same text (~258k articles, ~77M tokens) |
| Tool-use fine-tuning | Conversations built from those articles (below), mixed 80/20 with pretraining text |

No other corpus, pretrained weights or teacher model is used. The fine-tuning
conversations need a few fixed English phrasings around the Wikipedia content —
question templates such as "What is {title}?" and the single refusal sentence
"I could not find an article about that in Simple English Wikipedia." Every fact
in them comes from a SEW article:

```
<|user|>What do you know about Lüdenscheid?<|end|>
<|assistant|><|call|>search: Lüdenscheid<|/call|>
<|result|>[1] Lüdenscheid: Lüdenscheid is a big town in the state of North Rhine-Westphalia in Germany. ...<|/result|>
Lüdenscheid is a big town in the state of North Rhine-Westphalia in Germany.<|end|>
```

The question names an article, the tool result is that article's text as the
tool returns it, and the answer is copied from the tool result. Loss is computed
only on the model's own tokens (tool calls and answers). The model therefore
learns to *look up and answer from the result*, not to recall from memory, which
is what lets it use information newer than its training data.

About 15% of the conversations teach failure handling: when search misses the article the
model reads it by exact title; when no article matches it says it could not find one; when a
tool call fails it says it could not reach Simple English Wikipedia.

## Results

| Evaluation | Article found | Answer copied from article | F1 |
|---|---|---|---|
| Offline, 200 random dump articles | 98% | 94% | 0.94 |
| Live, 30 articles created on simple.wikipedia.org **after** the dump (titles not in the training dump) | 93% | 93% | 0.89 |

Failure handling (offline, 200 questions each): when search misses the article, `read:` finds it
66% of the time (F1 0.63); for subjects with no article the model says it could not find one 84%
of the time; on tool errors it says it could not reach Simple English Wikipedia 100% of the time.

Training: pretraining reached val loss 2.86 after 6,000 steps at batch 64×512 (~197M tokens,
~2.5 passes over the corpus). Fine-tuning ran 2,000 steps; held-out conversation loss 0.028,
text val loss 2.93. Full numbers are in `eval_offline.json`, `eval_new_pages.json` and `PLAN.md`.

## Tools

| Call | Returns |
|---|---|
| `search: <query>` | Top 3 articles: title + first sentences |
| `read: <title>` | The opening paragraphs of one article |

The model emits `<|call|>tool: argument<|/call|>`. The agent loop
(`sewslm/chat.py`) stops generating there, runs the tool, appends
`<|result|>...<|/result|>`, and lets the model continue — up to 3 calls per question.

Two backends, in the model-independent `sew_tools` package, answer the same calls:
- `WikipediaAPI`: the live MediaWiki API at `simple.wikipedia.org` (default)
- `LocalWiki`: the extracted dump, used to build training data and for offline use

Live results go through the same text clean-up as the training data, so the
model sees the same style of text at inference as in training.

## Using the tools with other models

`sew_tools` needs only the Python standard library. It provides JSON Schema
definitions for `search` and `read` and a `dispatch()` function that runs them.

```python
from sew_tools import WikipediaAPI, openai_tools, anthropic_tools, dispatch

wiki = WikipediaAPI(user_agent="my-app/1.0 (https://example.org; me@example.org)")

# OpenAI-style function calling (also transformers apply_chat_template(tools=...), vLLM, Ollama)
tools = openai_tools()
# Anthropic Messages API
tools = anthropic_tools()

# When the model calls a tool:
result = dispatch(name, arguments, wiki)   # arguments: dict or JSON string -> JSON-serialisable dict
```

As an MCP server (Claude Desktop, Claude Code and other MCP clients):

```bash
pip install mcp
python -m sew_tools.mcp_server                                    # live site
python -m sew_tools.mcp_server --offline data/articles.jsonl      # local dump
claude mcp add simple-wikipedia -- python -m sew_tools.mcp_server # register with Claude Code
```

Each tool call makes a single API request. Results are cached for 10 minutes, and HTTP 429
responses are retried after the server's `Retry-After` delay (up to `max_wait`, 30 s by default).
Beyond that, the tool returns an error instead of hanging.

## Usage

```bash
pip install -r requirements.txt

# 1. Data
mkdir -p data/raw checkpoints
curl -L -o data/raw/simplewiki.xml.bz2 \
  https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2
python -m sewslm.extract data/raw/simplewiki.xml.bz2 data/articles.jsonl
python -m sewslm.tokenizer data/articles.jsonl data/tokenizer.json 8192
python -m sewslm.prepare  data/articles.jsonl data/tokenizer.json data/
python -m sewslm.make_sft data/articles.jsonl data/sft.jsonl 150000

# 2. Train (the commands used for the released model; ~26 + 9 minutes on an RX 7700 XT)
python -m sewslm.train --stage pretrain --out checkpoints/pretrain.pt \
  --batch 64 --accum 1 --lr 1.5e-3 --steps 6000
python -m sewslm.train --stage sft --init checkpoints/pretrain.pt --out checkpoints/sft.pt \
  --batch 64 --accum 1 --lr 5e-4 --warmup 50 --steps 2000

# All training/inference commands take --device auto|cuda|mps|cpu (auto picks a GPU if present).
# On CPU, use --max_minutes to cap the run time instead of a fixed --steps.

# 3. Chat (tools hit live Simple English Wikipedia)
python -m sewslm.chat --ckpt checkpoints/sft.pt
python -m sewslm.chat --ckpt checkpoints/sft.pt -q "What is a volcano?" --show-results
python -m sewslm.chat --ckpt checkpoints/sft.pt --offline data/articles.jsonl   # no network

# 4. Export for Hugging Face (transformers LlamaForCausalLM + tokenizer + agent.py + model card)
python -m sewslm.export_hf --ckpt checkpoints/sft.pt --out hf_export \
  --eval-json eval_offline.json eval_new_pages.json

# 5. Evaluate
python -m sewslm.evaluate --ckpt checkpoints/sft.pt --offline data/articles.jsonl -n 200 --out eval_offline.json
python -m sewslm.evaluate --ckpt checkpoints/sft.pt --new-pages 30 --out eval_new_pages.json  # created after the dump

# Tests (SEW_LIVE=1 also runs checks against the live site)
pip install pytest anyio mcp transformers
python -m pytest tests
```

### Training on an AMD GPU (ROCm on Windows)

The released model was trained on an AMD RX 7700 XT using AMD's ROCm PyTorch wheels for
Windows (ROCm 7.2.1, PyTorch 2.9.1, Python 3.12, in a project `.venv`). ROCm shows up in
PyTorch as `cuda`, so `--device auto` picks it with no code changes. bf16 autocast and fused
AdamW work.

```powershell
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"   # fast attention; without it ~34k vs ~125k tokens/s
$env:PYTHONUTF8 = "1"                               # scripts open files without an explicit encoding
```

`--compile 1` does not work there, because AMD's Windows build has no Triton.

Wikimedia rate-limits API clients without a descriptive `User-Agent`. Set your
own contact details with `SEW_TOOLS_USER_AGENT` or `WikipediaAPI(user_agent=...)`, per the
[Wikimedia User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy).

## In-browser demo

`web/` is a static React app that runs the 8-bit ONNX model (~14 MB) in the visitor's browser
with ONNX Runtime Web, and calls the Simple English Wikipedia API directly from the page.
`.github/workflows/pages.yml` builds it and deploys to https://flickwire.github.io/sew-slm/ on
pushes to `main` that touch `web/`. See [`web/README.md`](web/README.md) for building it and
regenerating the model files.

## Layout

```
sew_tools/        model-independent tools (standard library only)
  backends.py     WikipediaAPI (live) and LocalWiki (dump)
  schema.py       JSON Schema tool definitions, dispatch()
  mcp_server.py   MCP server
  textclean.py    text normalisation shared by the dump and the live API
sewslm/
  extract.py      dump -> clean plain-text articles (mwparserfromhell)
  tokenizer.py    BPE tokenizer training/loading
  prepare.py      articles -> train.bin / val.bin token files
  chat_format.py  special tokens, tool-call syntax
  make_sft.py     tool-use conversations built from SEW articles
  model.py        the transformer (with KV cache for generation)
  train.py        pretraining and tool-use fine-tuning
  tools.py        adapter from the SLM's <|call|> syntax to sew_tools
  chat.py         agent loop: generate -> tool call -> result -> answer
  evaluate.py     tool-use evaluation, including post-training articles
  export_hf.py    Hugging Face export with logit check
  export_onnx.py  ONNX export (with KV cache, plus an 8-bit copy) for the browser demo
hf_template/      agent.py and model card shipped with the Hugging Face export
web/              in-browser demo (React + ONNX Runtime Web), deployed to GitHub Pages
tests/
eval_*.json       evaluation results for the released model
PLAN.md           project plan, decisions and training log
```

## Limitations

A 13.8M-parameter model trained on 77M tokens writes simple but often unreliable
prose on its own. It is useful mainly as a *reader* of what the tool returns.
It answers single questions; it was not trained on multi-turn chat or on
questions that need reasoning across several articles.

## Licence and attribution

The model weights and the derived data are released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the licence of the
training data.

Trained on text from [Simple English Wikipedia](https://simple.wikipedia.org) by Wikipedia
contributors, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Source: `simplewiki-latest-pages-articles.xml.bz2` from https://dumps.wikimedia.org/simplewiki/
(newest revision 2026-11-02). Changes: wikitext was converted to plain text, and tool-use
conversations were built from it.

This project is not affiliated with or endorsed by the Wikimedia Foundation.
