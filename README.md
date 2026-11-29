# SEW-SLM

A small language model trained **only on Simple English Wikipedia**, that can
**call tools to look things up on Simple English Wikipedia** — so it can answer
about articles written or changed after it was trained.

- ~14M parameters (6 layers, d=384, 6 heads, 512-token context, RoPE, RMSNorm, SwiGLU)
- 8,192-token byte-level BPE tokenizer, trained on the same corpus
- Trains on CPU (no GPU needed); the whole pipeline runs in a few hours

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

# 2. Train (times are for a 4-core CPU; use --steps instead of --max_minutes for a fixed length)
python -m sewslm.train --stage pretrain --out checkpoints/pretrain.pt --lr 1.5e-3 --max_minutes 180
python -m sewslm.train --stage sft --init checkpoints/pretrain.pt --out checkpoints/sft.pt \
  --lr 5e-4 --warmup 50 --max_minutes 60

# All training/inference commands take --device auto|cuda|mps|cpu (auto picks a GPU if present).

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

Wikimedia rate-limits API clients without a descriptive `User-Agent`. Set your
own contact details with `SEW_TOOLS_USER_AGENT` or `WikipediaAPI(user_agent=...)`, per the
[Wikimedia User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy).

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
hf_template/      agent.py and model card shipped with the Hugging Face export
tests/
```

## Limitations

A 14M-parameter model trained on 77M tokens writes simple but often unreliable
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
