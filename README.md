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

## Tools

| Call | Returns |
|---|---|
| `search: <query>` | Top 3 articles: title + first sentences |
| `read: <title>` | The opening paragraphs of one article |

The model emits `<|call|>tool: argument<|/call|>`. The agent loop
(`sewslm/chat.py`) stops generating there, runs the tool, appends
`<|result|>...<|/result|>`, and lets the model continue — up to 3 calls per question.

Two backends answer the same calls:
- `WikipediaAPI` — the live MediaWiki API at `simple.wikipedia.org` (default)
- `LocalWiki` — the extracted dump, used to build training data and offline

Live results go through the same text clean-up as the training data, so the
model sees the same style of text at inference as in training.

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

# 3. Chat (tools hit live Simple English Wikipedia)
python -m sewslm.chat --ckpt checkpoints/sft.pt
python -m sewslm.chat --ckpt checkpoints/sft.pt -q "What is a volcano?" --show-results
python -m sewslm.chat --ckpt checkpoints/sft.pt --offline data/articles.jsonl   # no network

# 4. Evaluate
python -m sewslm.evaluate --ckpt checkpoints/sft.pt --offline data/articles.jsonl -n 200
python -m sewslm.evaluate --ckpt checkpoints/sft.pt --new-pages 30   # articles created after the dump
```

Wikimedia rate-limits API clients without a descriptive `User-Agent`; set your
own contact details with `WikipediaAPI(user_agent=...)` per the
[Wikimedia User-Agent policy](https://meta.wikimedia.org/wiki/User-Agent_policy).

## Layout

```
sewslm/
  extract.py      dump -> clean plain-text articles (mwparserfromhell)
  textclean.py    text normalisation shared by the dump and the live API
  tokenizer.py    BPE tokenizer training/loading
  prepare.py      articles -> train.bin / val.bin token files
  chat_format.py  special tokens, tool-call syntax
  make_sft.py     tool-use conversations built from SEW articles
  model.py        the transformer (with KV cache for generation)
  train.py        pretraining and tool-use fine-tuning
  tools.py        search/read tools: live API and offline dump
  chat.py         agent loop: generate -> tool call -> result -> answer
  evaluate.py     tool-use evaluation, including post-training articles
```

## Limitations

A 14M-parameter model trained on 77M tokens writes simple but often unreliable
prose on its own. It is useful mainly as a *reader* of what the tool returns.
It answers single questions; it was not trained on multi-turn chat or on
questions that need reasoning across several articles.
