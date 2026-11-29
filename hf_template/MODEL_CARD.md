---
license: cc-by-sa-4.0
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- tool-use
- wikipedia
- simple-english
- small-language-model
- from-scratch
---

# SEW-SLM

A {{N_PARAMS}}-parameter language model trained from scratch **only on Simple English
Wikipedia**. It is fine-tuned to **look things up on Simple English Wikipedia with tool
calls**, so it can answer about articles written or changed after it was trained.

Code, training pipeline and model-independent tools: https://github.com/Flickwire/sew-slm

## Quick start

```bash
pip install torch transformers
git clone https://huggingface.co/Flickwire/sew-slm && cd sew-slm
python agent.py -v "What is a volcano?"    # uses a GPU if available (--device cpu to force CPU)
```

`agent.py` runs the tool loop against the live site (simple.wikipedia.org); add
`--offline articles.jsonl` to use a local dump instead. Plain `generate()` works too, but
it only *writes* the tool call. Something has to run it and append the result, which is what
`agent.py` does.

## Tool-call format

```
<|user|>What is a volcano?<|end|><|assistant|><|call|>search: volcano<|/call|><|result|>[1] Volcano: A volcano is a mountain ...
[2] ...<|/result|>A volcano is a mountain that has lava ...<|end|>
```

| Call | Result |
|---|---|
| `search: <query>` | Top 3 articles, each `[n] Title: opening sentences` |
| `read: <title>` | `Title: opening paragraphs` of one article |

Stop generation on `<|/call|>`, `<|end|>` or `<|endoftext|>` (already set in
`generation_config.json`). The tokenizer's chat template renders standard messages, with
assistant `tool_calls` (`{"function": {"name": "search", "arguments": {"query": "..."}}}`) and
`role: "tool"` results, into this format.

## Browser / ONNX

`onnx/model.onnx` (full precision) and `onnx/model_quantized.onnx` (8-bit weights, about 14 MB)
use the transformers.js layout with KV cache, so the model runs in the browser on WASM or
WebGPU. On real tool-use conversations the 8-bit model picks the same next token as the full
model 99.9% of the time.

## Training

| | |
|---|---|
| Architecture | Llama-style decoder: {{N_LAYER}} layers, d_model {{D_MODEL}}, {{N_HEAD}} heads, RoPE, RMSNorm, SwiGLU, tied embeddings |
| Context | {{CTX}} tokens during training |
| Tokenizer | {{VOCAB}}-token byte-level BPE, trained on the same corpus |
| Pretraining data | Simple English Wikipedia dump (newest revision {{DUMP_DATE}}): ~258k articles, ~77M tokens, converted to plain text |
| Fine-tuning data | 150k tool-use conversations built from the same articles, mixed 80/20 with pretraining text |
| Compute | One AMD Radeon RX 7700 XT (ROCm): 26 min pretraining (6,000 steps at batch 64×512, ~197M tokens), 9 min fine-tuning (2,000 steps at batch 64) |

No other corpus, pretrained weights or teacher model was used. The fine-tuning
conversations add a small amount of fixed scaffolding around the Wikipedia content:
question templates (for example "What is {title}?") and one refusal sentence. Every fact
in them comes from a Simple English Wikipedia article. The answer is always copied from the
tool result, and loss is computed only on the model's own tokens, so the model learns to
answer from what the tool returns rather than from memory.

About 15% of the conversations teach failure handling: reading an article by title when
search misses it, saying it found nothing when no article matches, and saying it could not
reach Wikipedia when a tool call fails.

## Evaluation

{{EVAL}}

- *Tool called*: the model made at least one tool call.
- *Article found*: one of its calls returned the article the question was about.
- *Answer copied from article*: the answer matches the start of that article's opening text.
- *Answer F1*: word-overlap F1 between the answer and the article's first two sentences.
- *Gave the expected reply*: the exact "could not find" or "could not reach" sentence the model was trained to give.

## Limitations

- At this size the model is mainly a *reader* of what the tool returns. On its own it
  writes simple but often inaccurate text. Do not rely on it for facts without a tool result.
- It handles single questions of the form "what/who/where is X" or "tell me (more) about X". It
  was not trained on multi-turn chat or on questions that need reasoning across several articles.
- Answers are only as accurate as the Simple English Wikipedia article it retrieves.

## Licence and attribution

The model is released under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the licence of its
training data.

Trained on text from [Simple English Wikipedia](https://simple.wikipedia.org) by Wikipedia
contributors, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Source:
`simplewiki-latest-pages-articles.xml.bz2` from https://dumps.wikimedia.org/simplewiki/ (newest
revision {{DUMP_DATE}}). Changes: wikitext was converted to plain text (templates, tables,
references and some sections removed), and tool-use conversations were built from it.

This project is not affiliated with or endorsed by the Wikimedia Foundation.
"Wikipedia" is a trademark of the Wikimedia Foundation.
