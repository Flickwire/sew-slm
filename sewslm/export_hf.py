"""Export a checkpoint as a Hugging Face `transformers` model (LlamaForCausalLM).

  python -m sewslm.export_hf --ckpt checkpoints/sft.pt --out hf_export [--eval-json eval.json]

Writes safetensors weights, config, tokenizer with a chat template, generation config,
a standalone tool-use agent (agent.py + sew_tools/) and the model card (README.md).
The export is checked by comparing logits with the original model.
"""
import argparse
import json
import os
import shutil

import torch

from .chat_format import ASSISTANT, CALL, END, END_CALL, END_OF_TEXT, END_RESULT, RESULT, SPECIAL_TOKENS, USER
from .model import GPT, GPTConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Renders the same token format the model was fine-tuned on. Messages follow the standard
# transformers layout: assistant messages may carry `tool_calls`; tool output uses role "tool".
CHAT_TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'user' -%}"
    "{{ '" + USER + "' + m['content'] + '" + END + "' }}"
    "{%- elif m['role'] == 'assistant' -%}"
    "{%- if loop.index0 == 0 or messages[loop.index0 - 1]['role'] != 'tool' -%}{{ '" + ASSISTANT + "' }}{%- endif -%}"
    "{%- for tc in m.get('tool_calls', []) -%}"
    "{%- set f = tc['function'] if 'function' in tc else tc -%}"
    "{%- set a = f['arguments'] -%}"
    "{%- if a is mapping -%}{%- set a = a.get('query', a.get('title', '')) -%}{%- endif -%}"
    "{{ '" + CALL + "' + f['name'] + ': ' + a + '" + END_CALL + "' }}"
    "{%- endfor -%}"
    "{%- if m.get('content') -%}{{ m['content'] + '" + END + "' }}{%- endif -%}"
    "{%- elif m['role'] == 'tool' -%}"
    "{{ '" + RESULT + "' + m['content'] + '" + END_RESULT + "' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt and messages[-1]['role'] == 'user' -%}{{ '" + ASSISTANT + "' }}{%- endif -%}"
)


def interleaved_to_half(w, n_head):
    """Reorder q/k projection rows from interleaved RoPE pairs to the rotate-half layout."""
    out_f, in_f = w.shape
    hd = out_f // n_head
    perm = list(range(0, hd, 2)) + list(range(1, hd, 2))
    return w.view(n_head, hd, in_f)[:, perm, :].reshape(out_f, in_f)


def convert(ckpt_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = GPTConfig(**ck["config"])
    ours = GPT(cfg)
    ours.load_state_dict(ck["model"])
    ours.eval()
    sd = ck["model"]
    C, H = cfg.d_model, cfg.n_head
    hidden = sd["blocks.0.mlp.w1.weight"].shape[0]
    hf_cfg = LlamaConfig(
        vocab_size=cfg.vocab_size, hidden_size=C, intermediate_size=hidden,
        num_hidden_layers=cfg.n_layer, num_attention_heads=H, num_key_value_heads=H,
        head_dim=C // H, max_position_embeddings=2 * cfg.ctx_len, rms_norm_eps=1e-6,
        rope_theta=10000.0, hidden_act="silu", attention_bias=False, mlp_bias=False,
        tie_word_embeddings=True, torch_dtype="float32",
    )
    hf_cfg.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
    hf = LlamaForCausalLM(hf_cfg)
    new = {"model.embed_tokens.weight": sd["emb.weight"], "model.norm.weight": sd["norm.weight"]}
    for i in range(cfg.n_layer):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        wq, wk, wv = sd[p + "attn.qkv.weight"].split(C, dim=0)
        new[q + "self_attn.q_proj.weight"] = interleaved_to_half(wq, H)
        new[q + "self_attn.k_proj.weight"] = interleaved_to_half(wk, H)
        new[q + "self_attn.v_proj.weight"] = wv
        new[q + "self_attn.o_proj.weight"] = sd[p + "attn.proj.weight"]
        new[q + "mlp.gate_proj.weight"] = sd[p + "mlp.w1.weight"]
        new[q + "mlp.up_proj.weight"] = sd[p + "mlp.w3.weight"]
        new[q + "mlp.down_proj.weight"] = sd[p + "mlp.w2.weight"]
        new[q + "input_layernorm.weight"] = sd[p + "n1.weight"]
        new[q + "post_attention_layernorm.weight"] = sd[p + "n2.weight"]
    new["lm_head.weight"] = sd["emb.weight"]
    missing, unexpected = hf.load_state_dict({k: v.contiguous() for k, v in new.items()}, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    assert not missing and not unexpected, (missing, unexpected)
    hf.eval()
    return ours, hf, cfg, ck


@torch.no_grad()
def check_logits(ours, hf, cfg, n=2, T=None):
    T = T or cfg.ctx_len
    x = torch.randint(0, cfg.vocab_size, (n, T))
    a, _ = ours(x, x)
    b = hf(x).logits
    return (a - b).abs().max().item()


def make_tokenizer(tok_path):
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=tok_path, eos_token=END_OF_TEXT, pad_token=END_OF_TEXT,
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t != END_OF_TEXT],
        model_max_length=1024, clean_up_tokenization_spaces=False)
    tok.chat_template = CHAT_TEMPLATE
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out", default="hf_export")
    ap.add_argument("--eval-json", nargs="*", default=[], help="evaluate.py --out files to quote in the card")
    ap.add_argument("--dump-date", default="2026-11-02")
    a = ap.parse_args()

    from transformers import GenerationConfig

    ours, hf, cfg, ck = convert(a.ckpt)
    diff = check_logits(ours, hf, cfg)
    print(f"max |logit diff| original vs transformers: {diff:.2e}")
    assert diff < 1e-3, "conversion mismatch"

    os.makedirs(a.out, exist_ok=True)
    hf.save_pretrained(a.out, safe_serialization=True)
    tok = make_tokenizer(a.tokenizer)
    tok.save_pretrained(a.out)
    stop = [tok.convert_tokens_to_ids(t) for t in (END, END_CALL, END_OF_TEXT)]
    GenerationConfig(eos_token_id=stop, pad_token_id=tok.pad_token_id, do_sample=False,
                     max_new_tokens=200).save_pretrained(a.out)

    # standalone agent + tools
    shutil.copy(os.path.join(ROOT, "hf_template", "agent.py"), os.path.join(a.out, "agent.py"))
    dst = os.path.join(a.out, "sew_tools")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(os.path.join(ROOT, "sew_tools"), dst, ignore=shutil.ignore_patterns("__pycache__"))

    evals = {}
    for p in a.eval_json:
        with open(p) as f:
            evals[os.path.basename(p)] = json.load(f)
    with open(os.path.join(ROOT, "hf_template", "MODEL_CARD.md")) as f:
        card = f.read()
    n_params = sum(p.numel() for p in ours.parameters())
    card = (card.replace("{{N_PARAMS}}", f"{n_params / 1e6:.1f}M")
                .replace("{{N_LAYER}}", str(cfg.n_layer)).replace("{{D_MODEL}}", str(cfg.d_model))
                .replace("{{N_HEAD}}", str(cfg.n_head)).replace("{{CTX}}", str(cfg.ctx_len))
                .replace("{{VOCAB}}", str(cfg.vocab_size)).replace("{{DUMP_DATE}}", a.dump_date)
                .replace("{{EVAL}}", render_evals(evals)))
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(card)
    print(f"exported to {a.out}")


def render_evals(evals):
    """Tables from evaluate.py --out files (scenario -> {summary, examples})."""
    if not evals:
        return "_Not yet evaluated._"
    look, expect = [], []
    names = {"normal": "Random articles from the training dump (offline tool)",
             "new_pages": "Articles created after the training dump (live tool)",
             "miss": "Search never returns the article (should read it by title)",
             "nonexistent": "No such article (should say it found nothing)",
             "error": "Every tool call fails (should say it could not reach Wikipedia)"}
    for data in evals.values():
        for sc, v in data.items():
            s = v["summary"]
            if "article_found" in s:
                look.append(f"| {names.get(sc, sc)} | {s['n']} | {s['tool_called']:.0%} | {s['article_found']:.0%} | "
                            f"{s['answer_copied_from_article']:.0%} | {s['answer_f1']:.2f} |")
            else:
                expect.append(f"| {names.get(sc, sc)} | {s['n']} | {s['tool_called']:.0%} | {s['expected_reply']:.0%} |")
    out = []
    if look:
        out += ["| Lookup questions | Questions | Tool called | Article found | Answer copied from article | Answer F1 |",
                "|---|---|---|---|---|---|"] + look
    if expect:
        out += ["", "| Failure handling | Questions | Tool called | Gave the expected reply |", "|---|---|---|---|"] + expect
    return "\n".join(out)

if __name__ == "__main__":
    main()
