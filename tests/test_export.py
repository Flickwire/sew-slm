import pytest

pytest.importorskip("transformers")
import torch  # noqa: E402

from sewslm import tokenizer as tokmod  # noqa: E402
from sewslm.export_hf import check_logits, convert, make_tokenizer  # noqa: E402
from sewslm.model import GPT, GPTConfig  # noqa: E402


@pytest.fixture
def tiny(tmp_path, articles_path):
    tok_path = str(tmp_path / "tok.json")
    tokmod.train(articles_path, tok_path, vocab_size=300)
    cfg = GPTConfig(vocab_size=300, n_layer=2, n_head=2, d_model=32, ctx_len=64)
    torch.manual_seed(0)
    m = GPT(cfg)
    ck = str(tmp_path / "m.pt")
    torch.save({"model": m.state_dict(), "config": cfg.to_dict()}, ck)
    return ck, tok_path


def test_llama_conversion_matches(tiny):
    ck, _ = tiny
    ours, hf, cfg, _ = convert(ck)
    assert check_logits(ours, hf, cfg) < 1e-4


def test_chat_template_matches_training_format(tiny):
    _, tok_path = tiny
    tok = make_tokenizer(tok_path)
    msgs = [{"role": "user", "content": "What is a volcano?"},
            {"role": "assistant", "tool_calls": [{"type": "function",
                                                  "function": {"name": "search", "arguments": {"query": "volcano"}}}]},
            {"role": "tool", "content": "[1] Volcano: A volcano is a mountain."},
            {"role": "assistant", "content": "A volcano is a mountain."}]
    assert tok.apply_chat_template(msgs, tokenize=False) == (
        "<|user|>What is a volcano?<|end|><|assistant|><|call|>search: volcano<|/call|>"
        "<|result|>[1] Volcano: A volcano is a mountain.<|/result|>A volcano is a mountain.<|end|>")
    assert tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True).endswith("<|assistant|>")
