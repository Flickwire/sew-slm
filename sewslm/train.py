"""Train the model.

Stage 1 (pretraining on Simple English Wikipedia text):
  python -m sewslm.train --stage pretrain --out checkpoints/pretrain.pt
Stage 2 (tool-use fine-tuning on conversations built from SEW articles,
mixed with pretraining text so the model keeps its language ability):
  python -m sewslm.train --stage sft --init checkpoints/pretrain.pt --out checkpoints/sft.pt
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from .device import autocast, pick_device, setup
from .model import GPT, GPTConfig
from .tokenizer import load as load_tok


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=None)
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--ctx_len", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--max_minutes", type=float, default=0, help="stop early (schedule is time-based if set)")
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--sft_text_frac", type=float, default=0.2)
    p.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads (CPU only)")
    p.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, cuda:1, mps, cpu")
    p.add_argument("--compile", type=int, default=0, help="torch.compile the model (CUDA only)")
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class TextData:
    def __init__(self, path, ctx):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx = ctx

    def batch(self, bs, rng):
        ix = rng.integers(0, len(self.data) - self.ctx - 1, bs)
        x = np.stack([self.data[i:i + self.ctx + 1].astype(np.int64) for i in ix])
        t = torch.from_numpy(x)
        return t[:, :-1], t[:, 1:], torch.ones(bs, self.ctx, dtype=torch.bool)


class SFTData:
    """Packs tokenized conversations into fixed-length rows with a loss mask."""

    def __init__(self, path, tok, ctx, eot_id):
        self.rows = []
        cur, curm = [], []
        with open(path) as f:
            for line in f:
                segs = json.loads(line)["segments"]
                ids, mask = [], []
                for text, train in segs:
                    e = tok.encode(text).ids
                    ids += e
                    mask += [train] * len(e)
                ids.append(eot_id)
                mask.append(False)
                if len(ids) > ctx + 1:
                    continue
                if len(cur) + len(ids) > ctx + 1:
                    self._flush(cur, curm, ctx, eot_id)
                    cur, curm = [], []
                cur += ids
                curm += mask
        self._flush(cur, curm, ctx, eot_id)
        print(f"SFT rows: {len(self.rows)}")

    def _flush(self, ids, mask, ctx, pad):
        if not ids:
            return
        n = ctx + 1 - len(ids)
        self.rows.append((np.array(ids + [pad] * n, dtype=np.int64), np.array(mask + [False] * n)))

    def batch(self, bs, rng):
        ix = rng.integers(0, len(self.rows), bs)
        x = torch.from_numpy(np.stack([self.rows[i][0] for i in ix]))
        m = torch.from_numpy(np.stack([self.rows[i][1] for i in ix]))
        return x[:, :-1], x[:, 1:], m[:, 1:]


def main():
    a = get_args()
    device = pick_device(a.device)
    setup(device, a.threads)
    print(f"device: {device}")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tok = load_tok(os.path.join(a.data, "tokenizer.json"))

    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        cfg = GPTConfig(**ck["config"])
        model = GPT(cfg)
        model.load_state_dict(ck["model"])
    else:
        cfg = GPTConfig(vocab_size=tok.get_vocab_size(), n_layer=a.n_layer, n_head=a.n_head,
                        d_model=a.d_model, ctx_len=a.ctx_len)
        model = GPT(cfg)
    print(f"params: {model.num_params() / 1e6:.2f}M  config: {cfg}")
    model.to(device)
    fwd = torch.compile(model) if a.compile and device.type == "cuda" else model

    text_train = TextData(os.path.join(a.data, "train.bin"), cfg.ctx_len)
    text_val = TextData(os.path.join(a.data, "val.bin"), cfg.ctx_len)
    sft = None
    if a.stage == "sft":
        sft = SFTData(os.path.join(a.data, "sft.jsonl"), tok, cfg.ctx_len, tok.token_to_id("<|endoftext|>"))
        n_val = max(16, len(sft.rows) // 100)
        sft_val = SFTData.__new__(SFTData)
        sft_val.rows = sft.rows[:n_val]
        sft.rows = sft.rows[n_val:]

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")

    def lr_at(progress, step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * cos)

    def to_dev(b):
        return tuple(t.to(device, non_blocking=True) for t in b)

    def get_batch(train=True):
        if sft is None:
            return to_dev((text_train if train else text_val).batch(a.batch, rng))
        if train and rng.random() < a.sft_text_frac:
            return to_dev(text_train.batch(a.batch, rng))
        return to_dev((sft if train else sft_val).batch(a.batch, rng))

    @torch.no_grad()
    def evaluate(n=8):
        model.eval()
        out = {}
        sources = {"text": text_val} if sft is None else {"text": text_val, "sft": sft_val}
        for k, src in sources.items():
            ls = []
            for _ in range(n):
                x, y, m = to_dev(src.batch(a.batch, rng))
                with autocast(device, bool(a.bf16)):
                    _, loss = fwd(x, y, m)
                ls.append(loss.item())
            out[k] = sum(ls) / len(ls)
        model.train()
        return out

    def save(step, metrics):
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "config": cfg.to_dict(), "step": step,
                    "stage": a.stage, "metrics": metrics}, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)

    t0 = time.time()
    tokens = 0
    step = 0
    model.train()
    while True:
        elapsed = (time.time() - t0) / 60
        progress = elapsed / a.max_minutes if a.max_minutes else step / a.steps
        if progress >= 1.0 or (not a.max_minutes and step >= a.steps):
            break
        lr = lr_at(progress, step)
        for g in opt.param_groups:
            g["lr"] = lr
        tot = 0.0
        for _ in range(a.accum):
            x, y, m = get_batch()
            with autocast(device, bool(a.bf16)):
                _, loss = fwd(x, y, m)
            (loss / a.accum).backward()
            tot += loss.item() / a.accum
            tokens += x.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 25 == 0:
            dt = time.time() - t0
            print(f"step {step} loss {tot:.3f} lr {lr:.2e} tok {tokens / 1e6:.1f}M "
                  f"{tokens / dt:.0f} tok/s {dt / 60:.1f}min", flush=True)
        if step % a.eval_every == 0:
            ev = evaluate()
            print(f"eval step {step}: {ev}", flush=True)
            save(step, ev)
    ev = evaluate(16)
    print(f"final eval step {step}: {ev}  tokens {tokens / 1e6:.1f}M", flush=True)
    save(step, ev)


if __name__ == "__main__":
    main()
