"""Chat with the model. Tool calls are executed against live Simple English Wikipedia.

  python -m sewslm.chat --ckpt checkpoints/sft.pt                # interactive
  python -m sewslm.chat --ckpt checkpoints/sft.pt -q "What is a volcano?"
  python -m sewslm.chat --ckpt checkpoints/sft.pt --offline data/articles.jsonl   # use the dump instead
"""
import argparse
import sys

import torch

from .chat_format import (ASSISTANT, CALL, END, END_CALL, END_OF_TEXT, END_RESULT, RESULT,
                          USER, parse_call)
from .device import autocast, pick_device
from .model import GPT, GPTConfig
from .tokenizer import load as load_tok
from .tools import LocalWiki, WikipediaAPI, run_tool


class Agent:
    def __init__(self, ckpt, tokenizer="data/tokenizer.json", backend=None, temperature=0.0,
                 top_k=20, max_new=200, max_calls=3, verbose=True, device="auto"):
        ck = torch.load(ckpt, map_location="cpu")
        self.device = pick_device(device)
        self.model = GPT(GPTConfig(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        self.tok = load_tok(tokenizer)
        self.backend = backend or WikipediaAPI()
        self.t, self.k, self.max_new, self.max_calls = temperature, top_k, max_new, max_calls
        self.verbose = verbose
        self.ids = {s: self.tok.token_to_id(s) for s in (END, END_CALL, END_OF_TEXT, CALL)}

    def _enc(self, s):
        return self.tok.encode(s).ids

    def _fwd(self, toks, caches):
        with autocast(self.device, bf16=self.device.type == "cuda"):
            return self.model(torch.tensor([toks], device=self.device), kv_caches=caches)

    @torch.no_grad()
    def _generate(self, ids, stop_ids):
        """Generate until a stop token. Returns (new_ids, stop_id)."""
        ctx = self.model.cfg.ctx_len
        caches = [{} for _ in self.model.blocks]
        window = ids[-ctx:]
        logits, _ = self._fwd(window, caches)
        pos = len(window)
        out = []
        for _ in range(self.max_new):
            lg = logits[0, -1].float()
            if self.t <= 0:
                nxt = int(lg.argmax())
            else:
                v, ix = torch.topk(lg / self.t, self.k)
                nxt = int(ix[torch.multinomial(torch.softmax(v, -1), 1)])
            out.append(nxt)
            if nxt in stop_ids:
                return out, nxt
            pos += 1
            if pos >= ctx * 2 - 1:  # rope cache limit: re-encode the recent window
                window = (ids + out)[-ctx:]
                caches = [{} for _ in self.model.blocks]
                logits, _ = self._fwd(window, caches)
                pos = len(window)
            else:
                logits, _ = self._fwd([nxt], caches)
        return out, None

    def ask(self, question, history_ids=None):
        ids = list(history_ids or []) + self._enc(USER + question + END + ASSISTANT)
        stops = {self.ids[END], self.ids[END_CALL], self.ids[END_OF_TEXT]}
        trace = []
        for _ in range(self.max_calls + 1):
            new, stop = self._generate(ids, stops)
            ids += new
            text = self.tok.decode(new, skip_special_tokens=False)
            if stop == self.ids[END_CALL] and CALL in text:
                call = text.split(CALL, 1)[1].replace(END_CALL, "")
                parsed = parse_call(call)
                result = run_tool(self.backend, *parsed) if parsed else "Unknown tool."
                trace.append((call.strip(), result))
                if self.verbose:
                    print(f"  [tool] {call.strip()}", file=sys.stderr)
                ids += self._enc(RESULT + result + END_RESULT)
                continue
            answer = self.tok.decode([i for i in new if i not in stops], skip_special_tokens=True)
            if stop != self.ids[END]:
                ids += [self.ids[END]]
            return answer.strip(), trace, ids
        ids += self._enc(END)
        return "(stopped: too many tool calls)", trace, ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/sft.pt")
    p.add_argument("--tokenizer", default="data/tokenizer.json")
    p.add_argument("--offline", default=None, help="path to articles.jsonl to use instead of the live API")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("-q", "--question", default=None)
    p.add_argument("--show-results", action="store_true")
    p.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps, cpu")
    a = p.parse_args()
    backend = LocalWiki(a.offline) if a.offline else WikipediaAPI()
    agent = Agent(a.ckpt, a.tokenizer, backend, temperature=a.temperature, device=a.device)

    def one(q, hist=None):
        ans, trace, ids = agent.ask(q, hist)
        if a.show_results:
            for c, r in trace:
                print(f"--- {c}\n{r}\n---", file=sys.stderr)
        print(ans)
        return ids

    if a.question:
        one(a.question)
        return
    print("Ask a question (Ctrl-D to quit).")
    for line in sys.stdin:
        q = line.strip()
        if q:
            one(q)  # each question is answered independently (the model is trained single-turn)


if __name__ == "__main__":
    main()
