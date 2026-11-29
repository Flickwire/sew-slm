"""Evaluate tool use.

  python -m sewslm.evaluate --ckpt checkpoints/sft.pt --offline data/articles.jsonl -n 200
      Questions about random dump articles, answered with the offline dump tool, plus the
      robustness scenarios below.
  python -m sewslm.evaluate --ckpt checkpoints/sft.pt --new-pages 30
      Questions about articles created on live Simple English Wikipedia AFTER the dump
      the model was trained on, answered with the live API.

Scenarios (offline):
  normal       ordinary lookups
  miss         search never returns the article; the model should read it by title instead
  nonexistent  plausible subjects with no article; the model should say it found nothing
  error        every tool call fails; the model should say it could not reach Wikipedia
"""
import argparse
import json
import random
import re

from sew_tools.backends import LocalWiki, RateLimited, WikipediaAPI
from sew_tools.textclean import first_sentences

from .chat import Agent
from .make_sft import ERROR_ANSWER, NO_ANSWER, article_ok, fake_subject, matches, subject_of


def f1(a, b):
    ta, tb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    if not ta or not tb:
        return 0.0
    same = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if same == 0:
        return 0.0
    p, r = same / len(ta), same / len(tb)
    return 2 * p * r / (p + r)


class MissWiki:
    """Search hides every article about the asked subject; read still works."""

    def __init__(self, wiki):
        self.wiki, self.subject = wiki, ""

    def search(self, query, n=3):
        hits = self.wiki.search(query, n + 3)
        return [h for h in hits if not matches(self.subject, h["title"])][:n]

    def read(self, title, max_chars=900):
        return self.wiki.read(title, max_chars)


class BrokenWiki:
    def search(self, query, n=3):
        raise RateLimited(60)

    def read(self, title, max_chars=900):
        raise ConnectionResetError()


def new_page_titles(api, n, since):
    data = api._get(action="query", list="recentchanges", rctype="new", rcnamespace=0,
                    rclimit=200, rcend=since, rcprop="title|timestamp")
    titles = [r["title"] for r in data["query"]["recentchanges"]]
    ok = []
    for i in range(0, len(titles), 20):
        ex, _, _ = api._extracts(titles[i:i + 20])
        ok += [(t, x) for t, x in ex.items() if len(x) > 80]
    return ok[:n]  # newest first


QUESTIONS = ["What is {s}?", "Tell me about {s}.", "What do you know about {s}?"]


def run_lookup(agent, items, rng):
    rows = []
    for title, text in items:
        q = rng.choice(QUESTIONS + (["Who was {s}?"] if " was " in text[:200] else [])).format(s=subject_of(title))
        if isinstance(agent.backend, MissWiki):
            agent.backend.subject = subject_of(title)
        ans, trace, _ = agent.ask(q)
        ref = first_sentences(text, 2)
        rows.append({"title": title, "question": q, "calls": [c for c, _ in trace], "answer": ans,
                     "reference": ref, "called": bool(trace),
                     "found": any(r.split("\n")[0].startswith(f"[1] {title}:") or r.startswith(f"{title}:")
                                  or f"] {title}:" in r for _, r in trace),
                     "f1": f1(ans, ref),
                     "copied": bool(ans) and ref.startswith(ans.rstrip(".")[:60])})
    n = len(rows) or 1
    return {"n": len(rows), "tool_called": sum(r["called"] for r in rows) / n,
            "article_found": sum(r["found"] for r in rows) / n,
            "answer_f1": sum(r["f1"] for r in rows) / n,
            "answer_copied_from_article": sum(r["copied"] for r in rows) / n}, rows


def run_expect(agent, questions, expected):
    rows = []
    for q in questions:
        ans, trace, _ = agent.ask(q)
        rows.append({"question": q, "calls": [c for c, _ in trace], "answer": ans, "ok": ans == expected})
    n = len(rows) or 1
    return {"n": len(rows), "tool_called": sum(bool(r["calls"]) for r in rows) / n,
            "expected_reply": sum(r["ok"] for r in rows) / n}, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/sft.pt")
    p.add_argument("--offline", default=None)
    p.add_argument("-n", type=int, default=100, help="questions per scenario")
    p.add_argument("--scenarios", default="normal,miss,nonexistent,error")
    p.add_argument("--new-pages", type=int, default=0)
    p.add_argument("--since", default="2026-11-03T00:00:00Z", help="dump date; only pages created after")
    p.add_argument("--exclude", default="data/articles.jsonl", help="skip new pages whose title is in the training dump")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rng = random.Random(a.seed)
    results = {}

    if a.new_pages:
        api = WikipediaAPI(max_wait=120)
        seen = set()
        if a.exclude:
            with open(a.exclude) as f:
                seen = {json.loads(line)["title"] for line in f}
        items = [it for it in new_page_titles(api, 4 * a.new_pages, a.since)
                 if it[0] not in seen and not it[0].startswith("List")][:a.new_pages]
        agent = Agent(a.ckpt, backend=api, verbose=False, device=a.device)
        results["new_pages"] = run_lookup(agent, items, rng)
    else:
        wiki = LocalWiki(a.offline)
        titles = [t for t in wiki.text if article_ok(t, wiki.text[t])]
        agent = Agent(a.ckpt, backend=wiki, verbose=False, device=a.device)
        for sc in a.scenarios.split(","):
            if sc in ("normal", "miss"):
                items = [(t, wiki.text[t]) for t in rng.sample(titles, a.n)]
                agent.backend = wiki if sc == "normal" else MissWiki(wiki)
                results[sc] = run_lookup(agent, items, rng)
            elif sc == "nonexistent":
                agent.backend = wiki
                qs = [rng.choice(QUESTIONS).format(s=fake_subject(wiki, rng, titles)) for _ in range(a.n)]
                results[sc] = run_expect(agent, qs, NO_ANSWER)
            elif sc == "error":
                agent.backend = BrokenWiki()
                qs = [rng.choice(QUESTIONS).format(s=subject_of(t)) for t in rng.sample(titles, a.n)]
                results[sc] = run_expect(agent, qs, ERROR_ANSWER)

    for sc, (summary, rows) in results.items():
        print(f"== {sc}: {json.dumps(summary)}")
        for r in rows[:4]:
            print(f"  Q: {r['question']}\n    calls: {r['calls']}\n    A: {r['answer'][:200]}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({k: {"summary": s, "examples": r} for k, (s, r) in results.items()}, f,
                      indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
