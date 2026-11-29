"""Evaluate tool use.

  python -m sewslm.evaluate --ckpt checkpoints/sft.pt --offline data/articles.jsonl -n 200
      Questions about random articles, answered with the offline dump tool.
  python -m sewslm.evaluate --ckpt checkpoints/sft.pt --new-pages 20
      Questions about articles created on live Simple English Wikipedia AFTER the
      dump the model was trained on, answered with the live API.

Metrics: did the model call a tool, did the call find the article, and how much
of the answer is copied from the article's opening (token-level F1, and whether
the answer exactly equals the start of the article's opening sentence(s)).
"""
import argparse
import json
import random
import re

from .chat import Agent
from .make_sft import subject_of
from sew_tools.backends import LocalWiki, WikipediaAPI
from sew_tools.textclean import first_sentences


def f1(a, b):
    ta, tb = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    if not ta or not tb:
        return 0.0
    common = {}
    for w in ta:
        common[w] = min(ta.count(w), tb.count(w))
    same = sum(common.values())
    if same == 0:
        return 0.0
    p, r = same / len(ta), same / len(tb)
    return 2 * p * r / (p + r)


def new_page_titles(api, n, since):
    data = api._get(action="query", list="recentchanges", rctype="new", rcnamespace=0,
                    rclimit=200, rcend=since, rcprop="title|timestamp")
    titles = [r["title"] for r in data["query"]["recentchanges"]]
    ok = []
    for i in range(0, len(titles), 20):
        ex, _, _ = api._extracts(titles[i:i + 20])
        ok += [(t, x) for t, x in ex.items() if len(x) > 80]
    return ok[:n]  # newest first


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/sft.pt")
    p.add_argument("--offline", default=None)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--new-pages", type=int, default=0)
    p.add_argument("--since", default="2026-11-03T00:00:00Z", help="dump date; only pages created after")
    p.add_argument("--exclude", default="data/articles.jsonl", help="skip new pages whose title is in the training dump")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rng = random.Random(a.seed)

    if a.new_pages:
        backend = WikipediaAPI()
        seen = set()
        if a.exclude:
            with open(a.exclude) as f:
                seen = {json.loads(line)["title"] for line in f}
        items = [it for it in new_page_titles(backend, 4 * a.new_pages, a.since)
                 if it[0] not in seen and not it[0].startswith("List")][:a.new_pages]
    else:
        backend = LocalWiki(a.offline)
        titles = [t for t in backend.text if len(backend.text[t]) > 300 and not t.startswith("List")]
        items = [(t, backend.text[t]) for t in rng.sample(titles, a.n)]

    agent = Agent(a.ckpt, backend=backend, verbose=False)
    rows, called, found, f1s, exact = [], 0, 0, [], 0
    for title, text in items:
        q = rng.choice(["What is {s}?", "Tell me about {s}.", "Who was {s}?" if " was " in text[:200] else "What is {s}?"]
                       ).format(s=subject_of(title))
        ans, trace, _ = agent.ask(q)
        ref = first_sentences(text, 2)
        called += bool(trace)
        found += any(title in r for _, r in trace)
        f1s.append(f1(ans, ref))
        exact += bool(ans) and ref.startswith(ans.rstrip(".")[:60])
        rows.append({"title": title, "question": q, "calls": [c for c, _ in trace], "answer": ans, "reference": ref})
    n = len(items)
    summary = {"n": n, "tool_called": called / n, "article_found": found / n,
               "answer_f1": sum(f1s) / n, "answer_copied_from_article": exact / n}
    print(json.dumps(summary, indent=2))
    for r in rows[:8]:
        print(f"\nQ: {r['question']}\n  calls: {r['calls']}\n  A: {r['answer']}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "examples": rows}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
