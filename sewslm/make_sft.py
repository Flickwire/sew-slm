"""Build tool-use training conversations from Simple English Wikipedia articles.

Every fact in every example comes from a SEW article: the question names an
article, the tool result is that article's text (as the LocalWiki tool returns
it), and the answer is copied from the tool result. The model thereby learns to
look things up and answer from what the tool returns, not from memory.

Usage: python -m sewslm.make_sft data/articles.jsonl data/sft.jsonl [n_examples]
"""
import json
import random
import re
import sys

from .chat_format import (ASSISTANT, END, END_RESULT, RESULT, USER, format_call,
                          format_read_result, format_search_results)
from sew_tools.backends import LocalWiki
from sew_tools.textclean import first_sentences

WHAT = ["What is {s}?", "What is {s}", "what is {s}?", "What are {s}?", "Can you tell me what {s} is?",
        "Explain {s}.", "What does {s} mean?", "Define {s}.", "{s}?", "Tell me about {s}.",
        "What do you know about {s}?", "Give me information about {s}.", "I want to know about {s}."]
WHO = ["Who is {s}?", "Who was {s}?", "who was {s}", "Tell me about {s}.", "Who is {s}",
       "What do you know about {s}?", "Can you tell me who {s} was?", "{s}?"]
WHERE = ["Where is {s}?", "Tell me about {s}.", "What is {s}?", "where is {s}", "What do you know about {s}?"]
MORE = ["Tell me more about {s}.", "Describe {s} in detail.", "Give me a detailed explanation of {s}.",
        "Can you explain {s} in more detail?", "Write a few sentences about {s}.",
        "I need a longer answer about {s}.", "Read the article about {s}."]

PERSON_RE = re.compile(r"\b(was|is) an? ([A-Z][a-z]+ )*(actor|actress|singer|politician|writer|player|footballer|"
                       r"musician|artist|painter|scientist|author|poet|composer|director|businessman|"
                       r"rapper|wrestler|lawyer|king|queen|emperor|philosopher|athlete|journalist|"
                       r"cricketer|boxer|cyclist|model|comedian|producer|engineer|inventor|physicist|"
                       r"chemist|mathematician|priest|bishop|general|soldier|activist)\b")
PLACE_RE = re.compile(r"\bis an? (city|town|village|commune|municipality|country|state|province|county|"
                      r"district|river|lake|mountain|island|region|capital)\b")
NO_ANSWER = "I could not find an article about that in Simple English Wikipedia."
ERROR_ANSWER = "I could not reach Simple English Wikipedia, so I cannot answer that right now."
# names produced by sewslm.tools.run_tool for exceptions raised by the backends
ERROR_NAMES = ["RateLimited", "URLError", "HTTPError", "TimeoutError", "ConnectionResetError", "RuntimeError"]


def subject_of(title):
    s = re.sub(r"\s*\([^)]*\)$", "", title).strip()
    return s


def article_ok(title, text):
    if len(text) < 200 or title.startswith(("List of", "Lists of")) or re.match(r"^\d+(s)?( BC)?$", title):
        return False
    lead = first_sentences(text, 1)
    words = subject_of(title).split()
    return bool(words) and len(lead) > 40 and words[0].lower() in lead.lower()


def answer_from(text, n_sent):
    return first_sentences(text, n_sent, max_chars=500 if n_sent > 2 else 400)


def search_pairs(wiki, query):
    return [(r["title"], r["snippet"]) for r in wiki.search(query)]


def ensure_in_results(results, title, wiki, rng):
    titles = [t for t, _ in results]
    if title in titles:
        return results
    entry = (title, first_sentences(wiki.text[title]))
    results = results[:2]
    results.insert(rng.randrange(0, min(len(results), 1) + 1), entry)
    return results


def variants(s, rng):
    out = s
    r = rng.random()
    if r < 0.15:
        out = s.lower()
    return out


def build_example(title, wiki, rng):
    text = wiki.text[title]
    subj = subject_of(title)
    lead = first_sentences(text, 1)
    if PERSON_RE.search(lead):
        pool = WHO
    elif PLACE_RE.search(lead):
        pool = WHERE
    else:
        pool = WHAT
    kind = rng.random()
    s_q = variants(subj, rng)
    if kind < 0.72:  # search -> answer from snippet
        q = rng.choice(pool).format(s=s_q)
        query = s_q if rng.random() < 0.8 else subj
        results = ensure_in_results(search_pairs(wiki, query), title, wiki, rng)
        res = format_search_results(results)
        snippet = dict(results)[title]
        ans = snippet if rng.random() < 0.6 else first_sentences(snippet, 1)
        steps = [(format_call("search", query), res)]
    elif kind < 0.86:  # read directly
        q = rng.choice(MORE).format(s=s_q)
        body = wiki.read(title)["text"]
        steps = [(format_call("read", subj if rng.random() < 0.5 else title), format_read_result(title, body))]
        ans = answer_from(body, 3)
    else:  # search then read the matching result
        q = rng.choice(MORE).format(s=s_q)
        results = ensure_in_results(search_pairs(wiki, s_q), title, wiki, rng)
        body = wiki.read(title)["text"]
        steps = [(format_call("search", s_q), format_search_results(results)),
                 (format_call("read", title), format_read_result(title, body))]
        ans = answer_from(body, 3)
    return q, steps, ans


def matches(subject, result_title):
    """The relevance rule the model is taught: a result is about the subject if its title,
    without any '(...)' qualifier, equals the subject (ignoring case)."""
    return subject_of(result_title).lower() == subject.lower()


def miss_results(wiki, subj, rng, n=3):
    """Search results that contain no article about `subj` (as when search ranks badly)."""
    out = [(t, sn) for t, sn in search_pairs(wiki, subj) if not matches(subj, t)]
    words = [w for w in re.findall(r"\w+", subj) if len(w) > 3]
    if len(out) < n and words:
        out += [(t, sn) for t, sn in search_pairs(wiki, rng.choice(words))
                if not matches(subj, t) and t not in dict(out)]
    while len(out) < n:
        t = rng.choice(list(wiki.text))
        if not matches(subj, t) and t not in dict(out):
            out.append((t, first_sentences(wiki.text[t])))
    return out[:n]


def fake_subject(wiki, rng, titles):
    """A plausible-looking subject with no article: words from two different titles."""
    while True:
        a, b = rng.choice(titles), rng.choice(titles)
        wa, wb = subject_of(a).split(), subject_of(b).split()
        if not wa or not wb:
            continue
        subj = f"{wa[0]} {wb[-1]}"
        if subj.lower() not in wiki.lower and len(subj) > 6 and not any(
                subj.lower() in t.lower() for t in wiki.index.get(wa[0].lower(), [])):
            return subj


def build_tool_error(title, wiki, rng):
    q, steps, _ = build_example(title, wiki, rng)
    call = steps[0][0]
    return q, [(call, f"Error: {rng.choice(ERROR_NAMES)}")], ERROR_ANSWER


def build_search_miss(title, wiki, rng):
    """Search misses the article; the model reads the exact title instead and answers."""
    subj = subject_of(title)
    q = rng.choice(WHAT + WHO).format(s=subj)
    body = wiki.read(title)["text"]
    steps = [(format_call("search", subj), format_search_results(miss_results(wiki, subj, rng))),
             (format_call("read", subj if rng.random() < 0.5 else title), format_read_result(title, body))]
    return q, steps, first_sentences(body, 2)


def build_nonexistent(wiki, rng, titles):
    """No article exists: search returns unrelated articles, read falls back to an unrelated
    article (as the real tools do) or nothing, and the model says it could not find one."""
    subj = fake_subject(wiki, rng, titles)
    q = rng.choice(WHAT + WHO).format(s=subj)
    art = wiki.read(subj)
    read_res = format_read_result(art["title"], art["text"]) if art and not matches(subj, art["title"]) \
        else format_read_result(None, "")
    steps = [(format_call("search", subj), format_search_results(miss_results(wiki, subj, rng))),
             (format_call("read", subj), read_res)]
    return q, steps, NO_ANSWER


def build_no_result(rng, wiki):
    # nonsense queries built from scrambled title characters; tool returns nothing
    t = rng.choice(list(wiki.text))
    junk = "".join(rng.sample(t.replace(" ", ""), k=min(len(t.replace(" ", "")), 8))).lower()
    q = rng.choice(WHAT).format(s=junk)
    return q, [(format_call("search", junk), "No results.")], NO_ANSWER


def render(q, steps, ans):
    """Return list of (text, trainable) segments."""
    segs = [(USER + q + END, False), (ASSISTANT, False)]
    for call, res in steps:
        segs.append((call, True))
        segs.append((RESULT + res + END_RESULT, False))
    segs.append((ans + END, True))
    return segs


def main(src, dst, n=120000, seed=0):
    rng = random.Random(seed)
    wiki = LocalWiki(src)
    titles = [t for t, x in wiki.text.items() if article_ok(t, x)]
    print(f"{len(titles)} usable articles")
    rng.shuffle(titles)
    with open(dst, "w") as f:
        for i in range(n):
            title = titles[i % len(titles)]
            r = rng.random()
            if r < 0.02:      # nonsense query, no results
                q, steps, ans = build_no_result(rng, wiki)
            elif r < 0.06:    # the tool fails
                q, steps, ans = build_tool_error(title, wiki, rng)
            elif r < 0.11:    # search misses, recover with read
                q, steps, ans = build_search_miss(title, wiki, rng)
            elif r < 0.15:    # no such article
                q, steps, ans = build_nonexistent(wiki, rng, titles)
            else:
                q, steps, ans = build_example(title, wiki, rng)
            f.write(json.dumps({"segments": render(q, steps, ans)}, ensure_ascii=False) + "\n")
            if i < 3 or (r < 0.15 and i < 60):
                print("".join(s for s, _ in render(q, steps, ans)), "\n")
    print(f"wrote {n} examples -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 120000)
