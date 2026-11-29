"""Tools the model can call at inference time.

`WikipediaAPI` queries the live Simple English Wikipedia (simple.wikipedia.org),
so answers can use articles written or changed after training.
`LocalWiki` answers the same calls from the extracted dump; it is used to
build training data and as an offline fallback.
"""
import json
import re
import time
import urllib.parse
import urllib.request

from .chat_format import format_read_result, format_search_results
from .textclean import clean_plain, first_sentences

API = "https://simple.wikipedia.org/w/api.php"
DEFAULT_UA = "SEW-SLM/0.1 (small language model tool-use demo; python-urllib)"


class WikipediaAPI:
    def __init__(self, user_agent=DEFAULT_UA, n_results=3, timeout=15):
        self.ua = user_agent
        self.n = n_results
        self.timeout = timeout

    def _get(self, **params):
        params.update(format="json", formatversion="2")
        url = API + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": self.ua})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                raise

    def _extracts(self, titles, intro=True, chars=None):
        params = dict(action="query", prop="extracts", explaintext=1, redirects=1,
                      titles="|".join(titles))
        if intro:
            params["exintro"] = 1
        if chars:
            params["exchars"] = chars
        data = self._get(**params)
        out = {}
        for p in data.get("query", {}).get("pages", []):
            if "extract" in p:
                out[p["title"]] = clean_plain(re.sub(r"\n?==+[^=]+==+\n?", "\n", p["extract"]))
        redirects = {r["from"]: r["to"] for r in data.get("query", {}).get("redirects", [])}
        return out, redirects

    def search(self, query):
        data = self._get(action="query", list="search", srsearch=query, srlimit=self.n,
                         srnamespace=0)
        titles = [h["title"] for h in data.get("query", {}).get("search", [])]
        if not titles:
            return []
        ex, _ = self._extracts(titles)
        return [(t, first_sentences(ex.get(t, ""))) for t in titles if ex.get(t)]

    def read(self, title, max_chars=900):
        ex, redirects = self._extracts([title], intro=True)
        title = redirects.get(title, title)
        if not ex:
            hits = self.search(title)
            if not hits:
                return None, ""
            title = hits[0][0]
            ex, _ = self._extracts([title])
        title, text = next(iter(ex.items()))
        return title, text[:max_chars].rsplit(" ", 1)[0] if len(text) > max_chars else text


class LocalWiki:
    """Offline index over the extracted dump (title lookup + simple word search)."""

    def __init__(self, articles_path, max_articles=None):
        self.text = {}
        self.lower = {}
        self.index = {}
        with open(articles_path) as f:
            for i, line in enumerate(f):
                if max_articles and i >= max_articles:
                    break
                d = json.loads(line)
                self.text[d["title"]] = d["text"]
                self.lower[d["title"].lower()] = d["title"]
                for w in set(re.findall(r"\w+", d["title"].lower())):
                    self.index.setdefault(w, []).append(d["title"])

    def search(self, query, n=3):
        q = query.strip().lower()
        hits = []
        if q in self.lower:
            hits.append(self.lower[q])
        words = re.findall(r"\w+", q)
        scores = {}
        for w in words:
            lst = self.index.get(w, [])
            if len(lst) > 5000:
                continue
            for t in lst:
                scores[t] = scores.get(t, 0) + 1.0 / (1 + len(lst) ** 0.5)
        for t, _ in sorted(scores.items(), key=lambda kv: (-kv[1], len(kv[0]))):
            if t not in hits:
                hits.append(t)
            if len(hits) >= n:
                break
        return [(t, first_sentences(self.text[t])) for t in hits[:n]]

    def read(self, title, max_chars=900):
        t = self.lower.get(title.strip().lower())
        if t is None:
            hits = self.search(title, 1)
            if not hits:
                return None, ""
            t = hits[0][0]
        text = self.text[t]
        return t, text[:max_chars].rsplit(" ", 1)[0] if len(text) > max_chars else text


def run_tool(backend, tool, arg):
    try:
        if tool == "search":
            return format_search_results(backend.search(arg))
        if tool == "read":
            t, text = backend.read(arg)
            return format_read_result(t, text)
    except Exception as e:  # network errors etc. are shown to the model as text
        return f"Error: {type(e).__name__}"
    return "Unknown tool."
