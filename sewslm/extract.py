"""Stream a Simple English Wikipedia XML dump and write clean plain-text articles.

Usage: python -m sewslm.extract data/raw/simplewiki.xml.bz2 data/articles.jsonl
"""
import bz2
import json
import multiprocessing as mp
import re
import sys
import xml.etree.ElementTree as ET

import mwparserfromhell

from .textclean import clean_plain

NS = "{http://www.mediawiki.org/xml/export-0.11/}"
DROP_SECTIONS = {
    "references", "other websites", "related pages", "notes", "sources",
    "further reading", "external links", "gallery", "bibliography", "footnotes",
    "see also", "other pages", "citations",
}
FILE_RE = re.compile(r"^(file|image|category|media):", re.I)


def wikitext_to_plain(wt: str) -> str:
    code = mwparserfromhell.parse(wt)
    for node in list(code.ifilter_tags(recursive=False)):
        if str(node.tag).lower() in ("ref", "table", "gallery", "math", "div", "sup", "small", "code", "score"):
            try:
                code.remove(node)
            except ValueError:
                pass
    for node in list(code.ifilter_templates(recursive=False)):
        try:
            code.remove(node)
        except ValueError:
            pass
    for node in list(code.ifilter_wikilinks(recursive=True)):
        if FILE_RE.match(str(node.title).strip()):
            try:
                code.remove(node)
            except ValueError:
                pass
    out, skipping = [], False
    for sec in code.get_sections(levels=None, include_lead=True, flat=True):
        heads = sec.filter_headings(recursive=False)
        if heads:
            title = heads[0].title.strip_code().strip()
            skipping = title.lower() in DROP_SECTIONS
            if skipping:
                continue
            body = sec.strip_code(normalize=True, collapse=True)
            out.append(f"\n{title}\n")
            out.append(re.sub(r"^\s*" + re.escape(title) + r"\s*", "", body, count=1))
        elif not skipping:
            out.append(sec.strip_code(normalize=True, collapse=True))
    return clean_plain("\n".join(out))


def _work(item):
    title, wt = item
    try:
        text = wikitext_to_plain(wt)
    except Exception:
        return None
    if len(text) < 100:
        return None
    return json.dumps({"title": title, "text": text}, ensure_ascii=False)


def iter_pages(path):
    with bz2.open(path, "rb") if path.endswith(".bz2") else open(path, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag == NS + "page":
                ns = el.findtext(NS + "ns")
                redirect = el.find(NS + "redirect")
                title = el.findtext(NS + "title")
                text = el.findtext(f"{NS}revision/{NS}text") or ""
                el.clear()
                if ns != "0" or redirect is not None or text.lower().startswith("#redirect"):
                    continue
                if "(disambiguation)" in title:
                    continue
                yield title, text


def main(src, dst):
    n = 0
    with mp.Pool(max(1, mp.cpu_count())) as pool, open(dst, "w") as out:
        for line in pool.imap(_work, iter_pages(src), chunksize=64):
            if line:
                out.write(line + "\n")
                n += 1
                if n % 10000 == 0:
                    print(f"{n} articles", flush=True)
    print(f"done: {n} articles -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
