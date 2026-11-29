import json

from sew_tools import TOOLS, LocalWiki, anthropic_tools, dispatch, openai_tools
from sew_tools.textclean import first_sentences
from sewslm.chat_format import parse_call
from sewslm.tools import run_tool


def test_local_search_exact_title_first(articles_path):
    w = LocalWiki(articles_path)
    res = w.search("volcano")
    assert res[0]["title"] == "Volcano"
    assert {r["title"] for r in res} == {"Volcano", "Dormant volcano"}
    assert res[0]["snippet"].startswith("A volcano is a mountain")


def test_local_read_falls_back_to_search(articles_path):
    w = LocalWiki(articles_path)
    assert w.read("moon")["title"] == "Moon"
    assert w.read("Mercury")["title"] == "Mercury (planet)"
    assert w.read("zzzz") is None
    assert len(w.read("Volcano", max_chars=30)["text"]) <= 30


def test_dispatch(articles_path):
    w = LocalWiki(articles_path)
    out = dispatch("search", {"query": "moon", "n": 1}, w)
    assert [r["title"] for r in out["results"]] == ["Moon"]
    assert dispatch("read", '{"title": "Moon"}', w)["title"] == "Moon"   # JSON-string arguments
    assert "error" in dispatch("read", {}, w)
    assert "error" in dispatch("nope", {}, w)
    assert "error" in dispatch("read", "{bad json", w)
    assert "error" in dispatch("read", {"title": "zzzz"}, w)
    json.dumps(out)


def test_schemas():
    names = {t["name"] for t in TOOLS}
    assert names == {"search", "read"}
    assert {t["function"]["name"] for t in openai_tools()} == names
    assert all(t["type"] == "function" for t in openai_tools())
    assert all(t["input_schema"]["type"] == "object" for t in anthropic_tools())


def test_slm_adapter_matches_training_format(articles_path):
    w = LocalWiki(articles_path)
    assert parse_call("search: volcano") == ("search", "volcano")
    assert parse_call("delete: x") is None
    out = run_tool(w, "search", "volcano")
    assert out.splitlines()[0] == "[1] Volcano: " + first_sentences(w.text["Volcano"])
    assert run_tool(w, "read", "Moon").startswith("Moon: The Moon is")
    assert run_tool(w, "search", "qqqq") == "No results."
