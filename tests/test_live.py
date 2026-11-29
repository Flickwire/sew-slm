"""Live checks against simple.wikipedia.org. Run with: SEW_LIVE=1 pytest tests/test_live.py"""
import os

import pytest

from sew_tools import RateLimited, WikipediaAPI

pytestmark = pytest.mark.skipif(os.environ.get("SEW_LIVE") != "1", reason="set SEW_LIVE=1 to hit the live API")


@pytest.fixture
def wiki():
    return WikipediaAPI(max_wait=90)


def _live(fn):
    try:
        return fn()
    except RateLimited as e:
        pytest.skip(str(e))


def test_live_search(wiki):
    res = _live(lambda: wiki.search("volcano", 3))
    assert any(r["title"] == "Volcano" for r in res)
    assert all(r["snippet"] for r in res)


def test_live_read_normalises_title(wiki):
    art = _live(lambda: wiki.read("moon"))
    assert art["title"] == "Moon" and "satellite" in art["text"]
