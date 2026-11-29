"""Simple English Wikipedia tools (`search`, `read`) usable by any model.

    from sew_tools import WikipediaAPI, openai_tools, anthropic_tools, dispatch
    wiki = WikipediaAPI(user_agent="my-app/1.0 (me@example.com)")
    dispatch("search", {"query": "volcano"}, wiki)
"""
from .backends import DEFAULT_UA, LocalWiki, RateLimited, WikipediaAPI
from .schema import TOOLS, anthropic_tools, dispatch, openai_tools

__all__ = ["WikipediaAPI", "LocalWiki", "RateLimited", "DEFAULT_UA", "TOOLS", "openai_tools", "anthropic_tools",
           "dispatch"]
