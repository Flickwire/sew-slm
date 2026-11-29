"""Adapter between the SLM's `<|call|>tool: arg<|/call|>` syntax and sew_tools.

The backends themselves live in the model-independent `sew_tools` package.
"""
from sew_tools.backends import LocalWiki as _LocalWiki
from sew_tools.backends import WikipediaAPI  # noqa: F401

from .chat_format import format_read_result, format_search_results


class LocalWiki(_LocalWiki):
    pass


def run_tool(backend, tool, arg):
    """Execute a parsed SLM call and format the result as the model saw it in training."""
    try:
        if tool == "search":
            return format_search_results([(r["title"], r["snippet"]) for r in backend.search(arg)])
        if tool == "read":
            art = backend.read(arg)
            return format_read_result(art["title"], art["text"]) if art else format_read_result(None, "")
    except Exception as e:  # network errors etc. are shown to the model as text
        return f"Error: {type(e).__name__}"
    return "Unknown tool."
