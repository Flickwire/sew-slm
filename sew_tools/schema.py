"""Tool definitions in standard JSON Schema form, plus a dispatcher.

`TOOLS` uses the generic {"name", "description", "parameters"} shape.
Helpers convert it to the formats different APIs expect:

    openai_tools()      -> [{"type": "function", "function": {...}}]  (OpenAI, transformers, vLLM, Ollama)
    anthropic_tools()   -> [{"name", "description", "input_schema"}]   (Anthropic Messages API)

`dispatch(name, arguments, backend)` runs a call and returns a JSON-serialisable result.
"""
import json

TOOLS = [
    {
        "name": "search",
        "description": ("Search Simple English Wikipedia. Returns the best-matching articles, each with "
                        "its title and opening sentences. Use it to find facts or the right article title."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for, e.g. 'volcano'."},
                "n": {"type": "integer", "description": "Number of results (1-10).", "default": 3,
                      "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read",
        "description": ("Read the opening paragraphs of a Simple English Wikipedia article. If the exact "
                        "title is not found, the best search match is read instead."),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Article title, e.g. 'Moon'."},
                "max_chars": {"type": "integer", "description": "Maximum characters to return.",
                              "default": 900, "minimum": 100, "maximum": 5000},
            },
            "required": ["title"],
        },
    },
]


def openai_tools():
    return [{"type": "function", "function": t} for t in TOOLS]


def anthropic_tools():
    return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in TOOLS]


def dispatch(name, arguments, backend):
    """Run a tool call. `arguments` may be a dict or a JSON string. Errors are returned, not raised."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"error": "arguments must be a JSON object"}
    try:
        if name == "search":
            n = max(1, min(10, int(arguments.get("n", 3))))
            return {"results": backend.search(str(arguments["query"]), n)}
        if name == "read":
            mc = max(100, min(5000, int(arguments.get("max_chars", 900))))
            art = backend.read(str(arguments["title"]), mc)
            return art if art else {"error": "no article found"}
        return {"error": f"unknown tool: {name}"}
    except KeyError as e:
        return {"error": f"missing argument: {e.args[0]}"}
    except Exception as e:  # network errors etc.
        return {"error": f"{type(e).__name__}: {e}"}
