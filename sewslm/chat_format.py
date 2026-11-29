"""Conversation + tool-call format shared by training and inference.

A turn looks like:

    <|user|>What is a volcano?<|end|>
    <|assistant|><|call|>search: volcano<|/call|>
    <|result|>[1] Volcano: A volcano is ...
    [2] ...<|/result|>A volcano is ...<|end|>

Tools (both answered by Simple English Wikipedia):
    search: <query>  -> top results, each with the title and first sentences
    read: <title>    -> the opening paragraphs of one article
"""
END_OF_TEXT = "<|endoftext|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
CALL = "<|call|>"
END_CALL = "<|/call|>"
RESULT = "<|result|>"
END_RESULT = "<|/result|>"

SPECIAL_TOKENS = [END_OF_TEXT, USER, ASSISTANT, END, CALL, END_CALL, RESULT, END_RESULT]
TOOLS = ("search", "read")


def format_call(tool: str, arg: str) -> str:
    return f"{CALL}{tool}: {arg}{END_CALL}"


def parse_call(text: str):
    """Parse the text between <|call|> and <|/call|> into (tool, argument)."""
    tool, _, arg = text.partition(":")
    tool, arg = tool.strip().lower(), arg.strip()
    if tool not in TOOLS or not arg:
        return None
    return tool, arg


def format_search_results(results) -> str:
    """results: list of (title, snippet)."""
    if not results:
        return "No results."
    return "\n".join(f"[{i + 1}] {t}: {s}" for i, (t, s) in enumerate(results))


def format_read_result(title: str, text: str) -> str:
    return f"{title}: {text}" if text else "No article with that title."
