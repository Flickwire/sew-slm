import json
import sys

import anyio
import pytest

mcp = pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

from conftest import ROOT  # noqa: E402


def _payload(result):
    if getattr(result, "structuredContent", None):
        sc = result.structuredContent
        return sc.get("result", sc)
    return json.loads(result.content[0].text)


def test_mcp_server_over_stdio(articles_path):
    async def run():
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "sew_tools.mcp_server", "--offline", articles_path],
                                       cwd=str(ROOT))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = await s.list_tools()
                assert {t.name for t in tools.tools} == {"search", "read"}
                res = _payload(await s.call_tool("search", {"query": "volcano"}))
                assert res["results"][0]["title"] == "Volcano"
                art = _payload(await s.call_tool("read", {"title": "moon"}))
                assert art["title"] == "Moon"

    anyio.run(run)
