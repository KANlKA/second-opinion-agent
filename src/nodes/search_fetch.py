"""Fills the gap identified by assess_coverage: searches the web via the
MCP web_search tool, then fetches the top results via fetch_page.
"""
from __future__ import annotations

import asyncio

from src.mcp_server.client import call_tool
from src.state import AgentState

MAX_RESULTS = 5
MAX_PAGES_TO_FETCH = 3


async def _search_and_fetch(search_query: str) -> tuple[list[dict], list[dict]]:
    results = await call_tool("web_search", {"query": search_query, "max_results": MAX_RESULTS})
    fetched = []
    for r in results[:MAX_PAGES_TO_FETCH]:
        page = await call_tool("fetch_page", {"url": r["url"]})
        if page.get("text"):
            fetched.append(page)
    return list(results), fetched


def search_fetch(state: AgentState) -> dict:
    search_query = state.get("coverage_gap") or state["query"]
    results, fetched = asyncio.run(_search_and_fetch(search_query))
    return {
        "search_results": results,
        "fetched_sources": fetched,
        "used_web_search": True,
    }
