"""MCP server exposing web_search, fetch_page, and query_memory as tools.

Run standalone for debugging:
    python -m src.mcp_server.server

The LangGraph agent normally launches this as a subprocess and talks to it
over stdio via an MCP client (see src/nodes/search_fetch.py and
src/nodes/retrieve.py) — that subprocess boundary is what makes this "real
MCP" rather than just importing the functions directly.
"""
from __future__ import annotations

from src.logging_config import configure_quiet_logging

configure_quiet_logging()  # must run before mcp/sentence_transformers imports below

from mcp.server.fastmcp import FastMCP

from src.mcp_server import tools as impl

configure_quiet_logging()  # call again: FastMCP's import installs its own
# logging handler, which can silently override the level set above.

server = FastMCP("second-opinion-tools")


@server.tool()
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """Search the web via DuckDuckGo (no API key needed). Returns a list of
    {title, url, snippet} results."""
    return impl.web_search(query, max_results=max_results)


@server.tool()
def fetch_page(url: str) -> dict:
    """Fetch a URL and return clean extracted text: {url, fetched_at, text, error}."""
    return impl.fetch_page(url)


@server.tool()
def query_memory(question: str, top_k: int = 10) -> list[dict]:
    """Vector-search the agent's local memory (Chroma) for chunks relevant
    to `question`. Returns a list of {text, url, fetched_at, score}."""
    return impl.query_memory(question, top_k=top_k)


if __name__ == "__main__":
    server.run(transport="stdio")
