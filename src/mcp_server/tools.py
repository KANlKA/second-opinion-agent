"""Actual implementations behind the MCP tools. Kept deliberately simple
and free/no-API-key: DuckDuckGo for search, trafilatura for clean-text
page extraction, and the local Chroma store for memory.
"""
from __future__ import annotations

import time

import httpx
import trafilatura
try:
    from ddgs import DDGS  # maintained package (duckduckgo_search was frozen/renamed)
except ImportError:  # pragma: no cover - fallback for older envs
    from duckduckgo_search import DDGS  # type: ignore[no-redef]

from src.rag.store import get_collection, query_memory as _query_memory

USER_AGENT = "second-opinion-agent/0.1 (research tool)"


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """DuckDuckGo search, no API key needed. Returns title/url/snippet."""
    out = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            out.append(
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
            )
    return out


def fetch_page(url: str) -> dict:
    """Fetches a URL and strips it down to clean text for the LLM to read."""
    try:
        resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True)
        resp.raise_for_status()
        text = trafilatura.extract(resp.text) or ""
    except Exception as e:  # noqa: BLE001 - surface a soft failure, don't crash the graph
        return {
            "url": url,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "text": "",
            "error": str(e),
        }
    return {
        "url": url,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "text": text,
        "error": None,
    }


def query_memory(question: str, top_k: int = 10) -> list[dict]:
    """Vector search against the local Chroma store. Returns chunks + metadata."""
    collection = get_collection()
    return _query_memory(collection, question, top_k=top_k)