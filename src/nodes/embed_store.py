"""Chunks + embeds freshly fetched sources and stores them into Chroma,
so the next query on a similar topic can hit memory instead of the web.
"""
from __future__ import annotations

from src.rag.store import add_source, get_collection
from src.state import AgentState


def embed_store(state: AgentState) -> dict:
    sources = state.get("fetched_sources", [])
    if not sources:
        return {"newly_stored_chunks": 0}

    collection = get_collection()
    total = 0
    for source in sources:
        total += add_source(collection, url=source["url"], text=source["text"], query=state["query"])
    return {"newly_stored_chunks": total}
