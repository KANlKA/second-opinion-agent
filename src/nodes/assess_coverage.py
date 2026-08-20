"""The interesting node: looks at what memory returned and decides whether
that's enough to answer, partially enough (need to search for something
specific), or nothing usable at all. This is the "retrieve, judge relevance,
then decide whether to act" step, not just always-retrieve-top-k.
"""
from __future__ import annotations

import json

from src.json_utils import sanitize_search_query, strip_json_fence
from src.llm import complete
from src.state import AgentState

SYSTEM = (
    "You judge whether retrieved memory chunks are enough to answer a "
    "question well and CURRENTLY (assume the memory could be stale). "
    'Respond ONLY with JSON: {"coverage": "sufficient"|"partial"|"empty", '
    '"gap": "<a short web-search-engine query, 2-8 words, keyword style '
    "like you'd type into Google — NOT a sentence — for whatever specific "
    'thing is missing or needs a fresh search; empty string if sufficient>"}'
)


def assess_coverage(state: AgentState) -> dict:
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])

    if not chunks:
        return {"coverage": "empty", "coverage_gap": query}

    context = "\n\n".join(f"- ({c['url']}, fetched {c['fetched_at']}): {c['text'][:500]}" for c in chunks)
    user = f"Question: {query}\n\nRetrieved memory:\n{context}"
    raw = complete(SYSTEM, user, temperature=0.0)

    try:
        parsed = json.loads(strip_json_fence(raw))
        coverage = parsed.get("coverage", "partial")
        if coverage not in ("sufficient", "partial", "empty"):
            coverage = "partial"
        # A sufficient answer does not need a search query. Keeping this
        # empty maintains the state contract and avoids misleading callers.
        gap = "" if coverage == "sufficient" else sanitize_search_query(
            parsed.get("gap", ""), fallback=query
        )
    except (AttributeError, TypeError, json.JSONDecodeError):
        # If the judgment call itself fails, fail safe toward searching
        # rather than confidently answering from possibly-irrelevant memory.
        coverage, gap = "partial", query

    return {"coverage": coverage, "coverage_gap": gap}
