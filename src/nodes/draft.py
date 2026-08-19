"""Drafts an answer from whatever evidence is available: reranked memory
chunks plus any freshly fetched web sources.
"""
from __future__ import annotations

from src.llm import complete
from src.state import AgentState

SYSTEM = (
    "You are a careful research assistant. Write a clear, direct answer to "
    "the question using ONLY the evidence provided. Cite sources inline as "
    "(url). If the evidence conflicts, say so explicitly and explain which "
    "source is more current/reliable and why. If evidence is thin, say what "
    "is uncertain rather than guessing."
)


def _format_evidence(state: AgentState) -> str:
    parts = []
    for c in state.get("retrieved_chunks", []):
        parts.append(f"[memory, {c['url']}, fetched {c['fetched_at']}]: {c['text'][:800]}")
    for s in state.get("fetched_sources", []):
        parts.append(f"[web, {s['url']}, fetched {s['fetched_at']}]: {s['text'][:800]}")
    return "\n\n".join(parts) if parts else "(no evidence retrieved)"


def draft(state: AgentState) -> dict:
    query = state["query"]
    evidence = _format_evidence(state)
    critique_notes = state.get("critique_notes") or []

    user = f"Question: {query}\n\nEvidence:\n{evidence}"
    if critique_notes:
        user += "\n\nYour previous draft had these issues, fix them: " + "; ".join(critique_notes)

    answer = complete(SYSTEM, user, temperature=0.3)
    return {"draft_answer": answer.strip()}
