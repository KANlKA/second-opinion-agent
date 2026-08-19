"""Checks the draft against the evidence and decides whether to accept it
or loop back for another round of search/draft. This is what the eval's
'critique-loop trigger rate' measures.
"""
from __future__ import annotations

import json

from src.llm import complete
from src.state import AgentState

SYSTEM = (
    "You are a skeptical fact-checker reviewing a draft answer against its "
    "cited evidence. Look for: unsupported claims, stale/outdated info "
    "presented as current, ignored contradictions between sources, and "
    "vague hand-waving where a specific fact was available. "
    'Respond ONLY with JSON: {"issues": ["<issue 1>", ...]} — empty list '
    "if the draft is well-supported and accurate."
)


def critique(state: AgentState) -> dict:
    query = state["query"]
    draft_answer = state.get("draft_answer", "")
    evidence_summary = "\n".join(
        f"- {c['url']}: {c['text'][:300]}" for c in state.get("retrieved_chunks", [])
    ) or "\n".join(f"- {s['url']}: {s['text'][:300]}" for s in state.get("fetched_sources", []))

    user = f"Question: {query}\n\nDraft answer:\n{draft_answer}\n\nEvidence used:\n{evidence_summary}"
    raw = complete(SYSTEM, user, temperature=0.0)

    try:
        parsed = json.loads(raw.strip().strip("```json").strip("```").strip())
        issues = parsed.get("issues", [])
        if not isinstance(issues, list):
            issues = []
    except json.JSONDecodeError:
        issues = []

    loop_count = state.get("loop_count", 0)
    return {
        "critique_notes": issues,
        "loop_count": loop_count + 1 if issues else loop_count,
    }
