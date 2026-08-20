"""Checks the draft against the evidence and decides whether to accept it
or loop back for another round of search/draft. This is what the eval's
'critique-loop trigger rate' measures.
"""
from __future__ import annotations

import json

from src.json_utils import sanitize_search_query, strip_json_fence
from src.llm import complete
from src.state import AgentState

SYSTEM = (
    "You are a skeptical fact-checker reviewing a draft answer against its "
    "cited evidence AND the original question. Check, in order:\n"
    "1. RELEVANCE FIRST: does the evidence actually address the question at "
    "all? If the evidence is about a different topic (e.g. it matched on a "
    "shared word but is substantively unrelated), that is the single most "
    "important issue to flag — say so plainly, don't just note weaker "
    "downstream problems.\n"
    "2. Only if the evidence is relevant, also check: unsupported claims, "
    "stale/outdated info presented as current, ignored contradictions "
    "between sources, and vague hand-waving where a specific fact was "
    "available.\n"
    'Respond ONLY with JSON: {"issues": ["<issue 1>", ...], "search_query": '
    '"<if there are issues, a short 2-8 word web-search-engine query, '
    "keyword style, that would find evidence to fix the TOP issue — NOT a "
    'restatement of the issue as a sentence; empty string if no issues>"} '
    "issues is an empty list if the draft is well-supported, accurate, and "
    "actually on-topic."
)


def critique(state: AgentState) -> dict:
    query = state["query"]
    draft_answer = state.get("draft_answer", "")

    # Combine both evidence sources (not one-or-the-other) so critique sees
    # the full picture the draft node had access to.
    evidence_lines = [f"- {c['url']}: {c['text'][:300]}" for c in state.get("retrieved_chunks", [])]
    evidence_lines += [f"- {s['url']}: {s['text'][:300]}" for s in state.get("fetched_sources", [])]
    evidence_summary = "\n".join(evidence_lines) if evidence_lines else "(no evidence)"

    user = f"Question: {query}\n\nDraft answer:\n{draft_answer}\n\nEvidence used:\n{evidence_summary}"
    raw = complete(SYSTEM, user, temperature=0.0)

    issues: list[str] = []
    # The initial coverage query is a better fallback than free-form critique
    # prose, which is often too long and too vague for a search engine.
    search_query = sanitize_search_query(state.get("coverage_gap"), fallback=query)
    try:
        parsed = json.loads(strip_json_fence(raw))
        raw_issues = parsed.get("issues", [])
        issues = (
            [issue.strip() for issue in raw_issues if isinstance(issue, str) and issue.strip()]
            if isinstance(raw_issues, list)
            else []
        )
        if issues:
            # Feed a targeted follow-up query forward so a retry searches
            # for evidence to fix the specific finding, not whatever
            # coverage_gap happened to be set to before this critique ran.
            search_query = sanitize_search_query(
                parsed.get("search_query", ""), fallback=search_query
            )
    except (AttributeError, TypeError, json.JSONDecodeError):
        issues = []

    loop_count = state.get("loop_count", 0)
    return {
        "critique_notes": issues,
        "loop_count": loop_count + 1 if issues else loop_count,
        "coverage_gap": search_query if issues else state.get("coverage_gap", ""),
    }
