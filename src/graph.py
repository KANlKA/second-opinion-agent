"""Wires all nodes into the LangGraph StateGraph:

plan -> retrieve -> assess_coverage -> [search_fetch -> embed_store]? -> draft -> critique -> (loop <=2) -> END

The critique loop is capped by MAX_CRITIQUE_LOOPS (default 2, see .env) so
a stubborn query can't spin forever — enforced here in the conditional edge,
and visible in state via `loop_count`.
"""
from __future__ import annotations

import os

from langgraph.graph import END, StateGraph

from src.nodes.assess_coverage import assess_coverage
from src.nodes.critique import critique
from src.nodes.draft import draft
from src.nodes.embed_store import embed_store
from src.nodes.plan import plan
from src.nodes.retrieve import retrieve
from src.nodes.search_fetch import search_fetch
from src.state import AgentState

MAX_CRITIQUE_LOOPS = int(os.getenv("MAX_CRITIQUE_LOOPS", "2"))


def _route_after_coverage(state: AgentState) -> str:
    """sufficient -> straight to draft; partial/empty -> go fill the gap first."""
    return "draft" if state.get("coverage") == "sufficient" else "search_fetch"


def _route_after_critique(state: AgentState) -> str:
    """Loop back to search_fetch if critique found issues and we haven't
    hit the cap yet; otherwise finalize."""
    issues = state.get("critique_notes") or []
    loop_count = state.get("loop_count", 0)
    if issues and loop_count < MAX_CRITIQUE_LOOPS:
        return "search_fetch"
    return "finalize"


def _finalize(state: AgentState) -> dict:
    return {"final_answer": state.get("draft_answer", "")}


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("assess_coverage", assess_coverage)
    graph.add_node("search_fetch", search_fetch)
    graph.add_node("embed_store", embed_store)
    graph.add_node("draft", draft)
    graph.add_node("critique", critique)
    graph.add_node("finalize", _finalize)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "assess_coverage")

    graph.add_conditional_edges(
        "assess_coverage",
        _route_after_coverage,
        {"draft": "draft", "search_fetch": "search_fetch"},
    )

    graph.add_edge("search_fetch", "embed_store")
    graph.add_edge("embed_store", "draft")
    graph.add_edge("draft", "critique")

    graph.add_conditional_edges(
        "critique",
        _route_after_critique,
        {"search_fetch": "search_fetch", "finalize": "finalize"},
    )

    graph.add_edge("finalize", END)

    return graph.compile()
