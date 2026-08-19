"""Shared state schema that flows through every LangGraph node.

Kept small and typed on purpose: each node reads a few fields and writes a
few fields, and the contract should be obvious just from this file.
"""
from __future__ import annotations

from typing import Literal, TypedDict


class Chunk(TypedDict):
    text: str
    url: str
    fetched_at: str
    score: float  # similarity or rerank score, higher = more relevant


class SearchResult(TypedDict):
    title: str
    url: str
    snippet: str


class Source(TypedDict):
    url: str
    fetched_at: str
    text: str


class AgentState(TypedDict, total=False):
    # input
    query: str

    # plan node
    plan: str

    # retrieve node (RAG read)
    retrieved_chunks: list[Chunk]

    # assess_coverage node
    coverage: Literal["sufficient", "partial", "empty"]
    coverage_gap: str  # what's missing, filled in when coverage != "sufficient"

    # search_fetch node (MCP web_search + fetch_page)
    search_results: list[SearchResult]
    fetched_sources: list[Source]

    # embed_store node (RAG write)
    newly_stored_chunks: int

    # draft node
    draft_answer: str

    # critique node
    critique_notes: list[str]  # empty list == pass
    loop_count: int            # hard cap enforced in graph.py, default max 2

    # output
    final_answer: str
    used_web_search: bool      # for the eval's "memory hit rate" metric
