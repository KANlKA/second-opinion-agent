"""Queries the agent's own memory (Chroma, via the MCP query_memory tool)
and reranks the results before handing them to assess_coverage.
"""
from __future__ import annotations

import asyncio
import os

from src.mcp_server.client import call_tool
from src.rag.rerank import rerank
from src.state import AgentState

TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "10"))


def retrieve(state: AgentState) -> dict:
    query = state["query"]
    chunks = asyncio.run(call_tool("query_memory", {"question": query, "top_k": TOP_K_RETRIEVE}))
    reranked = rerank(query, list(chunks)) if chunks else []
    return {"retrieved_chunks": reranked}
