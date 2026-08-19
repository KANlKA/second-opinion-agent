"""Turns the raw user query into a short research plan: what needs to be
known to answer it well, and what would make the answer wrong if missed.
"""
from __future__ import annotations

from src.llm import complete
from src.state import AgentState

SYSTEM = (
    "You are a research planner. Given a user's question, write a short "
    "(2-4 sentence) plan describing what specific facts are needed to "
    "answer it correctly, and what would make an answer misleading if "
    "it were missed (e.g. outdated info, a contested fact, a specific date "
    "or number). Do not answer the question. Just plan."
)


def plan(state: AgentState) -> dict:
    query = state["query"]
    result = complete(SYSTEM, f"Question: {query}")
    return {"plan": result.strip()}
