"""Rerank step: naive top-k-by-cosine-similarity is a known weak point of
RAG, so we take the top 10 chunks from the vector store and rerank them
down to the top 3 most relevant before drafting.

Two backends:
  - "llm": ask the LLM to score each chunk's relevance 0-10 (default, no
    extra dependency beyond the LLM you already have configured).
  - "cross_encoder": use a local sentence-transformers CrossEncoder for a
    cheaper, more standard reranker if you want to go further.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

from src.llm import complete

RERANK_BACKEND = os.getenv("RERANK_BACKEND", "llm").lower()
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "3"))


def rerank(question: str, chunks: list[dict], top_k: int = TOP_K_RERANK) -> list[dict]:
    if not chunks:
        return []
    if RERANK_BACKEND == "cross_encoder":
        return _rerank_cross_encoder(question, chunks, top_k)
    return _rerank_llm(question, chunks, top_k)


@lru_cache(maxsize=1)
def _cross_encoder_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _rerank_cross_encoder(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    model = _cross_encoder_model()
    pairs = [(question, c["text"]) for c in chunks]
    scores = model.predict(pairs)
    for c, s in zip(chunks, scores):
        c["score"] = float(s)
    return sorted(chunks, key=lambda c: c["score"], reverse=True)[:top_k]


def _rerank_llm(question: str, chunks: list[dict], top_k: int) -> list[dict]:
    numbered = "\n\n".join(f"[{i}] {c['text'][:600]}" for i, c in enumerate(chunks))
    system = (
        "You score how relevant each numbered passage is to a question. "
        "Respond ONLY with a JSON array of objects: "
        '[{"index": <int>, "score": <0-10 int>}, ...] '
        "for every passage given, no other text."
    )
    user = f"Question: {question}\n\nPassages:\n{numbered}"
    raw = complete(system, user, temperature=0.0)
    try:
        cleaned = raw.strip().strip("```json").strip("```").strip()
        scored = json.loads(cleaned)
        for entry in scored:
            idx = entry["index"]
            if 0 <= idx < len(chunks):
                chunks[idx]["score"] = float(entry["score"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Fall back to the original similarity ordering if the LLM
        # response isn't parseable — never let rerank crash the graph.
        pass
    return sorted(chunks, key=lambda c: c["score"], reverse=True)[:top_k]
