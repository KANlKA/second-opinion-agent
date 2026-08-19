"""Embedding backend. Defaults to a local sentence-transformers model
(free, CPU-only, no API calls). Set EMBEDDING_PROVIDER=gemini to use
Gemini's free-tier embedding endpoint instead.
"""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _local_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns one vector per input text."""
    if not texts:
        return []
    if EMBEDDING_PROVIDER == "gemini":
        return _embed_gemini(texts)
    return _embed_local(texts)


def _embed_local(texts: list[str]) -> list[list[float]]:
    model = _local_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]


def _embed_gemini(texts: list[str]) -> list[list[float]]:
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    out: list[list[float]] = []
    for t in texts:
        resp = genai.embed_content(model="models/text-embedding-004", content=t)
        out.append(resp["embedding"])
    return out
