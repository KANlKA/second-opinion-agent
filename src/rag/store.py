"""Chroma local persistent vector store: chunking + add/query helpers."""
from __future__ import annotations

import hashlib
import os
import re
import time

import chromadb
from dotenv import load_dotenv

from src.rag.embeddings import embed_texts

load_dotenv()

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./data/chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "second_opinion_memory")

CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP_CHARS = 150


def get_client(db_dir: str | None = None) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=db_dir or CHROMA_DB_DIR)


def get_collection(client: chromadb.ClientAPI | None = None, name: str | None = None):
    client = client or get_client()
    return client.get_or_create_collection(name=name or CHROMA_COLLECTION)


def chunk_text(text: str, size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Simple sliding-window chunker on whitespace-normalized text."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _chunk_id(url: str, chunk: str) -> str:
    return hashlib.sha256(f"{url}::{chunk[:50]}".encode()).hexdigest()[:24]


def add_source(collection, url: str, text: str, query: str | None = None) -> int:
    """Chunk + embed + store one fetched source. Returns number of chunks stored."""
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = embed_texts(chunks)
    ids = [_chunk_id(url, c) for c in chunks]
    metadatas = [
        {
            "url": url,
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_query": query or "",
        }
        for _ in chunks
    ]
    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def query_memory(collection, question: str, top_k: int = 10) -> list[dict]:
    """Vector similarity search. Returns chunks with url/fetched_at/score."""
    if collection.count() == 0:
        return []
    query_emb = embed_texts([question])[0]
    n_results = min(top_k, collection.count())
    results = collection.query(query_embeddings=[query_emb], n_results=n_results)

    out = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        # Chroma returns a distance (lower = closer); convert to a
        # similarity-like score in [0, 1] for readability downstream.
        score = 1.0 / (1.0 + dist)
        out.append(
            {
                "text": doc,
                "url": meta.get("url", ""),
                "fetched_at": meta.get("fetched_at", ""),
                "score": score,
            }
        )
    return out
