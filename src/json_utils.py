"""Small shared utility: LLM calls that are asked to "respond ONLY with
JSON" sometimes still wrap the answer in a markdown code fence
(```json ... ``` or ``` ... ```). str.strip("```json") is a common but
wrong way to remove that — str.strip(chars) strips any of the individual
characters in the argument from each end, not the literal substring, so
it can eat legitimate leading/trailing characters that happen to be one of
` j s o n. This uses a real fence-matching regex instead.
"""
from __future__ import annotations

import re

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def strip_json_fence(raw: str) -> str:
    """Return `raw` with a single leading/trailing markdown code fence
    removed, if present. Safe to call on text with no fence at all."""
    match = _FENCE_RE.match(raw.strip())
    return match.group(1).strip() if match else raw.strip()


MAX_SEARCH_QUERY_WORDS = 12  # safety net: if an LLM asked for a short
# keyword-style search query ignores that and returns a full sentence
# instead, a query that long makes a worse search than the fallback.


def sanitize_search_query(candidate: object, fallback: str) -> str:
    """Return a short keyword query, falling back safely for malformed LLM JSON."""
    fallback = fallback.strip() if isinstance(fallback, str) else ""
    candidate = candidate.strip() if isinstance(candidate, str) else ""
    if not candidate or len(candidate.split()) > MAX_SEARCH_QUERY_WORDS:
        return fallback
    return candidate
