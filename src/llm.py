"""Thin LLM client wrapper. Defaults to Groq (free tier, fast); can switch
to Gemini by setting LLM_PROVIDER=gemini in .env. Includes basic retry,
plus rate-limit-aware retry for Groq specifically (see complete()).
"""
from __future__ import annotations

import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2

# Groq's daily token quota is tracked per-model and varies a lot by model
# (some as low as ~100-200K TPD, others 500K+). Its 429 responses include
# "Please try again in <Xm >Y.Zs" — if we can parse that, wait the actual
# suggested time (capped, so a script doesn't hang for an hour) instead of
# giving up after a few seconds of fast backoff.
MAX_RATE_LIMIT_WAIT_SECONDS = 90
_RETRY_AFTER_RE = re.compile(r"try again in (?:(\d+)m)?\s*([\d.]+)s")

try:
    from groq import RateLimitError as _GroqRateLimitError
except ImportError:  # pragma: no cover - groq not installed / different version
    _GroqRateLimitError = None


def _parse_retry_after_seconds(message: str) -> float | None:
    match = _RETRY_AFTER_RE.search(message)
    if not match:
        return None
    minutes = float(match.group(1) or 0)
    seconds = float(match.group(2))
    return minutes * 60 + seconds


def _call_groq(system: str, user: str, temperature: float) -> str:
    from groq import Groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


def _call_gemini(system: str, user: str, temperature: float) -> str:
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    model = genai.GenerativeModel(model_name, system_instruction=system)
    resp = model.generate_content(
        user, generation_config={"temperature": temperature}
    )
    return resp.text or ""


def complete(system: str, user: str, temperature: float = 0.2) -> str:
    """Call the configured LLM provider with retry on transient failures."""
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            if LLM_PROVIDER == "gemini":
                return _call_gemini(system, user, temperature)
            return _call_groq(system, user, temperature)
        except Exception as e:  # noqa: BLE001 - deliberately broad, we retry
            last_err = e
            if attempt >= MAX_RETRIES:
                break

            if _GroqRateLimitError is not None and isinstance(e, _GroqRateLimitError):
                suggested = _parse_retry_after_seconds(str(e))
                wait = min(suggested + 2, MAX_RATE_LIMIT_WAIT_SECONDS) if suggested else MAX_RATE_LIMIT_WAIT_SECONDS
                print(f"  [rate limit] waiting {wait:.0f}s before retrying (Groq daily quota)...")
            else:
                wait = RETRY_BACKOFF_SECONDS * attempt
            time.sleep(wait)

    is_rate_limit = _GroqRateLimitError is not None and isinstance(last_err, _GroqRateLimitError)
    if is_rate_limit:
        raise RuntimeError(
            f"Groq daily token quota exhausted for model "
            f"'{os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}' even after waiting. "
            f"Groq tracks this limit PER MODEL, so switching GROQ_MODEL in your .env "
            f"to a different model (e.g. llama-3.1-8b-instant) gives you a separate, "
            f"likely-untouched quota. Alternatively wait for the daily window to roll "
            f"over, or set RERANK_BACKEND=cross_encoder in .env to cut token usage "
            f"substantially (reranking is one of the most frequent LLM calls in this "
            f"graph). Last error: {last_err!r}"
        ) from last_err
    raise RuntimeError(
        f"LLM call failed after {MAX_RETRIES} attempts using provider="
        f"'{LLM_PROVIDER}'. This is usually either (a) no/expired API key "
        f"in .env, or (b) no network access to the provider's API from "
        f"this machine/sandbox — not a bug in the graph itself. "
        f"Last error: {last_err!r}"
    ) from last_err