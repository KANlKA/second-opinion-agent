"""Thin LLM client wrapper. Defaults to Groq (free tier, fast); can switch
to Gemini by setting LLM_PROVIDER=gemini in .env. Includes basic retry.
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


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
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    raise RuntimeError(f"LLM call failed after {MAX_RETRIES} attempts") from last_err
