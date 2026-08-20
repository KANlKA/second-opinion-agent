"""CLI entry point.

Usage:
    python main.py "What is the current status of the EU AI Act?"
"""
from __future__ import annotations

import sys

from src.logging_config import configure_quiet_logging

configure_quiet_logging()

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from src.graph import build_graph  # noqa: E402  (after load_dotenv/logging)
from src.llm import LLMCallError  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python main.py "your question"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    app = build_graph()

    print(f"\n> Researching: {query}\n")
    try:
        final_state = app.invoke({"query": query, "loop_count": 0, "used_web_search": False})
    except LLMCallError as exc:
        print(f"Research could not complete: {exc}", file=sys.stderr)
        sys.exit(2)

    print("=" * 70)
    print("COVERAGE:", final_state.get("coverage"))
    print("USED WEB SEARCH:", final_state.get("used_web_search"))
    print("CRITIQUE LOOPS:", final_state.get("loop_count"))
    if final_state.get("critique_notes"):
        print("REMAINING CRITIQUE NOTES:", final_state["critique_notes"])
    print("=" * 70)
    print("\nFINAL ANSWER:\n")
    print(final_state.get("final_answer", "(no answer produced)"))
    print()


if __name__ == "__main__":
    main()
