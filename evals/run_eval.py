"""Runs all questions in questions.json twice each:
  - cold: against a freshly emptied Chroma collection (forces full web search)
  - warm: immediately after, against the now-seeded memory from the cold run
           (tests retrieval quality / memory hit rate)

Writes evals/results/<timestamp>/raw.json and summary.md with the three
headline numbers:
  - critique_loop_trigger_rate  (agentic reliability, measured on cold runs)
  - retrieval_precision         (RAG quality, measured on warm runs — scored
                                  interactively at the end of the script)
  - memory_hit_rate             (RAG payoff, measured on warm runs)

Usage:
    python evals/run_eval.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.graph import build_graph  # noqa: E402

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_DIR = Path(__file__).parent / "results"
CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", "./data/chroma_db"))
SLEEP_BETWEEN_QUESTIONS_SECONDS = 2  # be polite to DuckDuckGo


def reset_memory() -> None:
    if CHROMA_DB_DIR.exists():
        shutil.rmtree(CHROMA_DB_DIR)
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)


def run_one(app, question: str) -> dict:
    state = app.invoke({"query": question, "loop_count": 0, "used_web_search": False})
    return {
        "question": question,
        "coverage": state.get("coverage"),
        "used_web_search": state.get("used_web_search", False),
        "loop_count": state.get("loop_count", 0),
        "critique_notes": state.get("critique_notes", []),
        "retrieved_chunks": [
            {"url": c["url"], "score": c["score"], "text": c["text"][:200]}
            for c in state.get("retrieved_chunks", [])
        ],
        "final_answer": state.get("final_answer", ""),
    }


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text())
    app = build_graph()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_DIR / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = {"cold": [], "warm": []}

    print(f"Running {len(questions)} questions COLD (fresh memory)...\n")
    reset_memory()
    for q in questions:
        print(f"  [cold] {q['id']}: {q['question']}")
        result = run_one(app, q["question"])
        result["id"] = q["id"]
        raw["cold"].append(result)
        time.sleep(SLEEP_BETWEEN_QUESTIONS_SECONDS)

    print(f"\nRunning {len(questions)} questions WARM (memory seeded by cold run)...\n")
    for q in questions:
        print(f"  [warm] {q['id']}: {q['question']}")
        result = run_one(app, q["question"])
        result["id"] = q["id"]
        raw["warm"].append(result)
        time.sleep(SLEEP_BETWEEN_QUESTIONS_SECONDS)

    (out_dir / "raw.json").write_text(json.dumps(raw, indent=2))

    # --- metric 1: critique-loop trigger rate (cold runs) ---
    triggered = sum(1 for r in raw["cold"] if r["loop_count"] > 0)
    critique_loop_trigger_rate = triggered / len(raw["cold"])

    # --- metric 2: memory hit rate (warm runs) ---
    hits = sum(1 for r in raw["warm"] if not r["used_web_search"])
    memory_hit_rate = hits / len(raw["warm"])

    # --- metric 3: retrieval precision (warm runs, scored interactively) ---
    print("\n" + "=" * 70)
    print("Retrieval precision scoring (warm runs)")
    print("For each warm run's top reranked chunks, mark how many were")
    print("actually relevant to the question. Press Enter to skip scoring.")
    print("=" * 70 + "\n")

    precision_scores = []
    for r in raw["warm"]:
        chunks = r["retrieved_chunks"]
        if not chunks:
            continue
        print(f"\nQ: {r['question']}")
        for i, c in enumerate(chunks):
            print(f"  [{i}] ({c['url']}) {c['text']}")
        raw_input = input(f"How many of the {len(chunks)} chunks above were relevant? (blank to skip): ").strip()
        if raw_input:
            try:
                relevant = int(raw_input)
                precision_scores.append(relevant / len(chunks))
            except ValueError:
                pass

    retrieval_precision = sum(precision_scores) / len(precision_scores) if precision_scores else None

    summary = f"""# Eval Summary — {timestamp}

- **Critique-loop trigger rate**: {critique_loop_trigger_rate:.0%} ({triggered}/{len(raw['cold'])} cold runs needed a retry)
- **Retrieval precision**: {f"{retrieval_precision:.0%}" if retrieval_precision is not None else "not scored"}
- **Memory hit rate**: {memory_hit_rate:.0%} ({hits}/{len(raw['warm'])} warm runs answered from memory, no web search)

Raw per-question logs: `raw.json` in this folder.
"""
    (out_dir / "summary.md").write_text(summary)

    print("\n" + summary)
    print(f"Full results written to {out_dir}")


if __name__ == "__main__":
    main()
