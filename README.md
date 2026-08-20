# Second Opinion — Research Agent with Memory + Self-Critique

A LangGraph agent that researches a query by first checking its own local
memory (a Chroma vector store of everything it has researched before), then
filling gaps with live web search via an MCP server, drafting an answer, and
critiquing its own draft before finalizing it.

```
plan → query_memory (RAG) → assess_coverage → [search → fetch → embed_and_store]* → draft → critique → (loop ≤2) → final_answer
```

## Why it's structured this way

- **RAG and web search are two halves of one job.** `assess_coverage` is the
  explicit decision point: look at what memory returned and decide
  `sufficient` / `partial` / `empty` before deciding whether to spend a web
  search call.
- **MCP is a real client/server boundary**, not just imported functions. The
  graph talks to `web_search`, `fetch_page`, and `query_memory` as MCP tools
  over stdio. This mirrors how MCP is actually used in production agent
  stacks.
- **The critique loop is capped (`loop_count < 2`)** so a stubborn query
  can't spin forever — this is enforced in `state.py`'s schema and checked
  in `graph.py`'s conditional edge, not just in prose.

## Repo structure

```
second-opinion-agent/
├── README.md
├── .env.example
├── requirements.txt
├── src/
│   ├── graph.py                # LangGraph StateGraph wiring
│   ├── state.py                # shared state schema
│   ├── llm.py                  # LLM client wrapper (Groq or Gemini)
│   ├── nodes/
│   │   ├── plan.py
│   │   ├── retrieve.py
│   │   ├── assess_coverage.py
│   │   ├── search_fetch.py
│   │   ├── draft.py
│   │   ├── embed_store.py
│   │   └── critique.py
│   ├── mcp_server/
│   │   ├── server.py           # MCP server: web_search, fetch_page, query_memory
│   │   └── tools.py            # tool implementations
│   └── rag/
│       ├── embeddings.py       # sentence-transformers (local) or Gemini embeddings
│       ├── store.py            # Chroma client + add/query helpers
│       └── rerank.py           # top-10 -> top-3 rerank
├── evals/
│   ├── questions.json          # 10 trick questions
│   ├── run_eval.py             # cold + warm runs, computes the 3 metrics
│   └── results/                # eval output lands here (gitignored)
├── data/
│   └── chroma_db/              # persistent local vector store (gitignored)
├── main.py                     # CLI entry point: `python main.py "your question"`
└── demo/
    └── demo.gif                # (add your own recorded run here)
```

## Setup

### 1. Prerequisites
- Python 3.10+
- A free [Groq](https://console.groq.com/keys) API key (fast, free-tier LLM
  calls) — or swap in Gemini, see `src/llm.py`.

### 2. Install

```bash
cd second-opinion-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run will also download the local embedding model
(`sentence-transformers/all-MiniLM-L6-v2`, ~80MB, CPU-only, no API key,
cached under `~/.cache/torch` after that).

### 3. Configure

```bash
cp .env.example .env
# then edit .env and paste your key:
# GROQ_API_KEY=gsk_...
```

### 4. Run a single query (starts the MCP server automatically)

```bash
python main.py "What is the current status of the EU AI Act?"
```

This will:
1. Query local memory (empty on first run → `coverage: empty`)
2. Search the web + fetch pages via the MCP server
3. Embed and store what it found into `data/chroma_db/`
4. Draft an answer, critique it, loop if needed
5. Print the final answer + sources

Run it again with a similar question and you'll see `coverage: sufficient`
or `partial` — that's the memory hit kicking in.

### 5. Run the eval suite

```bash
python evals/run_eval.py
```

This runs all 10 questions in `evals/questions.json` twice each — once
as an isolated cold/warm pair: a fresh empty Chroma collection (`cold`),
then the memory seeded by that same question (`warm`). The eval uses its own
temporary Chroma directory, so it never deletes interactive memory.

- `evals/results/<timestamp>/raw.json` — full per-question logs
- `evals/results/<timestamp>/summary.md` — the three headline numbers:
  - **Critique-loop trigger rate** — % of cold runs where critique caught a
    real gap and forced a retry
  - **Retrieval precision** — of the top-3 reranked chunks, what fraction
    were actually relevant (scored manually, prompted for at the end of
    the run)
  - **Memory hit rate** — % of warm runs that answered from memory without
    any web search at all

### 6. Run the MCP server standalone (optional, for debugging tools directly)

```bash
python -m src.mcp_server.server
```

Then point any MCP-compatible client (e.g. the MCP Inspector) at it to call
`web_search`, `fetch_page`, or `query_memory` directly.

## Notes on the free/local choices

- **Embeddings**: default is `sentence-transformers/all-MiniLM-L6-v2`,
  runs on CPU, zero API calls. Set `EMBEDDING_PROVIDER=gemini` in `.env` to
  use Gemini's free-tier embedding endpoint instead (needs `GEMINI_API_KEY`).
- **Web search**: `ddgs` (DuckDuckGo), no API key required. Rate-limited by
  DuckDuckGo itself if you hammer it — the eval script sleeps briefly
  between questions to stay under that.
- **Vector store**: Chroma's local persistent client, stored in
  `data/chroma_db/`. Delete that folder to reset memory to empty.
- **Groq limits**: a `429` means the selected model's quota is exhausted.
  Wait for the provider's retry window, choose another available Groq model
  in `.env`, or use Gemini. The CLI reports this without a traceback.
