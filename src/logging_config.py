"""Central place to quiet third-party logging noise. Import and call
configure_quiet_logging() as the very first thing in any entry point
(main.py, evals/run_eval.py, and the MCP server subprocess) — env vars
here only take effect if set before the noisy libraries are imported.
"""
from __future__ import annotations

import logging
import os
import warnings


def configure_quiet_logging() -> None:
    level_name = os.getenv("LOG_LEVEL", "WARNING")

    # Must be set before sentence_transformers/huggingface_hub import to
    # fully take effect (they read these at import time).
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    logging.basicConfig(level=level_name)
    # basicConfig() is a no-op if a handler already exists (e.g. mcp's
    # FastMCP installs its own on import) — force the level explicitly so
    # this works regardless of import order.
    logging.getLogger().setLevel(level_name)
    for noisy in (
        "mcp",
        "httpx",
        "httpcore",
        "sentence_transformers",
        "huggingface_hub",
        "chromadb",
        "ddgs",
        "urllib3",
    ):
        logging.getLogger(noisy).setLevel(level_name)

    # Some pages legitimately return an empty body (or a non-HTML response).
    # trafilatura logs those expected fetch failures at ERROR even though
    # fetch_page returns a soft failure that the graph already handles.
    logging.getLogger("trafilatura").setLevel(logging.CRITICAL)

    # pydantic_settings' "IncompleteFieldDefinitionWarning" and similar are
    # raised via the warnings module, not logging — separate suppression.
    warnings.filterwarnings("ignore", module="pydantic_settings")
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
