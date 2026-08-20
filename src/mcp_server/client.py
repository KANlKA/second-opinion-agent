"""Small helper that launches src/mcp_server/server.py as a subprocess and
calls its tools over stdio. Nodes use this instead of importing tools.py
directly, so the graph genuinely goes through the MCP boundary.
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _server_params() -> StdioServerParameters:
    # Build fresh on every call (not once at import time) and pass the
    # current os.environ explicitly, so a caller that sets env vars before
    # calling — e.g. evals/run_eval.py overriding CHROMA_DB_DIR to point at
    # an eval-only directory instead of the real one — is reliably picked
    # up by the subprocess rather than depending on implicit inheritance.
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server.server"],
        env=dict(os.environ),
    )


@asynccontextmanager
async def mcp_session():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


async def call_tool(name: str, arguments: dict) -> dict | list:
    async with mcp_session() as session:
        result = await session.call_tool(name, arguments)
        # FastMCP returns content blocks; tools here return JSON-serializable
        # python objects, surfaced as a single structured content block.
        if result.structuredContent is not None:
            data = result.structuredContent
            # MCP's structured-content spec requires a top-level JSON
            # object, so FastMCP auto-wraps a tool that returns a bare
            # list as {"result": [...]}. Our tools that return list[dict]
            # (web_search, query_memory) get wrapped this way; unwrap it
            # so callers see the plain list they expect. Tools that
            # natively return a dict (fetch_page) are NOT wrapped and
            # pass through unchanged.
            if isinstance(data, dict) and set(data.keys()) == {"result"}:
                return data["result"]
            return data
        # fallback: first text block, parsed as JSON
        import json

        for block in result.content:
            if block.type == "text":
                return json.loads(block.text)
        return {}