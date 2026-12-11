"""Minimal MCP server exposing FPT policy search, ticket CRUD, resources, and triage prompt.

Runs over local stdio by default (for Antigravity, Claude Code, VS Code, or any MCP client),
or Streamable HTTP when invoked with `--http`.

IMPORTANT: Never print or log to stdout while running over stdio — stdout carries JSON-RPC
protocol frames; all diagnostics and audit logs go strictly to stderr.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

import config
from db import init_database
from rag.guardrails import check_input_guardrail, check_output_guardrail
from rag.retriever import search_policies
from ticket_tools import CancelTicket, CreateTicket, TrackTicket, cancel_ticket, create_ticket, track_ticket

logger = logging.getLogger("fpt_mcp")

mcp = MCPServer(
    "fpt-customer-support",
    instructions=(
        "FPT Customer Support MCP server exposing internal policy RAG search, "
        "support ticket CRUD tools, policy document listings, and issue triage prompts."
    ),
)

_DB_INITIALIZED = False


def _ensure_db() -> None:
    global _DB_INITIALIZED
    if not _DB_INITIALIZED:
        init_database()
        _DB_INITIALIZED = True


def _audit(tool_name: str, detail: str) -> None:
    logger.info("MCP_AUDIT tool=%s %s", tool_name, detail)


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

@mcp.tool()
def mcp_search_policies(query: str, source: Optional[str] = None) -> str:
    """Search internal FPT HR, IT security, and Japan case-study documents."""
    guard = check_input_guardrail(query)
    if not guard.allowed:
        _audit("mcp_search_policies", f"blocked={guard.reason}")
        return f"GUARDRAIL BLOCKED ({guard.reason}): {guard.user_message}"

    _audit("mcp_search_policies", f"query={guard.cleaned_query[:80]!r} source={source!r}")
    raw = search_policies.invoke({"query": guard.cleaned_query, "source": source})
    if config.OUTPUT_GUARDRAILS_ENABLED:
        return check_output_guardrail(str(raw)).safe_text
    return str(raw)


@mcp.tool()
def mcp_create_ticket(
    content: str,
    customer_name: str,
    customer_phone: str,
    description: Optional[str] = None,
    email: Optional[str] = None,
) -> str:
    """Create a new FPT support ticket (starts with status Pending)."""
    _ensure_db()
    try:
        payload = CreateTicket(
            content=content,
            description=description,
            customer_name=customer_name,
            customer_phone=customer_phone,
            email=email,
        )
    except ValidationError as exc:
        _audit("mcp_create_ticket", f"validation_error={exc.error_count()}")
        return f"TOOL ERROR (mcp_create_ticket): {exc}"

    _audit("mcp_create_ticket", f"customer={payload.customer_name!r}")
    return str(create_ticket.invoke({"ticket": payload.model_dump()}))


@mcp.tool()
def mcp_track_ticket(ticket_id: str) -> str:
    """Look up an existing FPT support ticket by its ticket_id."""
    _ensure_db()
    try:
        payload = TrackTicket(ticket_id=ticket_id)
    except ValidationError as exc:
        return f"TOOL ERROR (mcp_track_ticket): {exc}"

    _audit("mcp_track_ticket", f"ticket_id={payload.ticket_id!r}")
    return str(track_ticket.invoke({"track": payload.model_dump()}))


@mcp.tool()
def mcp_cancel_ticket(ticket_id: str) -> str:
    """Cancel an existing Pending or InProgress FPT support ticket."""
    _ensure_db()
    try:
        payload = CancelTicket(ticket_id=ticket_id)
    except ValidationError as exc:
        return f"TOOL ERROR (mcp_cancel_ticket): {exc}"

    _audit("mcp_cancel_ticket", f"ticket_id={payload.ticket_id!r}")
    return str(cancel_ticket.invoke({"cancel": payload.model_dump()}))


# ----------------------------------------------------------------------
# Resources
# ----------------------------------------------------------------------

@mcp.resource("fpt://policies")
def list_policy_resources() -> str:
    """List ingested FPT policy and knowledge-base files under data/."""
    data_dir = Path(config.DATA_DIR)
    items: list[dict[str, object]] = []
    if data_dir.exists() and data_dir.is_dir():
        for p in sorted(data_dir.iterdir(), key=lambda path: path.name):
            if p.is_file() and not p.name.startswith("."):
                items.append(
                    {
                        "name": p.name,
                        "extension": p.suffix.lower(),
                        "size_bytes": p.stat().st_size,
                    }
                )
    return json.dumps({"data_dir": data_dir.name, "files": items}, indent=2)


@mcp.resource("fpt://config")
def get_public_config() -> str:
    """Return non-secret runtime settings for the FPT customer support system."""
    return json.dumps(
        {
            "chatbot_model": config.CHATBOT_MODEL,
            "embedding_model": config.EMBEDDING_MODEL,
            "rerank_model": config.RERANK_MODEL,
            "multi_agent_mode": config.MULTI_AGENT_MODE,
            "hitl_enabled": config.HITL_ENABLED,
            "response_cache_enabled": config.RESPONSE_CACHE_ENABLED,
            "response_cache_threshold": config.RESPONSE_CACHE_THRESHOLD,
            "tracing_enabled": config.TRACING_ENABLED,
        },
        indent=2,
    )


# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

@mcp.prompt()
def triage_issue(issue: str, employee_name: str = "") -> str:
    """Generate a structured FPT customer support triage prompt."""
    who = f"Employee: {employee_name.strip()}\n" if employee_name.strip() else ""
    return (
        "Triage the following FPT employee support request:\n"
        f"{who}"
        f"Issue: {issue.strip()}\n\n"
        "Steps:\n"
        "1. Search internal policies via `mcp_search_policies` for internal rules or error codes.\n"
        "2. Check `fpt://policies` if unsure which document covers the topic.\n"
        "3. If action from support staff is required and name + phone are available, "
        "open a ticket with `mcp_create_ticket` (otherwise ask the user for missing contact fields)."
    )


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(levelname)s [%(name)s] %(message)s",
    )
    _ensure_db()
    if "--http" in sys.argv:
        port = int(os.getenv("MCP_PORT", "8080"))
        mcp.run(transport="streamable-http", host="127.0.0.1", port=port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
