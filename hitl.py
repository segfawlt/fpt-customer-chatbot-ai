"""Human-in-the-Loop (HITL) approval helpers for sensitive mutating tools.

Covers both graph topologies:
  - Sequential baton-pass (agentic_graph.py): pauses inside make_tool_node_with_fallback().
  - Parallel harness (harness_graph.py): workers queue sensitive writes, and the
    LLM-free approval_gate node pauses once per write without replaying worker LLMs.
"""

import logging
from typing import Any, Optional

from langgraph.types import interrupt

import config

logger = logging.getLogger(__name__)

SENSITIVE_TOOLS: frozenset[str] = frozenset(
    {
        "create_ticket",
        "update_ticket",
        "cancel_ticket",
        "book_room",
        "update_booking",
        "cancel_booking",
    }
)

_ACTION_LABELS: dict[str, str] = {
    "create_ticket": "Create support ticket",
    "update_ticket": "Update support ticket",
    "cancel_ticket": "Cancel support ticket",
    "book_room": "Book meeting room",
    "update_booking": "Update meeting room booking",
    "cancel_booking": "Cancel meeting room booking",
}

_POSITIVE_TOKENS: frozenset[str] = frozenset({"y", "yes", "approve", "approved", "confirm", "ok", "1", "true"})


def is_hitl_enabled(hitl_enabled: Optional[bool] = None) -> bool:
    """Return explicit override when provided, else current config.HITL_ENABLED."""
    if hitl_enabled is not None:
        return bool(hitl_enabled)
    return bool(config.HITL_ENABLED)


def _flatten_args(args: dict[str, Any]) -> dict[str, Any]:
    """Flatten one nested payload key (`ticket`, `booking`, `update`, `cancel`, etc.) for display."""
    flat: dict[str, Any] = {}
    for key, value in (args or {}).items():
        if isinstance(value, dict):
            for sub_key, sub_val in value.items():
                if sub_val is not None:
                    flat[sub_key] = sub_val
        elif value is not None:
            flat[key] = value
    return flat


def format_approval_prompt(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Build structured + human-readable approval payload for CLI, UI, and tests."""
    label = _ACTION_LABELS.get(tool_name, tool_name)
    flat_args = _flatten_args(args)
    field_lines = [f"- {k.replace('_', ' ')}: {v}" for k, v in flat_args.items()]
    details = "\n".join(field_lines) if field_lines else "- (no arguments)"
    summary = f"Approval required: {label}\n{details}"
    return {
        "type": "tool_approval",
        "tool_name": tool_name,
        "action_label": label,
        "args": flat_args,
        "summary": summary,
    }


def parse_approval_decision(response: Any) -> tuple[bool, str]:
    """Normalize CLI string, UI dict, or boolean resume payloads into (approved, reason)."""
    if isinstance(response, bool):
        return response, ""
    if isinstance(response, dict):
        approved = bool(response.get("approved"))
        reason = str(response.get("reason") or "").strip()
        return approved, reason
    text = str(response or "").strip()
    lowered = text.lower()
    if lowered in _POSITIVE_TOKENS:
        return True, ""
    if lowered in ("n", "no", "reject", "rejected", "cancel", "decline", "declined", "0", "false", ""):
        return False, ""
    return False, text


def log_approval_decision(
    tool_name: str,
    args: dict[str, Any],
    approved: bool,
    reason: str = "",
) -> None:
    """Emit a structured INFO audit log line for every human approval decision."""
    status = "APPROVED" if approved else "REJECTED"
    flat = _flatten_args(args)
    logger.info(
        "HITL %s tool=%s args=%s reason=%r",
        status,
        tool_name,
        flat,
        reason,
    )


def make_rejection_message(tool_name: str, reason: str = "") -> str:
    """Build an observation informing the specialist that the user declined the write."""
    label = _ACTION_LABELS.get(tool_name, tool_name)
    suffix = f" Reason: {reason}." if reason else ""
    return (
        f"ACTION CANCELED BY USER: The user declined to approve '{label}' ({tool_name})."
        f"{suffix} Do NOT retry this write automatically — acknowledge the cancellation "
        "and ask the user what they would like to change or do instead."
    )


def request_tool_approval(tool_name: str, args: dict[str, Any]) -> tuple[bool, str]:
    """Pause execution via LangGraph interrupt() until a human approves or declines."""
    prompt_payload = format_approval_prompt(tool_name, args)
    response = interrupt(prompt_payload)
    approved, reason = parse_approval_decision(response)
    log_approval_decision(tool_name, args, approved, reason)
    return approved, reason


def extract_pending_interrupts(graph: Any, run_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Inspect graph state tasks and return normalized pending HITL interrupt payloads."""
    if graph is None or not hasattr(graph, "get_state"):
        return []
    try:
        snapshot = graph.get_state(run_config)
    except Exception:  # noqa: BLE001
        return []
    tasks = getattr(snapshot, "tasks", None) or ()
    pending: list[dict[str, Any]] = []
    for task in tasks:
        for intr in getattr(task, "interrupts", None) or ():
            val = getattr(intr, "value", intr)
            if isinstance(val, dict):
                pending.append(dict(val))
            else:
                pending.append({"type": "tool_approval", "summary": str(val)})
    return pending
