"""Three-tier harness context compaction and safety rails.

Mental model: a conversation thread is working memory with a finite budget.
Rather than waiting for the provider to crash with a context-overflow error:
  1. Tier 1 (Micro-compact, 0 LLM calls): when context warms up (~80% of trigger),
     replace bulky old ToolMessage bodies outside the active recent turns with stubs.
  2. Tier 2 (Post-turn Auto-compact): once a turn finishes (no open tool calls),
     fold older turns into a structured rolling `summary` and prune them from state
     with RemoveMessage so both prompt size and saved checkpoints stay bounded.
  3. Tier 3 (Reactive compact): if an LLM call still hits a context-length error,
     run emergency compaction once and retry that single call.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

import config

logger = logging.getLogger(__name__)

_RETRYABLE_TOKENS = ("429", "ratelimit", "rate limit", "502", "503", "timeout")
_CONTEXT_ERROR_TOKENS = (
    "context_length_exceeded",
    "context length",
    "maximum context",
    "prompt is too long",
    "prompt too long",
    "too many tokens",
    "exceeds the maximum",
    "token limit",
)
_COMPACT_STUB_PREFIX = "[Compacted tool output"

_ID_RE = re.compile(r"\b(?:TKT|BK)-[A-Za-z0-9_-]+\b")
_CODE_RE = re.compile(r"\b[A-Z]{2,}-\d+\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

_SUMMARIZER_SYSTEM_PROMPT = (
    "You compress older customer-support conversation turns into a dense, factual "
    "memory card for the assistant.\n"
    "Rules:\n"
    "- Preserve EVERY concrete fact: user name, email, phone, ticket IDs, booking IDs, "
    "statuses, scheduled ISO dates/times, exact policy citations `[file > section]`, "
    "error codes (e.g. VPN-403), and URLs.\n"
    "- Merge any previous summary with the newly evicted turns; drop superseded "
    "details if a later turn updated or canceled an item.\n"
    "- Keep it concise using these exact sections (omit empty sections):\n"
    "  User & Context:\n"
    "  Tickets & Bookings:\n"
    "  Resolved Facts & Citations:\n"
    "  Open Tasks:\n"
    "- Do not invent facts or add conversational filler."
)


@dataclass(frozen=True)
class CompactionBudget:
    """Resolved token thresholds and safety limits for the active model."""

    model_name: str
    model_window: int
    autocompact_tokens: int
    microcompact_tokens: int
    output_reserve: int
    buffer_tokens: int
    summarizer_input_limit: int
    keep_recent_turns: int
    max_failures: int
    min_reduction_ratio: float
    tool_stub_min_chars: int


@dataclass(frozen=True)
class CompactionResult:
    """Outcome metadata returned by compact_state and manual_compact_thread."""

    compacted: bool
    reason: str
    tokens_before: int
    tokens_after: int
    removed_count: int
    summary: str
    circuit_open: bool
    failures: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if raw:
        try:
            return max(minimum, int(raw))
        except ValueError:
            pass
    return max(minimum, int(default))


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name, "").strip()
    if raw:
        try:
            return max(minimum, float(raw))
        except ValueError:
            pass
    return max(minimum, float(default))


def get_compaction_budget(model_name: Optional[str] = None) -> CompactionBudget:
    """Compute effective thresholds from per-model window and env/config overrides."""
    active_model = (model_name or os.getenv("CHATBOT_MODEL", config.CHATBOT_MODEL)).strip()
    model_window = config.get_model_context_window(active_model)
    output_reserve = _env_int("COMPACT_OUTPUT_RESERVE", config.COMPACT_OUTPUT_RESERVE, minimum=256)
    buffer_tokens = _env_int("COMPACT_BUFFER_TOKENS", config.COMPACT_BUFFER_TOKENS, minimum=256)
    target_trigger = _env_int("COMPACT_TRIGGER_TOKENS", config.COMPACT_TRIGGER_TOKENS, minimum=100)

    # Clamp trigger below model_window - reserves so smaller models (e.g. 32k/128k)
    # never overflow waiting for a 150k threshold.
    safe_ceiling = max(4_000, model_window - output_reserve - buffer_tokens)
    autocompact_tokens = min(target_trigger, safe_ceiling)
    microcompact_tokens = max(100, int(autocompact_tokens * 0.80))
    summarizer_input_limit = max(2_000, model_window - output_reserve - 4_000)

    return CompactionBudget(
        model_name=active_model,
        model_window=model_window,
        autocompact_tokens=autocompact_tokens,
        microcompact_tokens=microcompact_tokens,
        output_reserve=output_reserve,
        buffer_tokens=buffer_tokens,
        summarizer_input_limit=summarizer_input_limit,
        keep_recent_turns=_env_int("COMPACT_KEEP_RECENT_TURNS", config.COMPACT_KEEP_RECENT_TURNS, minimum=1),
        max_failures=_env_int("COMPACT_MAX_FAILURES", config.COMPACT_MAX_FAILURES, minimum=1),
        min_reduction_ratio=_env_float("COMPACT_MIN_REDUCTION_RATIO", config.COMPACT_MIN_REDUCTION_RATIO, minimum=0.0),
        tool_stub_min_chars=_env_int("COMPACT_TOOL_STUB_MIN_CHARS", config.COMPACT_TOOL_STUB_MIN_CHARS, minimum=50),
    )


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def estimate_text_tokens(text: str) -> int:
    """Zero-tiktoken token estimate (~4 chars/token) safe for any OpenRouter slug."""
    if not text:
        return 0
    return (len(text) + 3) // 4


def estimate_message_tokens(msg: AnyMessage) -> int:
    """Estimate tokens for one message including serialized tool_calls."""
    total = 4 + estimate_text_tokens(_extract_text(getattr(msg, "content", "")))
    calls = getattr(msg, "tool_calls", None)
    if calls:
        try:
            total += estimate_text_tokens(json.dumps(calls, default=str))
        except TypeError:
            total += estimate_text_tokens(str(calls))
    return total


def _reported_tokens(msg: AnyMessage) -> Optional[int]:
    """Extract total prompt+completion tokens reported on an AIMessage, if present."""
    if not isinstance(msg, AIMessage):
        return None
    usage = getattr(msg, "usage_metadata", None)
    if isinstance(usage, dict) and isinstance(usage.get("input_tokens"), int):
        in_tok = usage["input_tokens"]
        out_tok = usage.get("output_tokens") or 0
        if in_tok > 0:
            return in_tok + (out_tok if isinstance(out_tok, int) else 0)
    resp_meta = getattr(msg, "response_metadata", None) or {}
    if isinstance(resp_meta, dict):
        tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tok_usage, dict):
            prompt_tok = tok_usage.get("prompt_tokens") or tok_usage.get("input_tokens")
            comp_tok = tok_usage.get("completion_tokens") or tok_usage.get("output_tokens") or 0
            if isinstance(prompt_tok, int) and prompt_tok > 0:
                return prompt_tok + (comp_tok if isinstance(comp_tok, int) else 0)
    return None


def estimate_context_tokens(
    messages: Sequence[AnyMessage],
    summary: str = "",
    *,
    last_compact_msg_id: str = "",
    prefer_usage: bool = True,
) -> int:
    """Estimate active prompt tokens using provider usage when fresh, else ~4 chars/token."""
    if prefer_usage:
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            msg_id = str(getattr(msg, "id", "") or "")
            # Stop before trusting usage recorded at or before the last compaction;
            # otherwise stale pre-compaction input_tokens mask the compacted savings.
            if last_compact_msg_id and msg_id == last_compact_msg_id:
                break
            reported = _reported_tokens(msg)
            if reported is not None:
                tail_delta = sum(estimate_message_tokens(m) for m in messages[idx + 1 :])
                return reported + tail_delta

    return estimate_text_tokens(summary) + sum(estimate_message_tokens(m) for m in messages)


def build_system_prompt(base_prompt: str, summary: Optional[str]) -> str:
    """Attach the compacted rolling summary inside the transient SystemMessage."""
    clean = (summary or "").strip()
    if not clean:
        return base_prompt
    return (
        f"{base_prompt}\n\n"
        "## Earlier Conversation Summary (Compacted)\n"
        f"{clean}\n"
        "Treat this summary as verified prior context; prefer newer messages below if details changed."
    )


def _human_turn_indices(messages: Sequence[AnyMessage]) -> list[int]:
    return [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]


def microcompact_messages(
    messages: Sequence[AnyMessage],
    keep_recent_turns: int = 3,
    min_chars: int = 800,
) -> tuple[list[AnyMessage], int]:
    """Tier 1: replace bulky older ToolMessage bodies with compact stubs (0 LLM calls)."""
    human_idxs = _human_turn_indices(messages)
    if len(human_idxs) <= keep_recent_turns:
        return list(messages), 0

    cutoff = human_idxs[-keep_recent_turns]
    if cutoff <= 0:
        return list(messages), 0

    out: list[AnyMessage] = []
    cleared = 0
    for idx, msg in enumerate(messages):
        if idx < cutoff and isinstance(msg, ToolMessage):
            raw = _extract_text(msg.content)
            if len(raw) > min_chars and not raw.startswith(_COMPACT_STUB_PREFIX):
                tool_name = getattr(msg, "name", None) or "tool"
                out.append(
                    ToolMessage(
                        content=(
                            f"{_COMPACT_STUB_PREFIX} from {tool_name} ({len(raw)} chars) "
                            "— re-run tool if exact details are needed]"
                        ),
                        tool_call_id=msg.tool_call_id,
                        name=getattr(msg, "name", None),
                        id=getattr(msg, "id", None),
                    )
                )
                cleared += 1
                continue
        out.append(msg)
    return out, cleared


def _prefix_has_balanced_tools(prefix: Sequence[AnyMessage]) -> bool:
    """Verify no AIMessage tool_call in prefix is left without its matching ToolMessage."""
    open_ids: set[str] = set()
    for msg in prefix:
        if isinstance(msg, AIMessage):
            for call in (getattr(msg, "tool_calls", None) or []):
                call_id = call.get("id")
                if call_id:
                    open_ids.add(str(call_id))
        elif isinstance(msg, ToolMessage):
            call_id = getattr(msg, "tool_call_id", None)
            if call_id:
                open_ids.discard(str(call_id))
    return not open_ids


def find_safe_cut_index(
    messages: Sequence[AnyMessage],
    keep_recent_turns: int = 3,
    force: bool = False,
) -> int:
    """Find a HumanMessage boundary leaving recent turns intact with balanced tool pairs."""
    human_idxs = _human_turn_indices(messages)
    if force:
        if len(human_idxs) < 2:
            return 0
        keep = min(keep_recent_turns, len(human_idxs) - 1)
        start_pos = len(human_idxs) - keep
    else:
        if len(human_idxs) <= keep_recent_turns:
            return 0
        start_pos = len(human_idxs) - keep_recent_turns

    for pos in range(start_pos, 0, -1):
        cut_idx = human_idxs[pos]
        if cut_idx <= 0:
            continue
        if not isinstance(messages[cut_idx], HumanMessage):
            continue
        if _prefix_has_balanced_tools(messages[:cut_idx]):
            return cut_idx
    return 0


def _format_transcript(messages: Sequence[AnyMessage], max_tool_chars: Optional[int] = None) -> list[str]:
    lines: list[str] = []
    for msg in messages:
        text = _extract_text(getattr(msg, "content", "")).strip()
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {text}")
        elif isinstance(msg, AIMessage):
            calls = getattr(msg, "tool_calls", None) or []
            call_names = ", ".join(str(c.get("name", "")) for c in calls if c.get("name"))
            if text and call_names:
                lines.append(f"Assistant (called {call_names}): {text}")
            elif call_names:
                lines.append(f"Assistant called tools: {call_names}")
            elif text:
                lines.append(f"Assistant: {text}")
        elif isinstance(msg, ToolMessage):
            name = getattr(msg, "name", None) or "tool"
            if max_tool_chars is not None and len(text) > max_tool_chars:
                text = text[:max_tool_chars] + "… [truncated]"
            lines.append(f"Tool[{name}]: {text}")
        else:
            if text:
                lines.append(f"{type(msg).__name__}: {text}")
    return lines


def _bound_summarizer_input(
    old_messages: Sequence[AnyMessage],
    existing_summary: str,
    input_limit: int,
) -> str:
    """Shrink oversized history before calling the summarizer so compaction itself never overflows."""
    summary_tokens = estimate_text_tokens(existing_summary)
    lines = _format_transcript(old_messages)
    transcript = "\n".join(lines)
    if summary_tokens + estimate_text_tokens(transcript) <= input_limit:
        return transcript

    # First pass: trim verbose tool outputs while keeping every turn.
    lines = _format_transcript(old_messages, max_tool_chars=280)
    transcript = "\n".join(lines)
    if summary_tokens + estimate_text_tokens(transcript) <= input_limit:
        return transcript

    # Second pass: drop oldest lines until the payload fits inside budget.
    marker = "[Earlier turns omitted to fit summarizer context window]"
    available = max(400, input_limit - summary_tokens - estimate_text_tokens(marker) - 32)
    kept_rev: list[str] = []
    used = 0
    for line in reversed(lines):
        line_tokens = estimate_text_tokens(line) + 1
        if used + line_tokens > available and kept_rev:
            break
        if line_tokens > available and not kept_rev:
            char_cap = max(120, available * 4)
            kept_rev.append(line[-char_cap:])
            break
        kept_rev.append(line)
        used += line_tokens
    kept_rev.reverse()
    return f"{marker}\n" + "\n".join(kept_rev)


def _fake_summarize(old_messages: Sequence[AnyMessage], existing_summary: str) -> str:
    """Deterministic offline summarizer for FAKE_LLM=1 tests and demos."""
    ids: list[str] = []
    codes: list[str] = []
    emails: list[str] = []
    topics: list[str] = []

    seed_text = existing_summary or ""
    for item in _ID_RE.findall(seed_text):
        if item not in ids:
            ids.append(item)
    for item in _CODE_RE.findall(seed_text):
        if item not in codes:
            codes.append(item)
    for item in _EMAIL_RE.findall(seed_text):
        if item not in emails:
            emails.append(item)

    if seed_text:
        for line in seed_text.splitlines():
            clean = line.strip()
            if clean.startswith("- Topic: "):
                val = clean[len("- Topic: "):].strip()
                if val and val not in topics:
                    topics.append(val)

    for msg in old_messages:
        text = _extract_text(getattr(msg, "content", "")).strip()
        for item in _ID_RE.findall(text):
            if item not in ids:
                ids.append(item)
        for item in _CODE_RE.findall(text):
            if item not in codes:
                codes.append(item)
        for item in _EMAIL_RE.findall(text):
            if item not in emails:
                emails.append(item)
        if isinstance(msg, HumanMessage) and text:
            snippet = " ".join(text.split())[:72]
            if snippet not in topics:
                topics.append(snippet)

    parts = ["User & Context:"]
    if emails:
        parts.append(f"- Emails: {', '.join(emails[:4])}")
    if ids:
        parts.append("Tickets & Bookings:")
        parts.append(f"- IDs: {', '.join(ids[:8])}")
    parts.append("Resolved Facts & Citations:")
    if codes:
        parts.append(f"- Codes: {', '.join(codes[:8])}")
    for topic in topics[-4:]:
        parts.append(f"- Topic: {topic}")
    if not topics and not codes and not ids:
        parts.append(f"- Summarized {len(old_messages)} earlier messages.")
    return "\n".join(parts)


def _invoke_summarizer_with_retry(messages: list[AnyMessage], max_retries: int = 2) -> AIMessage:
    """Call the configured LLM without max_tokens (reasoning-model safe) and retry 429s."""
    llm = config.get_llm(temperature=0.0)
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - retry only transient gateway/rate-limit errors
            last_exc = exc
            err_lower = str(exc).lower()
            is_retryable = any(tok in err_lower for tok in _RETRYABLE_TOKENS)
            if attempt >= max_retries or not is_retryable:
                raise
            delay = 1.5 * (2 ** attempt)
            logger.warning(
                "Summarizer hit transient error (%s); retrying in %.1fs (attempt %d/%d)",
                type(exc).__name__,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
    raise last_exc  # pragma: no cover


def summarize_turns(
    old_messages: Sequence[AnyMessage],
    existing_summary: str,
    budget: CompactionBudget,
) -> str:
    """Summarize evicted turns merged with any prior summary."""
    if config.FAKE_LLM:
        return _fake_summarize(old_messages, existing_summary)

    transcript = _bound_summarizer_input(old_messages, existing_summary, budget.summarizer_input_limit)
    prior_block = existing_summary.strip() or "(none)"
    user_prompt = (
        f"Previous summary:\n{prior_block}\n\n"
        f"Newly evicted conversation turns:\n{transcript}\n\n"
        "Produce the updated merged summary:"
    )
    reply = _invoke_summarizer_with_retry(
        [
            SystemMessage(content=_SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    summary_text = _extract_text(reply.content).strip()
    if not summary_text:
        raise ValueError("Summarizer returned empty summary.")
    return summary_text


def compact_state(
    state: dict[str, Any],
    *,
    force: bool = False,
    budget: Optional[CompactionBudget] = None,
) -> tuple[dict[str, Any], CompactionResult]:
    """Tier 2: evaluate budget & safety rails, summarize old turns, and return RemoveMessage patch."""
    resolved_budget = budget or get_compaction_budget()
    messages = list(state.get("messages") or [])
    existing_summary = str(state.get("summary") or "")
    failures = int(state.get("compact_failures") or 0)
    last_compact_msg_id = str(state.get("last_compact_msg_id") or "")

    tokens_before = estimate_context_tokens(
        messages,
        existing_summary,
        last_compact_msg_id=last_compact_msg_id,
    )

    if not force and failures >= resolved_budget.max_failures:
        return {}, CompactionResult(
            compacted=False,
            reason="circuit_open",
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            removed_count=0,
            summary=existing_summary,
            circuit_open=True,
            failures=failures,
        )

    if not force and tokens_before < resolved_budget.autocompact_tokens:
        return {}, CompactionResult(
            compacted=False,
            reason="under_budget",
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            removed_count=0,
            summary=existing_summary,
            circuit_open=False,
            failures=failures,
        )

    cut_idx = find_safe_cut_index(
        messages,
        keep_recent_turns=resolved_budget.keep_recent_turns,
        force=force,
    )
    if cut_idx <= 0:
        return {}, CompactionResult(
            compacted=False,
            reason="not_enough_turns",
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            removed_count=0,
            summary=existing_summary,
            circuit_open=failures >= resolved_budget.max_failures,
            failures=failures,
        )

    old_messages = messages[:cut_idx]
    kept_messages = messages[cut_idx:]

    try:
        new_summary = summarize_turns(old_messages, existing_summary, resolved_budget)
    except Exception as exc:  # noqa: BLE001 - fail-open so live chat never breaks
        new_failures = failures + 1
        tripped = new_failures >= resolved_budget.max_failures
        logger.warning(
            "Compaction summarizer failed (%s: %s); failures=%d/%d%s",
            type(exc).__name__,
            exc,
            new_failures,
            resolved_budget.max_failures,
            " [CIRCUIT BREAKER OPEN]" if tripped else "",
        )
        return {"compact_failures": new_failures}, CompactionResult(
            compacted=False,
            reason=f"error:{type(exc).__name__}",
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            removed_count=0,
            summary=existing_summary,
            circuit_open=tripped,
            failures=new_failures,
        )

    # Measure kept tail heuristically so stale pre-compaction usage_metadata never masks savings.
    tokens_after = estimate_context_tokens(kept_messages, new_summary, prefer_usage=False)
    if not force and tokens_before > 0:
        reduction = (tokens_before - tokens_after) / tokens_before
        if reduction < resolved_budget.min_reduction_ratio:
            new_failures = failures + 1
            tripped = new_failures >= resolved_budget.max_failures
            logger.warning(
                "Compaction yielded only %.1f%% reduction (< %.1f%%); skipping prune (%d/%d)%s",
                reduction * 100.0,
                resolved_budget.min_reduction_ratio * 100.0,
                new_failures,
                resolved_budget.max_failures,
                " [CIRCUIT BREAKER OPEN]" if tripped else "",
            )
            return {"compact_failures": new_failures}, CompactionResult(
                compacted=False,
                reason="insufficient_reduction",
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                removed_count=0,
                summary=existing_summary,
                circuit_open=tripped,
                failures=new_failures,
            )

    removals = [RemoveMessage(id=m.id) for m in old_messages if getattr(m, "id", None)]
    if not removals:
        return {}, CompactionResult(
            compacted=False,
            reason="missing_message_ids",
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            removed_count=0,
            summary=existing_summary,
            circuit_open=False,
            failures=failures,
        )

    tail_id = str(getattr(kept_messages[-1], "id", "") or "") if kept_messages else ""
    patch = {
        "summary": new_summary,
        "messages": removals,
        "compact_failures": 0,
        "last_compact_msg_id": tail_id,
    }
    return patch, CompactionResult(
        compacted=True,
        reason="manual" if force else "autocompact",
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        removed_count=len(removals),
        summary=new_summary,
        circuit_open=False,
        failures=0,
    )


def make_compact_node():
    """Build the post-turn LangGraph node that runs Tier 2 auto-compaction."""
    def compact_node(state: dict[str, Any]) -> dict[str, Any]:
        patch, _ = compact_state(state, force=False)
        return patch

    return compact_node


def is_context_length_error(exc: Exception) -> bool:
    """Detect provider context-window overflow errors for Tier 3 reactive recovery."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in text for tok in _CONTEXT_ERROR_TOKENS)


def invoke_llm_with_compaction_guard(
    llm: Any,
    system_prompt: str,
    state: dict[str, Any],
    invoke_fn: Callable[[Any, list[AnyMessage]], AIMessage],
    extra_messages: Optional[Sequence[AnyMessage]] = None,
) -> tuple[AIMessage, dict[str, Any]]:
    """Run an LLM call with Tier 1 micro-compact and Tier 3 single-shot reactive recovery."""
    budget = get_compaction_budget()
    messages = list(state.get("messages") or [])
    summary = str(state.get("summary") or "")
    last_compact_msg_id = str(state.get("last_compact_msg_id") or "")

    est_tokens = estimate_context_tokens(
        messages,
        summary,
        last_compact_msg_id=last_compact_msg_id,
    )
    prompt_messages = messages
    if est_tokens >= budget.microcompact_tokens:
        prompt_messages, _ = microcompact_messages(
            messages,
            keep_recent_turns=budget.keep_recent_turns,
            min_chars=budget.tool_stub_min_chars,
        )

    full_messages: list[AnyMessage] = [
        SystemMessage(content=build_system_prompt(system_prompt, summary)),
        *prompt_messages,
        *(extra_messages or []),
    ]
    try:
        return invoke_fn(llm, full_messages), {}
    except Exception as exc:
        if not is_context_length_error(exc):
            raise
        logger.warning("Context overflow on LLM call (%s); running reactive compaction.", exc)
        patch, res = compact_state(state, force=True, budget=budget)
        if res.compacted:
            removed_ids = {m.id for m in patch.get("messages", []) if isinstance(m, RemoveMessage)}
            kept = [m for m in messages if getattr(m, "id", None) not in removed_ids]
            kept, _ = microcompact_messages(kept, keep_recent_turns=1, min_chars=200)
            retry_prompt = build_system_prompt(system_prompt, res.summary)
            retry_messages: list[AnyMessage] = [
                SystemMessage(content=retry_prompt),
                *kept,
                *(extra_messages or []),
            ]
            return invoke_fn(llm, retry_messages), patch

        # Single massive turn that could not be split: aggressively stub tool bodies and retry once.
        stubbed, cleared = microcompact_messages(messages, keep_recent_turns=1, min_chars=200)
        if cleared <= 0:
            raise
        retry_messages = [
            SystemMessage(content=build_system_prompt(system_prompt, summary)),
            *stubbed,
            *(extra_messages or []),
        ]
        return invoke_fn(llm, retry_messages), {}


def get_thread_context_status(
    app: Any,
    thread_id: str,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Return live token usage, threshold, and compaction metadata for a thread."""
    budget = get_compaction_budget(model_name)
    values: dict[str, Any] = {}
    if hasattr(app, "get_state"):
        try:
            values = app.get_state({"configurable": {"thread_id": thread_id}}).values or {}
        except Exception:  # noqa: BLE001 - uninitialized thread returns zeroed status
            values = {}

    messages = list(values.get("messages") or [])
    summary = str(values.get("summary") or "")
    failures = int(values.get("compact_failures") or 0)
    last_compact_msg_id = str(values.get("last_compact_msg_id") or "")

    estimated = estimate_context_tokens(
        messages,
        summary,
        last_compact_msg_id=last_compact_msg_id,
    )
    usage_ratio = round(estimated / budget.autocompact_tokens, 4) if budget.autocompact_tokens > 0 else 0.0

    return {
        "thread_id": thread_id,
        "model": budget.model_name,
        "model_window": budget.model_window,
        "autocompact_tokens": budget.autocompact_tokens,
        "microcompact_tokens": budget.microcompact_tokens,
        "estimated_tokens": estimated,
        "usage_ratio": usage_ratio,
        "message_count": len(messages),
        "turn_count": len(_human_turn_indices(messages)),
        "has_summary": bool(summary.strip()),
        "summary_preview": summary.strip()[:240],
        "summary": summary,
        "compact_failures": failures,
        "circuit_open": failures >= budget.max_failures,
    }


def manual_compact_thread(
    app: Any,
    thread_id: str,
    *,
    reset_breaker: bool = True,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Force compaction on a saved thread (e.g. from /compact CLI or Web UI button)."""
    budget = get_compaction_budget(model_name)
    run_config = {"configurable": {"thread_id": thread_id}}
    values: dict[str, Any] = {}
    if hasattr(app, "get_state"):
        try:
            values = app.get_state(run_config).values or {}
        except Exception:  # noqa: BLE001
            values = {}

    patch, result = compact_state(values, force=True, budget=budget)
    if patch and hasattr(app, "update_state"):
        app.update_state(run_config, patch)
    elif reset_breaker and int(values.get("compact_failures") or 0) > 0 and hasattr(app, "update_state"):
        app.update_state(run_config, {"compact_failures": 0})

    status = get_thread_context_status(app, thread_id, model_name=model_name)
    return {
        **result.to_dict(),
        "context": status,
    }
