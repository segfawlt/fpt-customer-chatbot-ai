"""Parallel Harness Supervisor graph using LangGraph Send() fork-join fan-out.

Harness mental model (alongside agentic_graph.py's single-baton stack):
  - Supervisor (Primary Assistant) = sole user-facing brain. Reads full thread
    history, splits compound queries into independent sub-tasks, and emits 1..N
    Delegate* tool calls in one turn.
  - route_supervisor = fork-join dispatcher returning [Send(worker, task), ...]
    so independent specialists run concurrently (bounded by max_concurrency).
  - Isolated workers = stateless ReAct loops (checkpointer=None) running on a
    fresh single-task scratchpad; each returns one ToolMessage to Supervisor.
  - Seatbelt = MAX_SUPERVISOR_WAVES caps multi-wave chaining so loops terminate.
"""

import logging
import time
from datetime import datetime
from typing import Annotated, Callable, Optional

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command, Send
from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict

import config
from agentic import inject_user_context
from booking_tools import BOOKING_TOOLS
from compaction import get_thread_context_status, invoke_llm_with_compaction_guard, make_compact_node
from config import AGENT_MAX_CONCURRENCY, get_llm
from faq_agent import FAQ_PROMPT
from hitl import (
    SENSITIVE_TOOLS,
    extract_pending_interrupts,
    is_hitl_enabled,
    make_rejection_message,
    request_tool_approval,
)
from it_tools import IT_TOOLS
from memory_store import format_memories_for_prompt, get_memory_store
from observability import extract_stream_events, start_trace
from rag.guardrails import check_input_guardrail, check_output_guardrail
from rag.response_cache import compute_corpus_fingerprint, get_response_cache
from rag.retriever import search_policies
from ticket_tools import TICKET_TOOLS

logger = logging.getLogger(__name__)

MAX_SUPERVISOR_WAVES = 4
_RETRYABLE_TOKENS = ("429", "ratelimit", "rate limit", "502", "503", "timeout")


# ----------------------------------------------------------------------
# State & worker payload contracts
# ----------------------------------------------------------------------

def _merge_pending_writes(left: Optional[list[dict]], right) -> list[dict]:
    """Reducer accumulating deferred sensitive writes across parallel Send() workers."""
    if right == "clear":
        return []
    base = list(left or [])
    if not right:
        return base
    if isinstance(right, list):
        return [*base, *right]
    return [*base, right]


class HarnessState(TypedDict):
    """Root whiteboard owned by the supervisor and persisted by the checkpointer."""

    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str
    user_id: str
    email: Optional[str]
    wave_count: int
    pending_writes: Annotated[list[dict], _merge_pending_writes]
    summary: NotRequired[str]
    compact_failures: NotRequired[int]
    last_compact_msg_id: NotRequired[str]


class WorkerTaskInput(TypedDict):
    """Isolated task brief sent to one parallel worker via LangGraph Send()."""

    tool_call_id: str
    tool_name: str
    task: str
    user_id: str
    email: Optional[str]


# ----------------------------------------------------------------------
# Delegation tools (bound ONLY to the supervisor)
# ----------------------------------------------------------------------

class DelegateFAQ(BaseModel):
    """Delegate an internal FPT policy, HR/WFH/leave/expense rule, internal security
    code (VPN-403, AUTH-423), or FPT case-study question to the FAQ specialist."""

    task: str = Field(description="Self-contained policy question with all relevant details")


class DelegateIT(BaseModel):
    """Delegate an external or general technical troubleshooting question (Docker,
    Linux, Python, OS, network errors requiring web search) to the IT specialist."""

    task: str = Field(description="Self-contained technical troubleshooting task with error details")


class DelegateTicket(BaseModel):
    """Delegate creating, tracking, updating, or canceling a support ticket to the
    Ticket specialist. Include issue, customer_name, customer_phone, or ticket_id."""

    task: str = Field(description="Self-contained ticket task with all details provided by the user")


class DelegateBooking(BaseModel):
    """Delegate booking, tracking, updating, or canceling a meeting room to the
    Booking specialist. Include reason, ISO-8601 time, customer_name, customer_phone, or booking_id."""

    task: str = Field(description="Self-contained booking task with all details provided by the user")


DELEGATION_TOOLS = [DelegateFAQ, DelegateIT, DelegateTicket, DelegateBooking]

_DELEGATION_TARGETS = {
    "DelegateFAQ": "faq_worker",
    "DelegateIT": "it_worker",
    "DelegateTicket": "ticket_worker",
    "DelegateBooking": "booking_worker",
}


# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

SUPERVISOR_PROMPT = (
    "You are the Primary Assistant of FPT customer service orchestrating specialist workers.\n"
    "Delegation Rules:\n"
    "- Answer simple greetings or conversational turns directly without delegating.\n"
    "- Use `DelegateFAQ` for internal FPT HR/WFH/leave/expense policies, internal security codes "
    "(VPN-403, AUTH-423), or FPT case studies/reports.\n"
    "- Use `DelegateIT` for general/external technical troubleshooting needing web search.\n"
    "- Use `DelegateTicket` to create, track, update, or cancel support tickets.\n"
    "- Use `DelegateBooking` to book, track, update, or cancel meeting rooms.\n"
    "- Parallel Fan-Out: when the user asks multiple independent things in one message, call ALL "
    "needed `Delegate*` tools in the SAME turn so they execute in parallel.\n"
    "- Sequential Waves: when one task depends on another's answer (e.g. check policy first, then "
    "open a ticket if needed), run Wave 1 first, inspect the result, then delegate Wave 2.\n"
    "- Self-Contained Briefs: workers do NOT see prior chat history, so copy every concrete detail "
    "(IDs, dates, names, phone numbers, error codes) into each `task` argument.\n"
    "- Verbatim Citations & URLs: keep every exact `[filename > section]` citation (e.g. "
    "`[fpt_hr_policy.md > 3. Work From Home (WFH) Policy]`) and every `http://` or `https://` URL "
    "returned by workers verbatim in your final reply—never paraphrase filenames or drop URLs.\n"
    "- User-Facing Hygiene: NEVER mention internal delegation names (`DelegateFAQ`, `DelegateIT`, "
    "`DelegateTicket`, `DelegateBooking`) or raw snake_case schema field names (`customer_name`, "
    "`customer_phone`, `booking_id`) to the user—use plain English (e.g. \"full name\", \"phone number\").\n"
    "- Missing Booking/Ticket Details: when asking the user for missing room-booking details, require "
    "ALL four fields (never mark reason as optional): (1) meeting reason/topic (required), "
    "(2) future date & start time, (3) full name, and (4) phone number. If any worker returns "
    "`NEED_USER_INFO`, deliver completed answers and ask for missing fields in the same reply."
)


def _build_supervisor_prompt() -> str:
    """Append the current local timestamp so booking examples always stay in the future."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        f"{SUPERVISOR_PROMPT}\n"
        f"Current local date/time: {now_str} (always use future dates after this timestamp "
        "when giving booking examples)."
    )

FAQ_WORKER_PROMPT = (
    f"{FAQ_PROMPT}\n\n"
    "Worker Context: You are running headless for the Primary Assistant. Never talk to the user "
    "directly; return concise grounded facts with exact `[source > section]` citations."
)

IT_WORKER_PROMPT = (
    "You are the headless IT Support Worker for FPT customer service.\n"
    "Always call `tavily_web_search` FIRST for every technical question — never guess from memory. "
    "Include a `Sources:` bullet list with the exact verbatim `https://...` URLs from `tavily_web_search` "
    "in every troubleshooting reply. Return a concise troubleshooting summary to the Primary Assistant. "
    "If live search returns a TOOL ERROR, report the limitation clearly."
)

TICKET_WORKER_PROMPT = (
    "You are the headless Ticket Support Worker for FPT customer service.\n"
    "Handle ONLY ticket CRUD (`create_ticket`, `track_ticket`, `update_ticket`, `cancel_ticket`). "
    "Before calling `create_ticket`, ensure the task includes: content, customer_name, customer_phone. "
    "If any required field or ticket_id is missing, do NOT invent values or call write tools — reply "
    "with `NEED_USER_INFO: <comma-separated missing fields>`."
)

BOOKING_WORKER_PROMPT = (
    "You are the headless Booking Specialist Worker for FPT customer service.\n"
    "Handle ONLY room booking CRUD (`book_room`, `track_booking`, `update_booking`, `cancel_booking`). "
    "Before calling `book_room`, ensure the task includes: reason, future ISO-8601 time, customer_name, "
    "customer_phone. If any required field or booking_id is missing, do NOT invent values or call write "
    "tools — reply with `NEED_USER_INFO: <comma-separated missing fields>`."
)


# ----------------------------------------------------------------------
# Helpers: text extraction, per-call retry, and isolated worker loop
# ----------------------------------------------------------------------

def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _invoke_llm_with_retry(llm, messages: list[AnyMessage], max_retries: int = 2) -> AIMessage:
    """Retry transient rate-limit/gateway errors per call so sibling workers never rerun."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - retry only transient API errors
            last_exc = exc
            err_lower = str(exc).lower()
            is_retryable = any(tok in err_lower for tok in _RETRYABLE_TOKENS)
            if attempt >= max_retries or not is_retryable:
                raise
            delay = 1.5 * (2 ** attempt)
            logger.warning(
                "LLM call hit transient error (%s); retrying in %.1fs (attempt %d/%d)",
                type(exc).__name__,
                delay,
                attempt + 1,
                max_retries,
            )
            time.sleep(delay)
    raise last_exc  # pragma: no cover


def _execute_tool_calls(
    tool_calls: list[dict],
    tool_map: dict,
    state_ctx: dict,
    hitl_enabled: Optional[bool] = None,
    deferred_writes: Optional[list[dict]] = None,
) -> tuple[list[ToolMessage], bool]:
    """Run tool calls with context injection, optional write deferral, and error-as-observation."""
    results: list[ToolMessage] = []
    queued_any = False
    for call in tool_calls:
        try:
            fn = tool_map.get(call["name"])
            if fn is None:
                results.append(ToolMessage(
                    content=f"TOOL ERROR: unknown tool '{call['name']}'. Pick one of your available tools.",
                    tool_call_id=call["id"],
                ))
                continue
            args = inject_user_context(call.get("args", {}), state_ctx)
            schema = getattr(fn, "args_schema", None)
            allowed_keys = getattr(schema, "model_fields", None)
            if allowed_keys is not None:
                args = {k: v for k, v in args.items() if k in allowed_keys}
            if (
                deferred_writes is not None
                and is_hitl_enabled(hitl_enabled)
                and call["name"] in SENSITIVE_TOOLS
            ):
                if schema is not None and hasattr(schema, "model_validate"):
                    schema.model_validate(args)
                deferred_writes.append({"tool_name": call["name"], "args": args})
                queued_any = True
                results.append(ToolMessage(
                    content=f"QUEUED_FOR_APPROVAL: '{call['name']}' is waiting for human confirmation.",
                    tool_call_id=call["id"],
                ))
                continue
            output = fn.invoke(args)
            results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        except GraphInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - keep errors inside worker observation
            results.append(ToolMessage(
                content=f"TOOL ERROR ({call['name']}): {type(exc).__name__}: {exc}.",
                tool_call_id=call["id"],
            ))
    return results, queued_any


def _run_isolated_worker(
    task_input: WorkerTaskInput,
    system_prompt: str,
    tools: list,
    max_tool_calls: int,
    fake_llm_fn: Callable[[list[AnyMessage], str], AIMessage],
    temperature: float = 0.0,
    hitl_enabled: Optional[bool] = None,
    deferred_writes: Optional[list[dict]] = None,
) -> tuple[str, bool, list[str]]:
    """Execute a stateless ReAct worker over a fresh task-only scratchpad.

    Returns (summary_text, used_valid_tool, prior_observations).
    """
    messages: list[AnyMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=task_input["task"]),
    ]
    tool_map = {t.name: t for t in tools}
    state_ctx = {
        "user_id": task_input.get("user_id", ""),
        "email": task_input.get("email"),
    }

    tool_calls_used = 0
    used_valid_tool = False
    prior_observations: list[str] = []

    for _ in range(max_tool_calls + 1):
        if config.FAKE_LLM:
            reply = fake_llm_fn(messages, task_input["task"])
        else:
            llm = get_llm(temperature=temperature).bind_tools(tools)
            reply = _invoke_llm_with_retry(llm, messages)
        messages.append(reply)

        calls = getattr(reply, "tool_calls", None) or []
        if not calls:
            return _extract_text(reply.content) or "Completed with no details.", used_valid_tool, prior_observations

        if tool_calls_used + len(calls) > max_tool_calls:
            # Budget reached: synthesize from observations gathered so far without tools.
            if config.FAKE_LLM:
                last_obs = next(
                    (_extract_text(m.content) for m in reversed(messages) if isinstance(m, ToolMessage)),
                    "",
                )
                return last_obs or "Worker tool budget reached.", False, prior_observations
            synth = _invoke_llm_with_retry(
                get_llm(temperature=temperature),
                [*messages, HumanMessage(content="Summarize your findings concisely without calling more tools.")],
            )
            return _extract_text(synth.content) or "Worker tool budget reached.", False, prior_observations

        tool_calls_used += len(calls)
        tool_msgs, queued_any = _execute_tool_calls(
            calls,
            tool_map,
            state_ctx,
            hitl_enabled=hitl_enabled,
            deferred_writes=deferred_writes,
        )
        for tm in tool_msgs:
            text = _extract_text(tm.content)
            if not text.startswith("TOOL ERROR") and not text.startswith("QUEUED_FOR_APPROVAL"):
                used_valid_tool = True
                prior_observations.append(text)
        messages.extend(tool_msgs)
        if queued_any:
            return "Queued for human approval.", used_valid_tool, prior_observations

    return "Worker finished without producing a final summary.", False, prior_observations


def _make_worker_node(
    title: str,
    system_prompt: str,
    tools: list,
    max_tool_calls: int,
    fake_llm_fn: Callable[[list[AnyMessage], str], AIMessage],
    temperature: float = 0.0,
    cache_lane: Optional[str] = None,
    hitl_enabled: Optional[bool] = None,
):
    """Build a graph worker node with optional response cache and HITL write deferral."""
    def worker_node(task_input: WorkerTaskInput) -> dict:
        deferred_writes: list[dict] = []
        corpus_fp = compute_corpus_fingerprint() if cache_lane == "faq" else None
        if cache_lane in ("faq", "it"):
            hit = get_response_cache().lookup(
                task_input["task"],
                lane=cache_lane,
                corpus_fingerprint=corpus_fp,
            )
            if hit is not None:
                return {
                    "messages": [
                        ToolMessage(
                            content=f"[{title}]\n{hit['answer']}",
                            tool_call_id=task_input["tool_call_id"],
                            name=task_input["tool_name"],
                        )
                    ]
                }

        try:
            summary, used_valid_tool, prior_obs = _run_isolated_worker(
                task_input=task_input,
                system_prompt=system_prompt,
                tools=tools,
                max_tool_calls=max_tool_calls,
                fake_llm_fn=fake_llm_fn,
                temperature=temperature,
                hitl_enabled=hitl_enabled,
                deferred_writes=deferred_writes,
            )
            if deferred_writes:
                queued = [
                    {
                        **item,
                        "title": title,
                        "worker_tool_call_id": task_input["tool_call_id"],
                        "worker_tool_name": task_input["tool_name"],
                        "prior_observations": prior_obs if idx == 0 else [],
                    }
                    for idx, item in enumerate(deferred_writes)
                ]
                return {"pending_writes": queued}
            if cache_lane in ("faq", "it") and used_valid_tool:
                safe_summary = (
                    check_output_guardrail(summary).safe_text
                    if config.OUTPUT_GUARDRAILS_ENABLED
                    else summary
                )
                get_response_cache().store(
                    task_input["task"],
                    safe_summary,
                    lane=cache_lane,
                    corpus_fingerprint=corpus_fp,
                )
            content = f"[{title}]\n{summary}"
        except GraphInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate worker failure from parallel siblings
            logger.warning("Worker %s failed: %s: %s", title, type(exc).__name__, exc)
            content = f"[{title} ERROR]\n{type(exc).__name__}: {exc}"

        return {
            "messages": [
                ToolMessage(
                    content=content,
                    tool_call_id=task_input["tool_call_id"],
                    name=task_input["tool_name"],
                )
            ]
        }

    return worker_node


def unknown_tool_worker(task_input: WorkerTaskInput) -> dict:
    """Answer unexpected supervisor tool names so no tool_call_id is left dangling."""
    return {
        "messages": [
            ToolMessage(
                content=(
                    f"TOOL ERROR: unknown delegation target '{task_input['tool_name']}'. "
                    "Use DelegateFAQ, DelegateIT, DelegateTicket, or DelegateBooking."
                ),
                tool_call_id=task_input["tool_call_id"],
                name=task_input["tool_name"],
            )
        ]
    }


# ----------------------------------------------------------------------
# Deterministic FAKE_LLM=1 scripts (offline tests & --harness-demo)
# ----------------------------------------------------------------------

def _fake_faq_llm(messages: list[AnyMessage], task: str) -> AIMessage:
    last = messages[-1]
    if isinstance(last, HumanMessage):
        return AIMessage(
            content="",
            tool_calls=[{
                "name": "search_policies",
                "args": {"query": task or "FPT policy"},
                "id": "fake_faq_1",
                "type": "tool_call",
            }],
        )
    return AIMessage(content=_extract_text(last.content))


def _fake_it_llm(messages: list[AnyMessage], task: str) -> AIMessage:
    last = messages[-1]
    if isinstance(last, HumanMessage):
        return AIMessage(
            content="",
            tool_calls=[{
                "name": "tavily_web_search",
                "args": {"query": task or "technical troubleshooting"},
                "id": "fake_it_1",
                "type": "tool_call",
            }],
        )
    return AIMessage(content=_extract_text(last.content))


def _fake_ticket_llm(messages: list[AnyMessage], task: str) -> AIMessage:
    last = messages[-1]
    if isinstance(last, HumanMessage):
        lower = task.lower()
        if "missing" in lower or "without details" in lower:
            return AIMessage(content="NEED_USER_INFO: content, customer_name, customer_phone")
        return AIMessage(
            content="",
            tool_calls=[{
                "name": "create_ticket",
                "args": {
                    "ticket": {
                        "content": task[:120] or "Support issue",
                        "customer_name": "Dom",
                        "customer_phone": "0901",
                    }
                },
                "id": "fake_ticket_1",
                "type": "tool_call",
            }],
        )
    return AIMessage(content=_extract_text(last.content))


def _fake_booking_llm(messages: list[AnyMessage], task: str) -> AIMessage:
    last = messages[-1]
    if isinstance(last, HumanMessage):
        lower = task.lower()
        if "missing" in lower or "without details" in lower:
            return AIMessage(content="NEED_USER_INFO: reason, future time, customer_name, customer_phone")
        return AIMessage(
            content="",
            tool_calls=[{
                "name": "book_room",
                "args": {
                    "booking": {
                        "reason": "Sprint Planning",
                        "time": "2099-01-15T10:00:00",
                        "customer_name": "Dom",
                        "customer_phone": "0901",
                    }
                },
                "id": "fake_booking_1",
                "type": "tool_call",
            }],
        )
    return AIMessage(content=_extract_text(last.content))


def fake_supervisor(state: HarnessState, max_waves: int) -> dict:
    """Deterministic supervisor script supporting parallel fan-out and wave chaining."""
    messages = state.get("messages", [])
    wave_count = int(state.get("wave_count") or 0)

    turn_start = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            turn_start = idx
            break

    turn_messages = messages[turn_start:]
    query = _extract_text(turn_messages[0].content) if turn_messages else ""
    q = query.lower()
    tool_results = [m for m in turn_messages if isinstance(m, ToolMessage)]

    wants_faq = any(tok in q for tok in ("policy", "wfh", "leave", "handbook", "japan", "vpn-403", "hr-01", "hr-02", "faq"))
    wants_it = any(tok in q for tok in ("docker", "nginx", "kubernetes", "troubleshoot", "tavily", "python error", "502", "404", "wifi"))
    wants_ticket = any(tok in q for tok in ("ticket", "laptop", "broken", "support request"))
    wants_booking = any(tok in q for tok in ("book", "room", "meeting", "schedule"))
    is_chained = ("then" in q or "if required" in q) and wants_faq and wants_ticket

    if wave_count >= max_waves and tool_results:
        joined = "\n\n".join(_extract_text(m.content) for m in tool_results)
        return {
            "messages": [AIMessage(content=f"(fake) Seatbelt synthesis:\n{joined}")],
            "wave_count": 0,
        }

    if not tool_results:
        if is_chained:
            return {
                "messages": [AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "DelegateFAQ",
                        "args": {"task": query},
                        "id": f"fake_sup_{wave_count}_0",
                        "type": "tool_call",
                    }],
                )],
                "wave_count": wave_count + 1,
            }

        planned: list[tuple[str, str]] = []
        if wants_faq:
            planned.append(("DelegateFAQ", query))
        if wants_it:
            planned.append(("DelegateIT", query))
        if wants_ticket:
            planned.append(("DelegateTicket", query))
        if wants_booking:
            planned.append(("DelegateBooking", query))

        if not planned:
            if any(greet in q for greet in ("hi", "hello", "hey")):
                return {
                    "messages": [AIMessage(content="(fake) Hello! How can FPT Customer Service help you today?")],
                    "wave_count": 0,
                }
            planned.append(("DelegateTicket", query or "assist user"))

        calls = [
            {"name": tool_name, "args": {"task": task}, "id": f"fake_sup_{wave_count}_{idx}", "type": "tool_call"}
            for idx, (tool_name, task) in enumerate(planned)
        ]
        return {
            "messages": [AIMessage(content="", tool_calls=calls)],
            "wave_count": wave_count + 1,
        }

    called_names = {getattr(m, "name", "") for m in tool_results}
    if is_chained and "DelegateFAQ" in called_names and "DelegateTicket" not in called_names and wave_count < max_waves:
        return {
            "messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "DelegateTicket",
                    "args": {"task": f"Open follow-up support ticket for: {query}"},
                    "id": f"fake_sup_{wave_count}_0",
                    "type": "tool_call",
                }],
            )],
            "wave_count": wave_count + 1,
        }

    summary = "\n\n".join(_extract_text(m.content) for m in tool_results)
    return {
        "messages": [AIMessage(content=f"(fake) Combined specialist results:\n{summary}")],
        "wave_count": 0,
    }


# ----------------------------------------------------------------------
# Supervisor node, fork-join router, and graph builder
# ----------------------------------------------------------------------

def supervisor_node(state: HarnessState) -> dict:
    """Plan parallel delegations or synthesize final response from worker results."""
    if config.FAKE_LLM:
        return fake_supervisor(state, max_waves=MAX_SUPERVISOR_WAVES)

    wave_count = int(state.get("wave_count") or 0)
    prompt = _build_supervisor_prompt()
    if config.MEMORY_ENABLED and state.get("user_id"):
        latest_q = ""
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                latest_q = _extract_text(msg.content)
                break
        recalled = get_memory_store().recall_memories(str(state["user_id"]), latest_q, top_k=3)
        mem_block = format_memories_for_prompt(recalled)
        if mem_block:
            prompt = f"{prompt}\n\n{mem_block}"

    if wave_count >= MAX_SUPERVISOR_WAVES:
        reply, patch = invoke_llm_with_compaction_guard(
            get_llm(temperature=0.2),
            prompt,
            state,
            _invoke_llm_with_retry,
            extra_messages=[HumanMessage(content="Synthesize the final answer now without delegating further.")],
        )
        out = {
            "messages": [*(patch.get("messages") or []), reply],
            "wave_count": 0,
        }
    else:
        llm = get_llm(temperature=0.2).bind_tools(DELEGATION_TOOLS)
        reply, patch = invoke_llm_with_compaction_guard(
            llm,
            prompt,
            state,
            _invoke_llm_with_retry,
        )
        out = {
            "messages": [*(patch.get("messages") or []), reply],
            "wave_count": wave_count + 1 if getattr(reply, "tool_calls", None) else 0,
        }

    for key in ("summary", "compact_failures", "last_compact_msg_id"):
        if key in patch:
            out[key] = patch[key]
    return out


def route_supervisor(state: HarnessState):
    """Fork every Delegate* call via Send() into isolated parallel worker nodes."""
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None) or []
    if not calls:
        return "compact"

    sends: list[Send] = []
    for call in calls:
        target = _DELEGATION_TARGETS.get(call["name"], "unknown_tool_worker")
        args = call.get("args") or {}
        sends.append(
            Send(
                target,
                {
                    "tool_call_id": call["id"],
                    "tool_name": call["name"],
                    "task": str(args.get("task", "")),
                    "user_id": state.get("user_id", ""),
                    "email": state.get("email"),
                },
            )
        )
    return sends


_APPROVAL_TOOL_MAP = {t.name: t for t in [*TICKET_TOOLS, *BOOKING_TOOLS]}


def approval_gate_node(state: HarnessState) -> dict:
    """LLM-free HITL gate executing or rejecting queued worker writes after human confirmation.

    Collects all human decisions before running any write so multi-item resume replays
    never execute an already-approved database write twice, and groups outputs into one
    ToolMessage per delegation call.
    """
    pending = list(state.get("pending_writes") or [])
    if not pending:
        return {}

    decisions = [
        request_tool_approval(item["tool_name"], item["args"])
        for item in pending
    ]

    grouped: dict[str, dict] = {}
    for item, (approved, reason) in zip(pending, decisions):
        call_id = item["worker_tool_call_id"]
        group = grouped.setdefault(
            call_id,
            {
                "title": item.get("title", "Specialist"),
                "worker_tool_name": item["worker_tool_name"],
                "parts": list(item.get("prior_observations") or []),
            },
        )
        tool_name = item["tool_name"]
        if not approved:
            group["parts"].append(make_rejection_message(tool_name, reason))
        else:
            fn = _APPROVAL_TOOL_MAP.get(tool_name)
            if fn is None:
                group["parts"].append(f"TOOL ERROR: unknown tool '{tool_name}'.")
            else:
                try:
                    group["parts"].append(str(fn.invoke(item["args"])))
                except Exception as exc:  # noqa: BLE001 - keep error as observation
                    group["parts"].append(f"TOOL ERROR ({tool_name}): {type(exc).__name__}: {exc}.")

    out_msgs = [
        ToolMessage(
            content=f"[{group['title']}]\n" + "\n\n".join(group["parts"]),
            tool_call_id=call_id,
            name=group["worker_tool_name"],
        )
        for call_id, group in grouped.items()
    ]

    return {"messages": out_msgs, "pending_writes": "clear"}


def build_harness_graph(checkpointer=None, hitl_enabled: Optional[bool] = None):
    """Compile the parallel supervisor-worker harness graph (root owns checkpointer)."""
    builder = StateGraph(HarnessState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("compact", make_compact_node())
    builder.add_node("approval_gate", approval_gate_node)
    builder.add_node(
        "faq_worker",
        _make_worker_node("FAQ Policy Specialist", FAQ_WORKER_PROMPT, [search_policies], 2, _fake_faq_llm, 0.0, cache_lane="faq"),
    )
    builder.add_node(
        "it_worker",
        _make_worker_node("IT Support Specialist", IT_WORKER_PROMPT, IT_TOOLS, 2, _fake_it_llm, 0.2, cache_lane="it"),
    )
    builder.add_node(
        "ticket_worker",
        _make_worker_node("Ticket Support Specialist", TICKET_WORKER_PROMPT, TICKET_TOOLS, 3, _fake_ticket_llm, 0.2, hitl_enabled=hitl_enabled),
    )
    builder.add_node(
        "booking_worker",
        _make_worker_node("Booking Specialist", BOOKING_WORKER_PROMPT, BOOKING_TOOLS, 3, _fake_booking_llm, 0.2, hitl_enabled=hitl_enabled),
    )
    builder.add_node("unknown_tool_worker", unknown_tool_worker)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        ["faq_worker", "it_worker", "ticket_worker", "booking_worker", "unknown_tool_worker", "compact"],
    )
    for worker in ("faq_worker", "it_worker", "ticket_worker", "booking_worker", "unknown_tool_worker"):
        builder.add_edge(worker, "approval_gate")
    builder.add_edge("approval_gate", "supervisor")
    builder.add_edge("compact", END)

    return builder.compile(checkpointer=InMemorySaver() if checkpointer is None else checkpointer)


# ----------------------------------------------------------------------
# Turn runner
# ----------------------------------------------------------------------

def _collect_harness_result(
    compiled,
    run_config: dict,
    executed_nodes: list[str],
    workers_called: list[str],
    thread_id: str,
    trace_summary: Optional[dict] = None,
) -> dict:
    pending = extract_pending_interrupts(compiled, run_config)
    values = compiled.get_state(run_config).values or {}
    messages = values.get("messages", [])
    answer = ""
    if pending:
        answer = pending[0].get("summary", "Approval required.")
    else:
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
                answer = _extract_text(msg.content)
                break
    if answer and config.OUTPUT_GUARDRAILS_ENABLED:
        answer = check_output_guardrail(answer).safe_text

    return {
        "answer": answer,
        "nodes": executed_nodes,
        "workers_called": workers_called,
        "blocked_by": None,
        "interrupted": bool(pending),
        "pending_approvals": pending,
        "context_status": get_thread_context_status(compiled, thread_id),
        "trace": trace_summary,
    }


def ask_harness(
    message: str,
    app=None,
    thread_id: str = "harness-cli",
    user_id: str = "u-42",
    email: Optional[str] = "employee@fpt.com",
    recursion_limit: int = 25,
    max_concurrency: Optional[int] = None,
    on_event=None,
) -> dict:
    """Run one user turn against the parallel harness with input guardrails."""
    guard = check_input_guardrail(message)
    if not guard.allowed:
        return {
            "answer": guard.user_message or "",
            "nodes": [],
            "workers_called": [],
            "blocked_by": guard.reason,
            "interrupted": False,
            "pending_approvals": [],
            "trace": None,
        }

    compiled = app or build_harness_graph()
    trace, callbacks = start_trace("harness_turn", thread_id=thread_id, user_id=user_id)
    run_config: dict = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
        "max_concurrency": max_concurrency or AGENT_MAX_CONCURRENCY,
    }
    if callbacks:
        run_config["callbacks"] = callbacks
    payload: dict = {"messages": [HumanMessage(content=guard.cleaned_query)]}

    existing_vals = {}
    try:
        existing_vals = compiled.get_state(run_config).values or {}
    except Exception:  # noqa: BLE001 - treat uninitialized thread as first turn
        existing_vals = {}
    if not existing_vals.get("conversation_id"):
        payload["conversation_id"] = thread_id
        payload["user_id"] = user_id
        if email:
            payload["email"] = email
        payload["wave_count"] = 0
        payload["pending_writes"] = []

    executed_nodes: list[str] = []
    workers_called: list[str] = []
    trace_summary = None
    try:
        for chunk in compiled.stream(payload, run_config, stream_mode="updates"):
            for node_name in chunk:
                executed_nodes.append(node_name)
                if node_name.endswith("_worker"):
                    workers_called.append(node_name)
            if on_event is not None:
                for ev in extract_stream_events(chunk):
                    try:
                        on_event(ev)
                    except Exception:  # noqa: BLE001 - UI streaming hook must never break graph
                        pass
    finally:
        if trace is not None:
            trace_summary = trace.flush({"mode": "harness", "nodes": executed_nodes, "workers": workers_called})
        if config.MEMORY_ENABLED and user_id:
            try:
                get_memory_store().extract_and_save_from_turn(user_id, guard.cleaned_query)
            except Exception:  # noqa: BLE001 - memory extraction must never break chat
                pass

    return _collect_harness_result(compiled, run_config, executed_nodes, workers_called, thread_id, trace_summary=trace_summary)


def resume_harness(
    decision,
    app=None,
    thread_id: str = "harness-cli",
    recursion_limit: int = 25,
    max_concurrency: Optional[int] = None,
    on_event=None,
) -> dict:
    """Resume an interrupted parallel harness thread with a human approval decision."""
    compiled = app or build_harness_graph()
    trace, callbacks = start_trace("harness_resume", thread_id=thread_id)
    run_config: dict = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
        "max_concurrency": max_concurrency or AGENT_MAX_CONCURRENCY,
    }
    if callbacks:
        run_config["callbacks"] = callbacks
    executed_nodes: list[str] = []
    workers_called: list[str] = []
    trace_summary = None
    try:
        for chunk in compiled.stream(Command(resume=decision), run_config, stream_mode="updates"):
            for node_name in chunk:
                executed_nodes.append(node_name)
                if node_name.endswith("_worker"):
                    workers_called.append(node_name)
            if on_event is not None:
                for ev in extract_stream_events(chunk):
                    try:
                        on_event(ev)
                    except Exception:  # noqa: BLE001 - UI streaming hook must never break graph
                        pass
    finally:
        if trace is not None:
            trace_summary = trace.flush({"mode": "harness_resume", "nodes": executed_nodes, "workers": workers_called})
    return _collect_harness_result(compiled, run_config, executed_nodes, workers_called, thread_id, trace_summary=trace_summary)
