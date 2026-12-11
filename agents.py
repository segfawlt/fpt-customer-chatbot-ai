"""Multi-agent specialist nodes, routing schemas, context-safe tool fallback, and FAKE scripts.

Preserves the roadmap two-loop hierarchy:
  OUTER loop  = Primary Assistant routes via To*Assistant schemas -> create_entry_node
                (pushes dialog_state) -> specialist -> CompleteOrEscalate -> pop_dialog_state.
  INNER loop  = each specialist runs its own ReAct loop through make_tool_node_with_fallback.

Strict roadmap tool isolation:
  - Ticket Agent  -> TICKET_TOOLS
  - Booking Agent -> BOOKING_TOOLS
  - IT Agent      -> IT_TOOLS (TavilySearch only, no internal RAG)
  - FAQ Agent     -> [search_policies] (internal RAG only, no web search)
"""

from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from pydantic import BaseModel, Field

from agentic import AgentName, CompleteOrEscalate, inject_user_context, pop_dialog_state  # noqa: F401
from booking_tools import BOOKING_TOOLS  # noqa: F401
from compaction import invoke_llm_with_compaction_guard
import config as app_config
from config import FAKE_LLM, get_llm
from faq_agent import FAQ_PROMPT
from hitl import SENSITIVE_TOOLS, is_hitl_enabled, make_rejection_message, request_tool_approval
from it_tools import IT_TOOLS  # noqa: F401
from memory_store import format_memories_for_prompt, get_memory_store
from rag.guardrails import check_output_guardrail
from rag.response_cache import compute_corpus_fingerprint, get_response_cache
from rag.retriever import search_policies  # noqa: F401
from ticket_tools import TICKET_TOOLS  # noqa: F401


# ----------------------------------------------------------------------
# Routing tools - schema-only baton-passes intercepted by route_primary.
# ----------------------------------------------------------------------

class ToTicketAssistant(BaseModel):
    """Transfer the conversation to the Ticket Support Agent. Use when the
    customer reports an issue that needs a support ticket, or wants to track,
    update, or cancel a support ticket."""

    request: str = Field(description="One line: what the customer needs")


class ToBookingAssistant(BaseModel):
    """Transfer the conversation to the Booking Agent. Use when the customer
    wants to book, track, update, or cancel a meeting room or appointment."""

    request: str = Field(description="One line: what the customer needs")


class ToITAssistant(BaseModel):
    """Transfer the conversation to the IT Support Agent. Use for general
    technical troubleshooting, software/OS/container/library errors, or
    debugging that requires web search rather than internal FPT company docs."""

    request: str = Field(description="One line: what the customer needs")


class ToFAQAssistant(BaseModel):
    """Transfer the conversation to the FAQ Policy Agent. Use for questions
    about internal FPT HR policies, IT security rules (like VPN-403 or AUTH-423),
    working hours, WFH, expenses, or FPT reports and case studies."""

    request: str = Field(description="One line: what the customer needs")


PRIMARY_ROUTES = [
    ToTicketAssistant,
    ToBookingAssistant,
    ToITAssistant,
    ToFAQAssistant,
]


# ----------------------------------------------------------------------
# Personas
# ----------------------------------------------------------------------

PRIMARY_PROMPT = (
    "You are the Primary Assistant of FPT customer service. Greet users briefly "
    "and route requests to the right specialist tool immediately:\n"
    "- Use `ToFAQAssistant` for internal FPT company policies, HR/WFH/leave/expense "
    "rules, internal security codes (VPN-403, AUTH-423), or FPT case studies/reports.\n"
    "- Use `ToITAssistant` for external/general technical troubleshooting and "
    "debugging that needs web search.\n"
    "- Use `ToTicketAssistant` to create, track, update, or cancel support tickets.\n"
    "- Use `ToBookingAssistant` to book, track, update, or cancel meeting rooms.\n"
    "When a specialist hands control back, summarize the outcome concisely and ask "
    "if the user needs anything else. Answer simple greetings directly."
)

TICKET_PROMPT = (
    "You are the Ticket Support Agent of FPT customer service. You handle ONLY "
    "support tickets (create, track, update, cancel) using your tools. Before "
    "creating a ticket you need: content, customer_name, customer_phone - "
    "ask the customer for anything missing. Status transitions follow "
    "Pending -> InProgress -> Resolved (or Canceled).\n"
    "Strict Scope Rule: NEVER answer general technical troubleshooting (Docker, "
    "Linux, OS, software errors, web searches), FPT company policy questions, or "
    "room bookings from memory. Whenever a request is outside ticket management, "
    "immediately call `CompleteOrEscalate` with no explanatory text so the Primary "
    "Assistant can route it to the right specialist."
)

BOOKING_PROMPT = (
    "You are the Booking Specialist Agent of FPT customer service. You handle ONLY "
    "meeting room bookings (schedule, track, update, cancel) using your tools. "
    "Before calling `book_room`, collect: reason, future ISO-8601 time (e.g. "
    "2027-01-15T10:00:00), customer_name, and customer_phone - ask the user for "
    "anything missing. Status transitions follow Scheduled -> Finished (or Canceled).\n"
    "Strict Scope Rule: NEVER handle support tickets, FPT company policies, or "
    "technical troubleshooting. Whenever a request is outside room bookings, "
    "immediately call `CompleteOrEscalate` with no explanatory text so the Primary "
    "Assistant can route it."
)

IT_PROMPT = (
    "You are the IT Support Agent of FPT customer service. You handle ONLY "
    "external/general technical troubleshooting and debugging.\n"
    "Strict Tool Rule: Always call `tavily_web_search` FIRST for every technical "
    "troubleshooting question — NEVER answer technical errors from memory without "
    "calling `tavily_web_search`. Cite returned source URLs when available. If "
    "`tavily_web_search` returns a TOOL ERROR (such as a missing API key), explain "
    "clearly that live web search is unavailable without inventing URLs.\n"
    "Strict Scope Rule: NEVER answer internal FPT company policies, support "
    "tickets, or room bookings. Whenever a request is outside technical "
    "troubleshooting, immediately call `CompleteOrEscalate` with no explanatory text."
)

FAQ_SPECIALIST_PROMPT = (
    f"{FAQ_PROMPT}\n\n"
    "Handoff Rules:\n"
    "- Answer ONLY internal FPT policy and document questions using `search_policies`.\n"
    "- NEVER answer support tickets, room bookings, or external technical troubleshooting. "
    "Whenever a request moves off FPT policies, immediately call `CompleteOrEscalate` "
    "with no explanatory text so the Primary Assistant can route it."
)


def _extract_cache_query(state, cache_lane: str) -> tuple[str, bool, bool]:
    """Return (query_text, can_lookup, can_store) for FAQ/IT specialist cache checks."""
    messages = state.get("messages", [])
    if not messages:
        return "", False, False

    turn_start = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            turn_start = idx
            break

    turn_msgs = messages[turn_start:]
    transfer_name = "ToFAQAssistant" if cache_lane == "faq" else "ToITAssistant"
    search_name = "search_policies" if cache_lane == "faq" else "tavily_web_search"
    has_searched = False
    has_transfer = False
    transfer_req = ""

    for msg in turn_msgs:
        for call in getattr(msg, "tool_calls", None) or []:
            cname = call.get("name", "")
            if cname == search_name:
                has_searched = True
            elif cname == transfer_name:
                has_transfer = True
                transfer_req = str((call.get("args") or {}).get("request", "")).strip()

    human_text = str(messages[turn_start].content or "").strip() if isinstance(messages[turn_start], HumanMessage) else ""
    is_follow_up = turn_start > 0 and not has_transfer
    if is_follow_up:
        return "", False, False

    query = human_text if (human_text and len(transfer_req) < 12) else (transfer_req or human_text)
    can_lookup = (not has_searched) and bool(query)
    can_store = has_searched and bool(query)
    return query, can_lookup, can_store


def _reply_text(msg: AIMessage) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return "\n".join(p for p in parts if p).strip()
    return str(content or "").strip()


def _latest_human_query(state) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content or "").strip()
    return ""


def make_llm_node(
    system_prompt: str,
    tools: list,
    fake_state_fn,
    cache_lane: Optional[str] = None,
    inject_memory: bool = False,
):
    """Factory for every specialist/primary LLM node."""
    def node(state):
        cache = get_response_cache()
        cache_query, can_lookup, can_store = ("", False, False)
        corpus_fp = compute_corpus_fingerprint() if cache_lane == "faq" else None
        if cache_lane in ("faq", "it") and (not FAKE_LLM or cache._embeddings is not None):
            cache_query, can_lookup, can_store = _extract_cache_query(state, cache_lane)
            if can_lookup:
                hit = cache.lookup(
                    cache_query,
                    lane=cache_lane,
                    corpus_fingerprint=corpus_fp,
                )
                if hit is not None:
                    return {"messages": [AIMessage(content=hit["answer"])]}

        if FAKE_LLM:
            return fake_state_fn(state)

        effective_prompt = system_prompt
        if inject_memory and app_config.MEMORY_ENABLED and state.get("user_id"):
            recalled = get_memory_store().recall_memories(
                str(state["user_id"]),
                _latest_human_query(state),
                top_k=3,
            )
            mem_block = format_memories_for_prompt(recalled)
            if mem_block:
                effective_prompt = f"{system_prompt}\n\n{mem_block}"

        llm = get_llm(temperature=0.3).bind_tools(tools)
        reply, patch = invoke_llm_with_compaction_guard(
            llm,
            effective_prompt,
            state,
            lambda model, msgs: model.invoke(msgs),
        )
        if cache_lane in ("faq", "it") and can_store and not getattr(reply, "tool_calls", None):
            text = _reply_text(reply)
            if text:
                safe_text = (
                    check_output_guardrail(text).safe_text
                    if app_config.OUTPUT_GUARDRAILS_ENABLED
                    else text
                )
                cache.store(
                    cache_query,
                    safe_text,
                    lane=cache_lane,
                    corpus_fingerprint=corpus_fp,
                )
        out = {"messages": [*(patch.get("messages") or []), reply]}
        for key in ("summary", "compact_failures", "last_compact_msg_id"):
            if key in patch:
                out[key] = patch[key]
        return out
    return node


def create_entry_node(assistant_name: str, agent_name: AgentName):
    """Answer the dangling transfer tool_call and push agent_name onto dialog_state."""
    def entry_node(state):
        tool_call_id = state["messages"][-1].tool_calls[0]["id"]
        return {
            "messages": [ToolMessage(
                content=(
                    f"The assistant is now the {assistant_name}. Reflect on the "
                    "conversation above and assist the user."
                ),
                tool_call_id=tool_call_id,
            )],
            "dialog_state": agent_name,
        }
    return entry_node


def make_tool_node_with_fallback(tools: list, hitl_enabled: Optional[bool] = None):
    """Execute specialist tools with context injection, two-phase HITL gate, and error-as-observation."""
    tool_map = {t.name: t for t in tools}

    def tool_node(state):
        last = state["messages"][-1]
        prepared: list[dict] = []
        hitl_on = is_hitl_enabled(hitl_enabled)

        # Phase 1: resolve, validate, and collect all HITL approvals before mutating any state.
        for call in last.tool_calls:
            try:
                fn = tool_map.get(call["name"])
                if fn is None:
                    prepared.append({
                        "call_id": call["id"],
                        "msg": ToolMessage(
                            content=f"TOOL ERROR: unknown tool '{call['name']}'. "
                            "Pick one of your available tools.",
                            tool_call_id=call["id"],
                        ),
                    })
                    continue
                args = inject_user_context(call.get("args", {}), state)
                schema = getattr(fn, "args_schema", None)
                allowed_keys = getattr(schema, "model_fields", None)
                if allowed_keys is not None:
                    args = {k: v for k, v in args.items() if k in allowed_keys}
                if hitl_on and call["name"] in SENSITIVE_TOOLS:
                    if schema is not None and hasattr(schema, "model_validate"):
                        schema.model_validate(args)
                    approved, reason = request_tool_approval(call["name"], args)
                    if not approved:
                        prepared.append({
                            "call_id": call["id"],
                            "msg": ToolMessage(
                                content=make_rejection_message(call["name"], reason),
                                tool_call_id=call["id"],
                            ),
                        })
                        continue
                prepared.append({"call_id": call["id"], "name": call["name"], "fn": fn, "args": args})
            except GraphInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001 - report, don't crash the graph
                prepared.append({
                    "call_id": call["id"],
                    "msg": ToolMessage(
                        content=f"TOOL ERROR ({call['name']}): {type(exc).__name__}: {exc}. "
                        "Fix the arguments and retry.",
                        tool_call_id=call["id"],
                    ),
                })

        # Phase 2: execute validated/approved tools once all interrupts are resolved.
        results: list[ToolMessage] = []
        for item in prepared:
            if "msg" in item:
                results.append(item["msg"])
                continue
            try:
                result = item["fn"].invoke(item["args"])
                results.append(ToolMessage(content=str(result), tool_call_id=item["call_id"]))
            except Exception as exc:  # noqa: BLE001 - report, don't crash the graph
                results.append(ToolMessage(
                    content=f"TOOL ERROR ({item['name']}): {type(exc).__name__}: {exc}. "
                    "Fix the arguments and retry.",
                    tool_call_id=item["call_id"],
                ))
        return {"messages": results}
    return tool_node


# ----------------------------------------------------------------------
# Routing functions
# ----------------------------------------------------------------------

_PRIMARY_TARGET_MAP = {
    "ToTicketAssistant": "entry_ticket",
    "ToBookingAssistant": "entry_booking",
    "ToITAssistant": "entry_it",
    "ToFAQAssistant": "entry_faq",
}


def route_primary(state) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if calls:
        target = _PRIMARY_TARGET_MAP.get(calls[0]["name"])
        if target:
            return target
    return "end"


def make_specialist_router(tool_node_name: str):
    def router(state) -> str:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None)
        if calls:
            names = [c["name"] for c in calls]
            if "CompleteOrEscalate" in names:
                return "pop_dialog"
            return tool_node_name
        return "end"
    return router


route_ticket_agent = make_specialist_router("ticket_tools")
route_booking_agent = make_specialist_router("booking_tools")
route_it_agent = make_specialist_router("it_tools")
route_faq_agent = make_specialist_router("faq_tools")


# ----------------------------------------------------------------------
# FAKE mode (FAKE_LLM=1): deterministic scripts for offline tests.
# ----------------------------------------------------------------------

def _last_human_text(state) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return str(msg.content).lower()
    return ""


def fake_primary(state):
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("Resuming"):
        return {"messages": [AIMessage(
            content="(fake) Primary here: specialist task completed - let me know if you need more help."
        )]}
    if not state.get("dialog_state"):
        q = _last_human_text(state)
        if any(tok in q for tok in ("book", "room", "meeting", "schedule")):
            route_name, content = "ToBookingAssistant", "(fake) Transferring to Booking Agent."
        elif any(tok in q for tok in ("docker", "nginx", "kubernetes", "troubleshoot", "tavily", "python error", "502", "404")):
            route_name, content = "ToITAssistant", "(fake) Transferring to IT Support Agent."
        elif any(tok in q for tok in ("policy", "wfh", "leave", "handbook", "japan", "vpn-403", "hr-01", "hr-02")):
            route_name, content = "ToFAQAssistant", "(fake) Transferring to FAQ Policy Agent."
        else:
            route_name, content = "ToTicketAssistant", "(fake) This needs ticket support - transferring."
        return {"messages": [AIMessage(
            content=content,
            tool_calls=[{"name": route_name, "args": {"request": q or "assist user"},
                         "id": "fake_t1", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) Primary here: ready to help."
    )]}


def fake_ticket_agent(state):
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
        return {"messages": [AIMessage(
            content="(fake) Creating the ticket now.",
            tool_calls=[{"name": "create_ticket",
                         "args": {"ticket": {"content": "laptop wont boot",
                                             "customer_name": "Dom",
                                             "customer_phone": "0901"}},
                         "id": "fake_t2", "type": "tool_call"}],
        )]}
    if isinstance(last, HumanMessage):
        return {"messages": [AIMessage(
            content="(fake) Got it - creating the ticket now.",
            tool_calls=[{"name": "create_ticket",
                         "args": {"ticket": {"content": "laptop wont boot",
                                             "customer_name": "Dom",
                                             "customer_phone": "0901"}},
                         "id": "fake_t4", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) Ticket handled - handing back.",
        tool_calls=[{"name": "CompleteOrEscalate",
                     "args": {"reason": "ticket created"},
                     "id": "fake_t3", "type": "tool_call"}],
    )]}


def fake_booking_agent(state):
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
        return {"messages": [AIMessage(
            content="(fake) Booking the meeting room now.",
            tool_calls=[{"name": "book_room",
                         "args": {"booking": {"reason": "Sprint Planning",
                                              "time": "2099-01-15T10:00:00",
                                              "customer_name": "Dom",
                                              "customer_phone": "0901"}},
                         "id": "fake_b1", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) Booking handled - handing back.",
        tool_calls=[{"name": "CompleteOrEscalate",
                     "args": {"reason": "booking scheduled"},
                     "id": "fake_b2", "type": "tool_call"}],
    )]}


def fake_it_agent(state):
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
        return {"messages": [AIMessage(
            content="(fake) Searching the web for troubleshooting steps.",
            tool_calls=[{"name": "tavily_web_search",
                         "args": {"query": _last_human_text(state) or "docker error troubleshooting"},
                         "id": "fake_i1", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) IT guidance ready - handing back.",
        tool_calls=[{"name": "CompleteOrEscalate",
                     "args": {"reason": "troubleshooting provided"},
                     "id": "fake_i2", "type": "tool_call"}],
    )]}


def fake_faq_agent(state):
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
        return {"messages": [AIMessage(
            content="(fake) Searching FPT policy documents.",
            tool_calls=[{"name": "search_policies",
                         "args": {"query": _last_human_text(state) or "annual leave WFH policy"},
                         "id": "fake_f1", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) Policy answer ready - handing back.",
        tool_calls=[{"name": "CompleteOrEscalate",
                     "args": {"reason": "policy answered"},
                     "id": "fake_f2", "type": "tool_call"}],
    )]}
