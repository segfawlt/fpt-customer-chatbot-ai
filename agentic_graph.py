"""Complete FPT multi-agent graph uniting Primary Assistant and all 4 specialists.

Two-loop hierarchy:
  START -> route_start(dialog_state) -> primary_assistant | specialist
  primary_assistant --(To*Assistant)--> entry_* --> *_agent <-> *_tools
                                                        |
                                            (CompleteOrEscalate)
                                                        v
                                                   pop_dialog --> primary_assistant
"""

from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agentic import AgenticState, CompleteOrEscalate, pop_dialog_state
from agents import (
    BOOKING_PROMPT,
    FAQ_SPECIALIST_PROMPT,
    IT_PROMPT,
    PRIMARY_PROMPT,
    PRIMARY_ROUTES,
    TICKET_PROMPT,
    create_entry_node,
    fake_booking_agent,
    fake_faq_agent,
    fake_it_agent,
    fake_primary,
    fake_ticket_agent,
    make_llm_node,
    make_tool_node_with_fallback,
    route_booking_agent,
    route_faq_agent,
    route_it_agent,
    route_primary,
    route_ticket_agent,
)
from booking_tools import BOOKING_TOOLS
from compaction import get_thread_context_status, make_compact_node
from it_tools import IT_TOOLS
from rag.guardrails import check_input_guardrail
from rag.retriever import search_policies
from ticket_tools import TICKET_TOOLS

_WIRED_SPECIALISTS = {
    "ticket_agent": "ticket_agent",
    "booking_agent": "booking_agent",
    "it_agent": "it_agent",
    "faq_agent": "faq_agent",
}


def route_start(state) -> str:
    """Stack-aware re-entry (D11): resume at top of dialog_state or Primary when empty."""
    stack = state.get("dialog_state") or []
    if stack and stack[-1] in _WIRED_SPECIALISTS:
        return _WIRED_SPECIALISTS[stack[-1]]
    return "primary_assistant"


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


def build_agentic_graph(checkpointer=None):
    """Build and compile the full 4-specialist hierarchical multi-agent graph."""
    builder = StateGraph(AgenticState)

    builder.add_node(
        "primary_assistant",
        make_llm_node(PRIMARY_PROMPT, PRIMARY_ROUTES, fake_primary),
    )
    builder.add_node("pop_dialog", pop_dialog_state)
    builder.add_edge("pop_dialog", "primary_assistant")
    builder.add_node("compact", make_compact_node())
    builder.add_edge("compact", END)

    specialists = [
        ("entry_ticket", "Ticket Support Agent", "ticket_agent", TICKET_PROMPT, TICKET_TOOLS, fake_ticket_agent, "ticket_tools", route_ticket_agent),
        ("entry_booking", "Booking Specialist Agent", "booking_agent", BOOKING_PROMPT, BOOKING_TOOLS, fake_booking_agent, "booking_tools", route_booking_agent),
        ("entry_it", "IT Support Agent", "it_agent", IT_PROMPT, IT_TOOLS, fake_it_agent, "it_tools", route_it_agent),
        ("entry_faq", "FAQ Policy Agent", "faq_agent", FAQ_SPECIALIST_PROMPT, [search_policies], fake_faq_agent, "faq_tools", route_faq_agent),
    ]

    start_map = {"primary_assistant": "primary_assistant"}
    primary_map = {"end": "compact"}

    for entry_node, title, agent_node, prompt, tools, fake_fn, tool_node, router_fn in specialists:
        builder.add_node(entry_node, create_entry_node(title, agent_node))
        builder.add_node(agent_node, make_llm_node(prompt, [*tools, CompleteOrEscalate], fake_fn))
        builder.add_node(tool_node, make_tool_node_with_fallback(tools))

        builder.add_edge(entry_node, agent_node)
        builder.add_conditional_edges(
            agent_node,
            router_fn,
            {"pop_dialog": "pop_dialog", tool_node: tool_node, "end": "compact"},
        )
        builder.add_edge(tool_node, agent_node)

        start_map[agent_node] = agent_node
        primary_map[entry_node] = entry_node

    builder.add_conditional_edges(START, route_start, start_map)
    builder.add_conditional_edges("primary_assistant", route_primary, primary_map)

    return builder.compile(checkpointer=InMemorySaver() if checkpointer is None else checkpointer)


def ask_multi_agent(
    message: str,
    app=None,
    thread_id: str = "multi-cli",
    user_id: str = "u-42",
    email: Optional[str] = "employee@fpt.com",
    recursion_limit: int = 25,
) -> dict:
    """Run one turn against the full multi-agent graph with upfront input guardrails."""
    guard = check_input_guardrail(message)
    if not guard.allowed:
        return {
            "answer": guard.user_message or "",
            "nodes": [],
            "dialog_state": [],
            "blocked_by": guard.reason,
        }

    compiled = app or build_agentic_graph()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    payload: dict = {"messages": [HumanMessage(content=guard.cleaned_query)]}

    existing_vals = {}
    try:
        existing_vals = compiled.get_state(config).values or {}
    except Exception:  # noqa: BLE001 - treat uninitialized thread as first turn
        existing_vals = {}
    if not existing_vals.get("conversation_id"):
        payload["conversation_id"] = thread_id
        payload["user_id"] = user_id
        if email:
            payload["email"] = email

    executed_nodes: list[str] = []
    for chunk in compiled.stream(payload, config, stream_mode="updates"):
        executed_nodes.extend(chunk.keys())

    values = compiled.get_state(config).values or {}
    messages = values.get("messages", [])
    answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            answer = _extract_text(msg.content)
            break

    return {
        "answer": answer,
        "nodes": executed_nodes,
        "dialog_state": list(values.get("dialog_state") or []),
        "blocked_by": None,
        "context_status": get_thread_context_status(compiled, thread_id),
    }
