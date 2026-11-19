"""Assignment 03 - Task 5: the complete FPT chatbot graph (Ticket wired).

The full two-loop map - outer baton-passes, inner ReAct per specialist:

    START -> primary_assistant --(ToTicketAssistant)--> entry_ticket --> ticket_agent
                ^  ^                                   |                    |
                |  └──────(pop_dialog)─────────────────┼────────────────────┤
                │                                      └-> ticket_tools ────┘
                └──(direct answer)──────────> END <───(answer/escalate routing)

Booking / IT / FAQ slots: their routing-tool schemas exist in agents.py;
their nodes get added here in Tasks 3-4 (one entry node + one conditional
edge each, same pattern as ticket).
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agents import (
    PRIMARY_ROUTES,
    PRIMARY_PROMPT,
    TICKET_PROMPT,
    create_entry_node,
    fake_primary,
    fake_ticket_agent,
    make_llm_node,
    make_tool_node_with_fallback,
    route_primary,
    route_ticket_agent,
)
from agentic import AgenticState, CompleteOrEscalate, pop_dialog_state
from ticket_tools import TICKET_TOOLS


def route_start(state) -> str:
    """Stack-aware re-entry (harness rule: a new turn resumes at the top of
    the call stack). Empty stack = Primary owns it; non-empty = the owning
    specialist continues WITHOUT the Primary getting a chance to fumble the
    hand-back (observed live: the small model re-entered at Primary and
    hallucinated 'ticket opened' without calling any tool).

    Justified deviation from the official pattern (which always re-enters at
    the primary and relies on it re-transferring). Extend WIRED_AGENTS in
    Tasks 3-4 when more specialists come online.
    """
    stack = state.get("dialog_state") or []
    wired = {"ticket_agent": "ticket_agent"}   # AgentName -> graph node name
    if stack and stack[-1] in wired:
        return wired[stack[-1]]
    return "primary_assistant"


def build_agentic_graph():
    builder = StateGraph(AgenticState)

    # --- phone book ---
    builder.add_node("primary_assistant",
                     make_llm_node(PRIMARY_PROMPT, PRIMARY_ROUTES, fake_primary))
    builder.add_node("entry_ticket", create_entry_node("Ticket Support Agent", "ticket_agent"))
    builder.add_node("ticket_agent",
                     make_llm_node(TICKET_PROMPT, TICKET_TOOLS + [CompleteOrEscalate],
                                   fake_ticket_agent))
    builder.add_node("ticket_tools", make_tool_node_with_fallback(TICKET_TOOLS))
    builder.add_node("pop_dialog", pop_dialog_state)

    # --- map: outer loop (baton-passes) ---
    builder.add_conditional_edges(START, route_start,
                                  {"primary_assistant": "primary_assistant",
                                   "ticket_agent": "ticket_agent"})
    builder.add_conditional_edges("primary_assistant", route_primary,
                                  {"entry_ticket": "entry_ticket", "end": END})
    builder.add_edge("entry_ticket", "ticket_agent")     # pass the baton
    builder.add_edge("pop_dialog", "primary_assistant")  # take the baton back

    # --- map: inner loop (the ticket agent's mini ReAct machine) ---
    builder.add_conditional_edges("ticket_agent", route_ticket_agent,
                                  {"pop_dialog": "pop_dialog",
                                   "ticket_tools": "ticket_tools",
                                   "end": END})
    builder.add_edge("ticket_tools", "ticket_agent")

    return builder.compile(checkpointer=InMemorySaver())
