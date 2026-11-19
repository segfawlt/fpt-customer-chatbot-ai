"""Assignment 03 - Task 5: agent nodes, handoffs, fallback execution, routing.

The two-loop structure (harness mental model):
  OUTER loop  = baton-passing: Primary Assistant transfers via routing tools
                (entry node pushes the stack); specialists return via
                CompleteOrEscalate (pop_dialog_state pops the stack).
  INNER loop  = each specialist is its own mini ReAct machine: LLM node ->
                tool_node_with_fallback -> LLM node ... until it answers or
                escalates.

This file holds everything EXCEPT the wiring (agentic_graph.py is the map).

Defense layers here (D8):
  - tool_node_with_fallback: EVERY tool result - success, business error, or
    exception - becomes a ToolMessage observation. Layer 2 made explicit.
  - inject_user_context runs inside it: context fields are filled by code,
    never trusted to the model.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from agentic import AgentName, CompleteOrEscalate, inject_user_context, pop_dialog_state  # noqa: F401 (pop re-exported for graph)
from config import FAKE_LLM, get_llm
from ticket_tools import TICKET_TOOLS

# ----------------------------------------------------------------------
# Routing tools (Task 5 item 1) - schema-only baton-passes, never executed.
# Only the ones whose specialists are WIRED get bound to the Primary
# Assistant; Booking/IT schemas wait for Tasks 3-4 to give them targets.
# ----------------------------------------------------------------------

class ToTicketAssistant(BaseModel):
    """Transfer the conversation to the Ticket Support Agent. Use when the
    customer reports an issue that needs a support ticket."""

    request: str = Field(description="One line: what the customer needs")


class ToBookingAssistant(BaseModel):
    """Transfer to the Booking Agent. (Specialist not wired yet - Task 3.)"""

    request: str = Field(description="One line: what the customer needs")


class ToITAssistant(BaseModel):
    """Transfer to the IT Support Agent. (Specialist not wired yet - Task 4.)"""

    request: str = Field(description="One line: what the customer needs")


# Bound by the Primary Assistant - grows as specialists come online.
PRIMARY_ROUTES = [ToTicketAssistant]


# ----------------------------------------------------------------------
# The two personas (control points - plain text, edit and predict)
# ----------------------------------------------------------------------

PRIMARY_PROMPT = (
    "You are the Primary Assistant of FPT customer service. You greet and "
    "route: transfer to a specialist with the routing tools when the request "
    "matches one. When a specialist hands the conversation back, summarize "
    "what was done and assist the user further. For simple questions you can "
    "answer directly without transferring."
)

TICKET_PROMPT = (
    "You are the Ticket Support Agent of FPT customer service. You create, "
    "track, update, and cancel support tickets using your tools. Before "
    "creating a ticket you need: content, customer_name, customer_phone - "
    "ask the customer for anything missing. When the request is fully "
    "handled, or is not about tickets, call CompleteOrEscalate to return "
    "control to the Primary Assistant."
)


def make_llm_node(system_prompt: str, tools: list, fake_state_fn):
    """Factory for every specialist/primary LLM node (THINK workers).

    One body, many agents: the persona and the tool list are the only
    differences. fake_state_fn is the deterministic offline behavior used
    when FAKE_LLM=1 (keyless verification, D1 convention).
    """
    def node(state):
        if FAKE_LLM:
            return fake_state_fn(state)
        llm = get_llm(temperature=0.3).bind_tools(tools)
        reply = llm.invoke([SystemMessage(content=system_prompt), *state["messages"]])
        return {"messages": [reply]}
    return node


# ----------------------------------------------------------------------
# Entry node factory (Task 5 item 2) - the baton-pass in code.
# Answers the dangling transfer tool_call (that handoff note is the FIRST
# thing the specialist LLM reads) and pushes the agent onto the stack.
# ----------------------------------------------------------------------

def create_entry_node(assistant_name: str, agent_name: AgentName):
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
            "dialog_state": agent_name,   # push: the reducer handles it
        }
    return entry_node


# ----------------------------------------------------------------------
# tool_node_with_fallback (Task 5 item 4) - the OBSERVE executor, ours:
# success, business error, or exception ALL become ToolMessage observations,
# and context injection runs before every call.
# ----------------------------------------------------------------------

def make_tool_node_with_fallback(tools: list):
    tool_map = {t.name: t for t in tools}

    def tool_node(state):
        last = state["messages"][-1]
        results = []
        for call in last.tool_calls:
            try:
                fn = tool_map.get(call["name"])
                if fn is None:
                    results.append(ToolMessage(
                        content=f"TOOL ERROR: unknown tool '{call['name']}'. "
                        "Pick one of your available tools.",
                        tool_call_id=call["id"],
                    ))
                    continue
                args = inject_user_context(call.get("args", {}), state)
                result = fn.invoke(args)   # Pydantic validation raises here (layer 1)
                results.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            except Exception as exc:  # noqa: BLE001 - report, don't crash the graph
                results.append(ToolMessage(
                    content=f"TOOL ERROR ({call['name']}): {type(exc).__name__}: {exc}. "
                    "Fix the arguments and retry.",
                    tool_call_id=call["id"],
                ))
        return {"messages": results}
    return tool_node


# ----------------------------------------------------------------------
# Routing (traffic lights). Primary routes on transfer calls; specialists
# route on CompleteOrEscalate vs real tool calls vs a plain answer.
# ----------------------------------------------------------------------

def route_primary(state) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if calls and calls[0]["name"] == "ToTicketAssistant":
        return "entry_ticket"
    return "end"   # the Primary answered directly (or nothing to route)


def route_ticket_agent(state) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if calls:
        names = [c["name"] for c in calls]
        if "CompleteOrEscalate" in names:
            return "pop_dialog"
        return "ticket_tools"
    return "end"


# ----------------------------------------------------------------------
# FAKE mode (FAKE_LLM=1): deterministic script for keyless verification.
# transfer -> create ticket -> escalate -> back to primary -> summarize.
# ----------------------------------------------------------------------

def fake_primary(state):
    last = state["messages"][-1]
    # Just got the baton back? Summarize instead of transferring again,
    # otherwise the scripted fake would loop forever (real models stop
    # because they recognize the completed work; the fake needs this check).
    if isinstance(last, ToolMessage) and str(last.content).startswith("Resuming"):
        return {"messages": [AIMessage(
            content="(fake) Primary here: your ticket was created - support will follow up."
        )]}
    if not state.get("dialog_state"):
        return {"messages": [AIMessage(
            content="(fake) This needs ticket support - transferring.",
            tool_calls=[{"name": "ToTicketAssistant", "args": {},
                         "id": "fake_t1", "type": "tool_call"}],
        )]}
    return {"messages": [AIMessage(
        content="(fake) Primary here: your ticket was created - support will follow up."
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
        # follow-up turn: the customer provided the missing details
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
