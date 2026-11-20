"""Offline A01-A03 regression suite: the FAKE_LLM=1 scripted behavior plus the
pure routing/reducer/stack helpers, so keyless runs still prove the machines."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agentic import inject_user_context, update_dialog_stack
from agentic_graph import build_agentic_graph, route_start
from config import FAKE_LLM
from graph import build_graph
from nodes import route_intent
from research import should_continue
from ticket_tools import TICKETS, cancel_ticket, create_ticket, track_ticket, update_ticket

if not FAKE_LLM:
    pytest.skip(
        "FAKE_LLM=1 required - these tests exercise the offline scripted mode",
        allow_module_level=True,
    )


# ---------------------------------------------------------------- A01

def test_route_intent_reads_last_human_message():
    # After chatbot_node replies, the bot's AIMessage is the last note on the
    # board - the signpost must scan backwards to the user's actual request.
    state = {
        "messages": [
            HumanMessage(content="I need help with billing"),
            AIMessage(content="(fake LLM) I can see 1 message(s) on the board."),
        ]
    }
    assert route_intent(state) == "help"
    assert route_intent({"messages": [HumanMessage(content="hello there")]}) == "general"


def test_thread_isolation_keeps_boards_separate():
    app = build_graph()
    config_a = {"configurable": {"thread_id": "machines-a"}}
    config_b = {"configurable": {"thread_id": "machines-b"}}

    app.invoke(
        {"messages": [HumanMessage(content="I need help with billing")],
         "user_name": "Dom", "session_id": "machines-a"},
        config_a,
    )
    app.invoke(
        {"messages": [HumanMessage(content="hi there")],
         "user_name": "Sam", "session_id": "machines-b"},
        config_b,
    )
    # help branch: bot reply + canned note; general branch: bot reply only
    assert len(app.get_state(config_a).values["messages"]) == 3
    assert len(app.get_state(config_b).values["messages"]) == 2

    # a second turn grows only a's board, and the canned reply proves memory
    app.invoke({"messages": [HumanMessage(content="ok goodbye")]}, config_a)
    values = app.get_state(config_a).values
    assert len(values["messages"]) == 6
    assert "I can see 4 message(s)" in values["messages"][4].content
    assert len(app.get_state(config_b).values["messages"]) == 2


# ---------------------------------------------------------------- A02

def test_should_continue_seatbelt_cap():
    wants_tools = AIMessage(
        content="(fake) THINK",
        tool_calls=[{"name": "ai_research_expert", "args": {"query": "q"},
                     "id": "c1", "type": "tool_call"}],
    )
    assert should_continue({"messages": [wants_tools],
                            "current_iteration": 1, "max_iterations": 5}) == "tools"
    # seatbelt spent: end even though the model still wants tools (D8 layer 3)
    assert should_continue({"messages": [wants_tools],
                            "current_iteration": 5, "max_iterations": 5}) == "end"
    assert should_continue({"messages": [AIMessage(content="final answer")],
                            "current_iteration": 1, "max_iterations": 5}) == "end"


# ---------------------------------------------------------------- A03 helpers

def test_update_dialog_stack_push_pop_noop():
    assert update_dialog_stack([], None) == []
    assert update_dialog_stack([], []) == []  # the [[]] seeding-bug guard
    assert update_dialog_stack(["primary_assistant"], "ticket_agent") == [
        "primary_assistant", "ticket_agent",
    ]
    assert update_dialog_stack(["primary_assistant", "ticket_agent"], "pop") == [
        "primary_assistant",
    ]
    assert update_dialog_stack([], "pop") == []


def test_inject_user_context_fills_only_missing():
    state = {"user_id": "u-42", "email": "dom@fpt.com"}
    # flat args: missing fields filled from context, provided fields kept
    assert inject_user_context({"content": "laptop", "email": "me@x.com"}, state) == {
        "content": "laptop", "email": "me@x.com", "user_id": "u-42",
    }
    # one nesting level (Pydantic-style {"ticket": {...}}): fill runs on the
    # outer args AND inside the nested dict
    assert inject_user_context(
        {"ticket": {"content": "laptop", "customer_name": "Dom"}}, state
    ) == {"ticket": {"content": "laptop", "customer_name": "Dom",
                     "user_id": "u-42", "email": "dom@fpt.com"},
          "user_id": "u-42", "email": "dom@fpt.com"}
    # empty context fills nothing
    assert inject_user_context({"content": "x"}, {}) == {"content": "x"}


def test_ticket_tools_crud_and_error_strings():
    TICKETS.clear()
    created = create_ticket.invoke({"ticket": {"content": "laptop wont boot",
                                               "customer_name": "Dom",
                                               "customer_phone": "0901"}})
    assert "created with status Pending" in created
    ticket_id = next(iter(TICKETS))
    assert TICKETS[ticket_id]["status"] == "Pending"

    assert ticket_id in track_ticket.invoke({"track": {"ticket_id": ticket_id}})

    update_ticket.invoke({"update": {"ticket_id": ticket_id, "status": "InProgress"}})
    assert TICKETS[ticket_id]["status"] == "InProgress"
    assert "Nothing to update" in update_ticket.invoke(
        {"update": {"ticket_id": ticket_id}}
    )

    cancel_ticket.invoke({"cancel": {"ticket_id": ticket_id}})
    assert TICKETS[ticket_id]["status"] == "Canceled"

    # business failures are observations, never exceptions (D8)
    assert "TOOL ERROR" in track_ticket.invoke({"track": {"ticket_id": "nope"}})
    assert "TOOL ERROR" in update_ticket.invoke(
        {"update": {"ticket_id": "nope", "status": "Resolved"}}
    )
    assert "TOOL ERROR" in cancel_ticket.invoke({"cancel": {"ticket_id": "nope"}})


# ---------------------------------------------------------------- A03 graph

def test_route_start_reenters_at_top_of_stack():
    # pure traffic light: empty stack -> Primary owns it; specialist on top ->
    # the specialist resumes without the Primary fumbling the hand-back (D11)
    assert route_start({"dialog_state": []}) == "primary_assistant"
    assert route_start({}) == "primary_assistant"
    assert route_start({"dialog_state": ["ticket_agent"]}) == "ticket_agent"
    assert route_start({"dialog_state": ["primary_assistant", "ticket_agent"]}) == "ticket_agent"


def test_agentic_graph_two_loop_cycle_and_reentry():
    TICKETS.clear()
    app = build_agentic_graph()
    config = {"configurable": {"thread_id": "machines-graph"}}
    context = {"conversation_id": "machines-graph", "user_id": "u-42",
               "email": "dom@fpt.com"}

    def run_turn(text):
        payload = dict(context)
        payload["messages"] = [HumanMessage(content=text)]
        nodes = []
        for chunk in app.stream(payload, config, stream_mode="updates"):
            nodes.extend(chunk.keys())
        return nodes

    # turn 1: Primary -> transfer -> ticket agent creates the ticket ->
    # escalates -> pop -> Primary summarizes (the full scripted cycle)
    turn1 = run_turn("My laptop won't boot, I need help")
    assert "entry_ticket" in turn1
    assert app.get_state(config).values.get("dialog_state") == []

    # The fake scripts always complete the cycle, so a turn never ENDS with
    # the specialist still owning the stack - the state only the real model
    # produces. Seed it to exercise D11 re-entry through the real graph.
    app.update_state(config, {"dialog_state": "ticket_agent"})

    turn2 = run_turn("I'm Dom, phone 0901, and my email is on file")
    assert turn2[0] == "ticket_agent"          # resumed at the top of the stack
    assert "entry_ticket" not in turn2         # no fresh baton-pass happened
    assert "primary_assistant" in turn2        # pop_dialog handed back to it
    assert app.get_state(config).values.get("dialog_state") == []

    ticket = list(TICKETS.values())[-1]
    assert ticket["customer_name"] == "Dom"
    assert ticket["customer_phone"] == "0901"
    assert ticket["email"] == "dom@fpt.com"    # injected from context, not typed
