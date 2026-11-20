"""Offline unit tests for Task 1 state management: dialog stack & context injection."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, ToolMessage

from agentic import inject_user_context, pop_dialog_state, update_dialog_stack


def test_update_dialog_stack_push_pop_and_guards():
    stack = update_dialog_stack([], "ticket_agent")
    assert stack == ["ticket_agent"]

    stack = update_dialog_stack(stack, "faq_agent")
    assert stack == ["ticket_agent", "faq_agent"]

    assert update_dialog_stack(stack, None) == ["ticket_agent", "faq_agent"]
    assert update_dialog_stack(stack, []) == ["ticket_agent", "faq_agent"]

    stack = update_dialog_stack(stack, "pop")
    assert stack == ["ticket_agent"]

    stack = update_dialog_stack(stack, "pop")
    assert stack == []

    assert update_dialog_stack([], "pop") == []


def test_pop_dialog_state_single_complete_or_escalate():
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "CompleteOrEscalate",
                "args": {"reason": "done"},
                "id": "tc_1",
                "type": "tool_call",
            }
        ],
    )
    patch = pop_dialog_state({"messages": [ai_msg]})
    assert patch["dialog_state"] == "pop"
    assert len(patch["messages"]) == 1
    msg = patch["messages"][0]
    assert isinstance(msg, ToolMessage)
    assert msg.tool_call_id == "tc_1"
    assert msg.content.startswith("Resuming dialog with the Primary Assistant")


def test_pop_dialog_state_answers_parallel_sibling_tool_calls():
    ai_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "CompleteOrEscalate",
                "args": {"reason": "outside specialty"},
                "id": "tc_esc",
                "type": "tool_call",
            },
            {
                "name": "create_ticket",
                "args": {"ticket": {"content": "broken screen"}},
                "id": "tc_sib",
                "type": "tool_call",
            },
        ],
    )
    patch = pop_dialog_state({"messages": [ai_msg]})
    assert patch["dialog_state"] == "pop"
    by_id = {m.tool_call_id: m for m in patch["messages"]}
    assert set(by_id.keys()) == {"tc_esc", "tc_sib"}
    assert by_id["tc_esc"].content.startswith("Resuming")
    assert "canceled" in by_id["tc_sib"].content.lower()


def test_pop_dialog_state_handles_no_tool_calls():
    assert pop_dialog_state({"messages": []}) == {"dialog_state": "pop", "messages": []}
    assert pop_dialog_state({"messages": [AIMessage(content="hello")]}) == {
        "dialog_state": "pop",
        "messages": [],
    }


def test_inject_user_context_fills_missing_and_preserves_explicit():
    state = {"user_id": "u_dom", "email": "dom@fpt.com"}

    top_level = inject_user_context({"query": "wifi"}, state)
    assert top_level == {"query": "wifi", "user_id": "u_dom", "email": "dom@fpt.com"}

    original = {"ticket": {"content": "laptop won't boot"}}
    nested = inject_user_context(original, state)
    assert nested["ticket"]["email"] == "dom@fpt.com"
    assert nested["ticket"]["user_id"] == "u_dom"
    assert "email" not in original["ticket"]

    explicit = inject_user_context(
        {"ticket": {"content": "laptop won't boot", "email": "custom@fpt.com"}},
        state,
    )
    assert explicit["ticket"]["email"] == "custom@fpt.com"
