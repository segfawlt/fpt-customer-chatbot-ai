"""Offline tests for Human-in-the-Loop (HITL) approval across sequential, parallel, and UI flows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select
from starlette.testclient import TestClient

import agentic_graph
import agents
import config
import db
import harness_graph
import ui_server
from booking_tools import BOOKINGS
from ticket_tools import TICKETS


def test_sequential_hitl_approve_executes_ticket_write(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)
    app = agentic_graph.build_agentic_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res1 = agentic_graph.ask_multi_agent(
        "My laptop won't boot, please open a support ticket",
        app=app,
        thread_id="hitl-seq-approve",
        user_id="u-1",
        email="dom@fpt.com",
    )
    assert res1["interrupted"] is True
    assert len(res1["pending_approvals"]) == 1
    assert res1["pending_approvals"][0]["tool_name"] == "create_ticket"
    assert len(TICKETS) == 0

    res2 = agentic_graph.resume_multi_agent("y", app=app, thread_id="hitl-seq-approve")
    assert res2["interrupted"] is False
    assert len(TICKETS) == 1
    assert next(iter(TICKETS.values()))["email"] == "dom@fpt.com"


def test_sequential_hitl_reject_cancels_booking_without_crashing(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)
    app = agentic_graph.build_agentic_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res1 = agentic_graph.ask_multi_agent(
        "Book a meeting room for tomorrow",
        app=app,
        thread_id="hitl-seq-reject",
        user_id="u-2",
        email="an@fpt.com",
    )
    assert res1["interrupted"] is True
    assert res1["pending_approvals"][0]["tool_name"] == "book_room"
    assert len(BOOKINGS) == 0

    res2 = agentic_graph.resume_multi_agent(
        {"approved": False, "reason": "Wrong time slot"},
        app=app,
        thread_id="hitl-seq-reject",
    )
    assert res2["interrupted"] is False
    assert len(BOOKINGS) == 0

    messages = app.get_state({"configurable": {"thread_id": "hitl-seq-reject"}}).values["messages"]
    assert any(
        isinstance(m, ToolMessage) and "ACTION CANCELED BY USER" in str(m.content)
        for m in messages
    )


def test_sequential_read_only_tools_do_not_interrupt(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)
    monkeypatch.setattr("rag.retriever.PolicyRetriever.retrieve", lambda self, *a, **kw: [])
    app = agentic_graph.build_agentic_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res = agentic_graph.ask_multi_agent(
        "What is the WFH policy?",
        app=app,
        thread_id="hitl-seq-readonly",
    )
    assert res["interrupted"] is False
    assert res["pending_approvals"] == []


def test_sequential_invalid_args_return_tool_error_without_interrupting(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)

    def bad_booking_fake(state):
        last = state["messages"][-1]
        if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{
                            "name": "book_room",
                            "args": {
                                "booking": {
                                    "reason": "Past test",
                                    "time": "2020-01-01T10:00:00",
                                    "customer_name": "Dom",
                                    "customer_phone": "0901",
                                }
                            },
                            "id": "bad_b1",
                            "type": "tool_call",
                        }],
                    )
                ]
            }
        return {"messages": [AIMessage(content="(fake) Please provide a future booking date.")]}

    monkeypatch.setattr(agentic_graph, "fake_booking_agent", bad_booking_fake)
    app = agentic_graph.build_agentic_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res = agentic_graph.ask_multi_agent(
        "Book a meeting room",
        app=app,
        thread_id="hitl-seq-badargs",
    )
    assert res["interrupted"] is False
    assert len(BOOKINGS) == 0


def test_parallel_harness_hitl_compound_zero_worker_replay(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr("rag.retriever.PolicyRetriever.retrieve", lambda self, *a, **kw: [])
    worker_calls = {"ticket": 0}
    orig_fake_ticket = harness_graph._fake_ticket_llm

    def counting_fake_ticket(messages, task):
        worker_calls["ticket"] += 1
        return orig_fake_ticket(messages, task)

    monkeypatch.setattr(harness_graph, "_fake_ticket_llm", counting_fake_ticket)

    app = harness_graph.build_harness_graph(checkpointer=InMemorySaver(), hitl_enabled=True)
    res1 = harness_graph.ask_harness(
        "What is the WFH policy and open a support ticket for broken laptop?",
        app=app,
        thread_id="hitl-par-approve",
        user_id="u-9",
        email="dom@fpt.com",
    )
    assert res1["interrupted"] is True
    assert len(res1["pending_approvals"]) == 1
    assert res1["pending_approvals"][0]["tool_name"] == "create_ticket"
    assert len(TICKETS) == 0
    calls_before_resume = worker_calls["ticket"]

    res2 = harness_graph.resume_harness("y", app=app, thread_id="hitl-par-approve")
    assert res2["interrupted"] is False
    assert len(TICKETS) == 1
    # Proves approval_gate resumed without re-running ticket_worker's LLM loop.
    assert worker_calls["ticket"] == calls_before_resume
    assert "FAQ Policy Specialist" in res2["answer"]
    assert "Ticket Support Specialist" in res2["answer"]


def test_parallel_harness_multi_write_approves_each_once(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    app = harness_graph.build_harness_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res1 = harness_graph.ask_harness(
        "Open a ticket for broken monitor and book a room for Friday",
        app=app,
        thread_id="hitl-par-multi",
        user_id="u-10",
        email="dom@fpt.com",
    )
    assert res1["interrupted"] is True
    assert len(TICKETS) == 0
    assert len(BOOKINGS) == 0

    res2 = harness_graph.resume_harness("y", app=app, thread_id="hitl-par-multi")
    assert res2["interrupted"] is True
    # Must not execute either write until all queued approvals finish.
    assert len(TICKETS) == 0
    assert len(BOOKINGS) == 0

    res3 = harness_graph.resume_harness("y", app=app, thread_id="hitl-par-multi")
    assert res3["interrupted"] is False
    assert len(TICKETS) == 1
    assert len(BOOKINGS) == 1


def test_parallel_harness_hitl_reject_skips_write(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    app = harness_graph.build_harness_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res1 = harness_graph.ask_harness(
        "Open a support ticket for broken monitor",
        app=app,
        thread_id="hitl-par-reject",
    )
    assert res1["interrupted"] is True
    assert len(TICKETS) == 0

    res2 = harness_graph.resume_harness(
        {"approved": False, "reason": "Never mind"},
        app=app,
        thread_id="hitl-par-reject",
    )
    assert res2["interrupted"] is False
    assert len(TICKETS) == 0
    assert "ACTION CANCELED BY USER" in res2["answer"]


def test_ui_server_hitl_interrupt_and_confirm_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)
    monkeypatch.setattr(config, "HITL_ENABLED", True)
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)
    db.configure_database(f"sqlite:///{tmp_path / 'ui_hitl.db'}")

    graph = agentic_graph.build_agentic_graph(checkpointer=db.get_checkpointer(), hitl_enabled=True)
    monkeypatch.setattr(ui_server, "MULTI_AGENT", graph)

    with TestClient(ui_server.app) as client:
        assert client.post("/backend-api/conversation/missing/confirm", json={"approved": True}).status_code == 404

        conv_id = "ui-hitl-1"
        res1 = client.post(
            "/backend-api/f/conversation",
            json={"conversation_id": conv_id, "message": "Open a support ticket for broken keyboard"},
        )
        assert res1.status_code == 200
        assert '"interrupt"' in res1.text
        assert '"create_ticket"' in res1.text
        assert "data: [DONE]" in res1.text
        assert len(TICKETS) == 0

        # Assistant reply is not stored until approval resolves, and GET exposes pending_interrupt.
        got_paused = client.get(f"/backend-api/conversation/{conv_id}")
        assert got_paused.status_code == 200
        assert got_paused.json()["pending_interrupt"]["tool_name"] == "create_ticket"

        # New message while approval is pending must be rejected with 409.
        blocked = client.post(
            "/backend-api/f/conversation",
            json={"conversation_id": conv_id, "message": "Another message"},
        )
        assert blocked.status_code == 409

        with db.get_session() as session:
            msgs_before = session.scalars(
                select(db.ConversationMessageRow).where(db.ConversationMessageRow.conversation_id == conv_id)
            ).all()
            assert [m.role for m in msgs_before] == ["user"]

        res2 = client.post(
            f"/backend-api/conversation/{conv_id}/confirm",
            json={"approved": True},
        )
        assert res2.status_code == 200
        assert '"interrupt"' not in res2.text
        assert "data: [DONE]" in res2.text
        assert len(TICKETS) == 1

        # Stale/duplicate confirm after resolution must return 409.
        stale = client.post(f"/backend-api/conversation/{conv_id}/confirm", json={"approved": True})
        assert stale.status_code == 409

        with db.get_session() as session:
            msgs_after = session.scalars(
                select(db.ConversationMessageRow).where(db.ConversationMessageRow.conversation_id == conv_id)
            ).all()
            assert [m.role for m in msgs_after] == ["user", "assistant"]


def test_sequential_two_writes_in_one_turn_never_duplicate(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr(agents, "FAKE_LLM", True)

    def two_tickets_fake(state):
        last = state["messages"][-1]
        if isinstance(last, ToolMessage) and str(last.content).startswith("The assistant is now"):
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "create_ticket",
                                "args": {"ticket": {"content": "Issue A", "customer_name": "Dom", "customer_phone": "0901"}},
                                "id": "t_a",
                                "type": "tool_call",
                            },
                            {
                                "name": "create_ticket",
                                "args": {"ticket": {"content": "Issue B", "customer_name": "Dom", "customer_phone": "0901"}},
                                "id": "t_b",
                                "type": "tool_call",
                            },
                        ],
                    )
                ]
            }
        return {
            "messages": [
                AIMessage(
                    content="Done",
                    tool_calls=[{"name": "CompleteOrEscalate", "args": {"reason": "done"}, "id": "esc_2", "type": "tool_call"}],
                )
            ]
        }

    monkeypatch.setattr(agentic_graph, "fake_ticket_agent", two_tickets_fake)
    app = agentic_graph.build_agentic_graph(checkpointer=InMemorySaver(), hitl_enabled=True)

    res1 = agentic_graph.ask_multi_agent("Open two tickets", app=app, thread_id="seq-two-writes")
    assert res1["interrupted"] is True
    assert len(TICKETS) == 0

    res2 = agentic_graph.resume_multi_agent("y", app=app, thread_id="seq-two-writes")
    assert res2["interrupted"] is True
    assert len(TICKETS) == 0  # First write waits until second approval also completes.

    res3 = agentic_graph.resume_multi_agent("y", app=app, thread_id="seq-two-writes")
    assert res3["interrupted"] is False
    assert len(TICKETS) == 2  # Exactly 2 tickets, never 3!
