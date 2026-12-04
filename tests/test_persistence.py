"""Persistence tests: offline SQLite file reconnects + live Docker PostgreSQL suite."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from sqlalchemy import delete
from sqlalchemy.exc import SQLAlchemyError
from starlette.testclient import TestClient

import booking_tools
import config
import db
import ticket_tools
import ui_server
from agentic_graph import ask_multi_agent, build_agentic_graph
from booking_tools import book_room, track_booking
from ticket_tools import create_ticket, track_ticket, update_ticket


def test_tickets_persist_across_db_reconnect(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'tickets.db'}"
    db.configure_database(db_url)
    db.init_database()

    out = create_ticket.invoke({
        "ticket": {
            "content": "Laptop fan noisy",
            "customer_name": "Dom",
            "customer_phone": "0901",
            "email": "dom@fpt.com",
        }
    })
    tid = out.split()[1]
    assert "InProgress" in update_ticket.invoke({"update": {"ticket_id": tid, "status": "InProgress"}})

    db.close_database()
    db.configure_database(db_url)
    db.init_database()

    fetched = track_ticket.invoke({"track": {"ticket_id": tid}})
    assert f"Ticket {tid} [InProgress]" in fetched
    assert "Laptop fan noisy" in fetched


def test_bookings_persist_across_db_reconnect(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'bookings.db'}"
    db.configure_database(db_url)
    db.init_database()

    future_dt = (datetime.now() + timedelta(days=2)).isoformat(timespec="minutes")
    out = book_room.invoke({
        "booking": {
            "reason": "Architecture Review",
            "time": future_dt,
            "customer_name": "Dom",
            "customer_phone": "0901",
            "email": "dom@fpt.com",
        }
    })
    bid = out.split()[1]

    db.close_database()
    db.configure_database(db_url)
    db.init_database()

    fetched = track_booking.invoke({"track": {"booking_id": bid}})
    assert f"Booking {bid} [Scheduled]" in fetched
    assert "Architecture Review" in fetched


def test_tools_return_error_observation_when_db_fails(monkeypatch):
    def broken_session():
        raise SQLAlchemyError("simulated connection drop")

    monkeypatch.setattr(ticket_tools, "get_session", broken_session)
    monkeypatch.setattr(booking_tools, "get_session", broken_session)

    ticket_msg = create_ticket.invoke({
        "ticket": {"content": "VPN", "customer_name": "Dom", "customer_phone": "0901"}
    })
    assert ticket_msg.startswith("TOOL ERROR: database unavailable")

    future_dt = (datetime.now() + timedelta(days=2)).isoformat(timespec="minutes")
    booking_msg = book_room.invoke({
        "booking": {"reason": "Sync", "time": future_dt, "customer_name": "Dom", "customer_phone": "0901"}
    })
    assert booking_msg.startswith("TOOL ERROR: database unavailable")


def _cleanup_postgres_records(
    *,
    emails: list[str] | None = None,
    conv_ids: list[str] | None = None,
    ticket_ids: list[str] | None = None,
    booking_ids: list[str] | None = None,
    thread_ids: list[str] | None = None,
) -> None:
    with db.get_session() as session:
        if emails:
            session.execute(delete(db.SessionRow).where(db.SessionRow.email.in_(emails)))
            session.execute(delete(db.UserRow).where(db.UserRow.email.in_(emails)))
        if conv_ids:
            session.execute(delete(db.ConversationRow).where(db.ConversationRow.id.in_(conv_ids)))
        if ticket_ids:
            session.execute(delete(db.TicketRow).where(db.TicketRow.ticket_id.in_(ticket_ids)))
        if booking_ids:
            session.execute(delete(db.BookingRow).where(db.BookingRow.booking_id.in_(booking_ids)))
        session.commit()
    for tid in thread_ids or []:
        db.delete_thread_checkpoints(tid)


@pytest.mark.postgres
def test_postgres_full_state_survives_restart_and_subprocess(monkeypatch):
    if not config.FAKE_LLM:
        pytest.skip("FAKE_LLM=1 required for deterministic multi-agent graph turn")

    suffix = uuid.uuid4().hex[:8]
    thread_id = f"pg-conv-{suffix}"
    email = f"pg-user-{suffix}@fpt.com"
    ticket_ids: list[str] = []
    booking_ids: list[str] = []

    db.configure_database(config.DATABASE_URL)
    db.init_database()

    try:
        # 1. Persist a LangGraph multi-agent turn in PostgresSaver.
        app = build_agentic_graph(checkpointer=db.get_checkpointer())
        res = ask_multi_agent(
            "My laptop won't boot, I need help",
            app=app,
            thread_id=thread_id,
            user_id=email,
            email=email,
        )
        assert res["answer"]

        # 2. Persist a ticket and a room booking.
        t_out = create_ticket.invoke({
            "ticket": {
                "content": f"PG test ticket {suffix}",
                "customer_name": "PG User",
                "customer_phone": "0909",
                "email": email,
            }
        })
        tid = t_out.split()[1]
        ticket_ids.append(tid)

        future_dt = (datetime.now() + timedelta(days=3)).isoformat(timespec="minutes")
        b_out = book_room.invoke({
            "booking": {
                "reason": f"PG test room {suffix}",
                "time": future_dt,
                "customer_name": "PG User",
                "customer_phone": "0909",
                "email": email,
            }
        })
        bid = b_out.split()[1]
        booking_ids.append(bid)

        # 3. Persist Web UI user, session, and conversation/messages.
        monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)
        with TestClient(ui_server.app) as client:
            reg = client.post(
                "/backend-api/auth/register",
                json={"email": email, "password": "secret", "full_name": "PG User"},
            )
            assert reg.status_code == 200
            token = client.post(
                "/backend-api/auth/login",
                data={"username": email, "password": "secret"},
            ).json()["access_token"]

            sse = client.post(
                "/backend-api/f/conversation",
                json={"conversation_id": thread_id, "message": "Hello from Postgres"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert sse.status_code == 200
            assert "data: [DONE]" in sse.text

        # Close all in-process pools and verify from a brand-new Python subprocess.
        db.close_database()

        repo_root = Path(__file__).resolve().parents[1]
        verify_code = f"""
import db
import ui_server
from agentic_graph import build_agentic_graph
from booking_tools import track_booking
from ticket_tools import track_ticket
from starlette.testclient import TestClient

db.init_database()
app = build_agentic_graph(checkpointer=db.get_checkpointer())
cfg = {{"configurable": {{"thread_id": {thread_id!r}}}}}
state = app.get_state(cfg).values
assert state.get("conversation_id") == {thread_id!r}
assert len(state.get("messages") or []) >= 2

assert f"Ticket {tid} [Pending]" in track_ticket.invoke({{"track": {{"ticket_id": {tid!r}}}}})
assert f"Booking {bid} [Scheduled]" in track_booking.invoke({{"track": {{"booking_id": {bid!r}}}}})

ui_server.ensure_ingested = lambda: None
with TestClient(ui_server.app) as client:
    convs = client.get("/backend-api/conversations?limit=50").json()
    assert any(c["id"] == {thread_id!r} for c in convs)

    conv = client.get(f"/backend-api/conversation/{thread_id}").json()
    assert len(conv["messages"]) >= 2

    # Logged-in bearer token survives restart and resolves the registered user.
    uid, uemail = ui_server._resolve_session(
        type("Req", (), {{"headers": {{"authorization": f"Bearer {token}"}}}})()
    )
    assert uid == {email!r} and uemail == {email!r}

    # Deleting conversation removes DB rows AND LangGraph checkpoints.
    assert client.delete(f"/backend-api/conversation/{thread_id}").json() == {{"ok": True}}
    assert client.get(f"/backend-api/conversation/{thread_id}").status_code == 404

# TestClient lifespan closed the previous pool on exit; reconnect to verify deletion on disk.
fresh_app = build_agentic_graph(checkpointer=db.get_checkpointer())
assert fresh_app.get_state(cfg).values == {{}}
db.close_database()
print("SUBPROCESS_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", verify_code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "SUBPROCESS_OK" in proc.stdout
    finally:
        db.configure_database(config.DATABASE_URL)
        db.init_database()
        _cleanup_postgres_records(
            emails=[email],
            conv_ids=[thread_id],
            ticket_ids=ticket_ids,
            booking_ids=booking_ids,
            thread_ids=[thread_id],
        )


@pytest.mark.postgres
def test_postgres_concurrent_pool_access():
    if not config.FAKE_LLM:
        pytest.skip("FAKE_LLM=1 required for deterministic multi-agent graph turn")

    suffix = uuid.uuid4().hex[:8]
    thread_ids = [f"pg-conc-{suffix}-{i}" for i in range(4)]
    ticket_ids: list[str] = []

    db.configure_database(config.DATABASE_URL)
    db.init_database()
    app = build_agentic_graph(checkpointer=db.get_checkpointer())

    def worker(idx: int) -> str:
        tid_thread = thread_ids[idx]
        ask_multi_agent(
            f"My laptop screen flickers #{idx}",
            app=app,
            thread_id=tid_thread,
            user_id=f"conc-{idx}@fpt.com",
            email=f"conc-{idx}@fpt.com",
        )
        out = create_ticket.invoke({
            "ticket": {
                "content": f"Concurrent ticket {suffix}-{idx}",
                "customer_name": f"User {idx}",
                "customer_phone": "0901",
                "email": f"conc-{idx}@fpt.com",
            }
        })
        return out.split()[1]

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            ticket_ids = list(pool.map(worker, range(4)))
        assert len(set(ticket_ids)) == 4
        for idx, t_id in enumerate(ticket_ids):
            assert f"Ticket {t_id} [Pending]" in track_ticket.invoke({"track": {"ticket_id": t_id}})
            state = app.get_state({"configurable": {"thread_id": thread_ids[idx]}}).values
            assert state.get("conversation_id") == thread_ids[idx]
    finally:
        _cleanup_postgres_records(ticket_ids=ticket_ids, thread_ids=thread_ids)
