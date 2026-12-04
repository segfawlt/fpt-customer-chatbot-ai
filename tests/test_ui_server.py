"""Offline deterministic tests for ui_server endpoints (no OpenAI key needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from starlette.testclient import TestClient

import db
import ui_server


@pytest.fixture()
def client(monkeypatch, tmp_path):
    """HTTP-only client backed by an isolated SQLite DB; graph and ingestion are stubbed."""
    db.configure_database(f"sqlite:///{tmp_path / 'ui_test.db'}")
    monkeypatch.setattr(ui_server, "MULTI_AGENT", object())
    monkeypatch.setattr(
        ui_server,
        "ask_multi_agent",
        lambda message, app=None, thread_id="", **_kwargs: {"answer": f"(offline) echo: {message}"},
    )
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)
    with TestClient(ui_server.app) as test_client:
        yield test_client


def test_register_and_login_flow(client):
    res = client.post(
        "/backend-api/auth/register",
        json={"email": "an@fpt.com", "password": "secret", "full_name": "An Nguyen"},
    )
    assert res.status_code == 200
    assert res.json() == {"email": "an@fpt.com", "full_name": "An Nguyen"}

    res = client.post(
        "/backend-api/auth/login", data={"username": "an@fpt.com", "password": "secret"}
    )
    assert res.status_code == 200
    body = res.json()
    assert body["access_token"].startswith("fpt-dev-")
    assert body["full_name"] == "An Nguyen"


def test_auth_rejects_missing_credentials(client):
    assert client.post(
        "/backend-api/auth/register", json={"email": "", "password": ""}
    ).status_code == 400
    assert client.post("/backend-api/auth/login", data={}).status_code == 400


def test_auth_rejects_malformed_json(client):
    res = client.post(
        "/backend-api/auth/register",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 400
    assert "detail" in res.json()


def test_list_conversations_rejects_bad_skip_limit(client):
    assert client.get("/backend-api/conversations?skip=abc").status_code == 400
    assert client.get("/backend-api/conversations?limit=nope").status_code == 400


def test_chat_stream_rejects_malformed_json(client):
    res = client.post(
        "/backend-api/f/conversation",
        content=b"{oops",
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 400


def test_get_conversation_404(client):
    assert client.get("/backend-api/conversation/missing-id").status_code == 404


def test_conversation_crud_and_sse_done(client):
    assert client.get("/backend-api/conversations").json() == []

    res = client.post(
        "/backend-api/f/conversation", json={"message": "What is the WFH policy?"}
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in res.text

    convs = client.get("/backend-api/conversations").json()
    assert len(convs) == 1
    conv_id = convs[0]["id"]

    got = client.get(f"/backend-api/conversation/{conv_id}")
    assert got.status_code == 200
    messages = got.json()["messages"]
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert "(offline) echo: What is the WFH policy?" in messages[1]["content"]

    assert client.delete(f"/backend-api/conversation/{conv_id}").json() == {"ok": True}
    assert client.get(f"/backend-api/conversation/{conv_id}").status_code == 404


def test_chat_stream_passes_logged_in_user_email_via_bearer_token(client, monkeypatch):
    captured = {}

    def capture_ask(message, app=None, thread_id="", **kwargs):
        captured.update({"message": message, "thread_id": thread_id, **kwargs})
        return {"answer": f"(offline) echo: {message}"}

    monkeypatch.setattr(ui_server, "ask_multi_agent", capture_ask)
    login_res = client.post(
        "/backend-api/auth/login", data={"username": "an@fpt.com", "password": "secret"}
    )
    token = login_res.json()["access_token"]

    res = client.post(
        "/backend-api/f/conversation",
        json={"message": "Book a room"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert res.status_code == 200
    assert captured["email"] == "an@fpt.com"
    assert captured["user_id"] == "an@fpt.com"


def test_ui_state_persists_across_server_restart(tmp_path, monkeypatch):
    db_url = f"sqlite:///{tmp_path / 'ui_restart.db'}"
    captured = {}

    def capture_ask(message, app=None, thread_id="", **kwargs):
        captured.update({"message": message, "thread_id": thread_id, **kwargs})
        return {"answer": f"(offline) echo: {message}"}

    monkeypatch.setattr(ui_server, "ask_multi_agent", capture_ask)
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)

    db.configure_database(db_url)
    monkeypatch.setattr(ui_server, "MULTI_AGENT", object())
    with TestClient(ui_server.app) as first_client:
        reg = first_client.post(
            "/backend-api/auth/register",
            json={"email": "minh@fpt.com", "password": "secret", "full_name": "Minh Le"},
        )
        assert reg.status_code == 200
        token = first_client.post(
            "/backend-api/auth/login",
            data={"username": "minh@fpt.com", "password": "secret"},
        ).json()["access_token"]

        stream = first_client.post(
            "/backend-api/f/conversation",
            json={"message": "First turn before restart"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert stream.status_code == 200
        conv_id = first_client.get("/backend-api/conversations").json()[0]["id"]

    # Simulate a fresh server process reconnecting to the same database file.
    db.configure_database(db_url)
    monkeypatch.setattr(ui_server, "MULTI_AGENT", object())
    with TestClient(ui_server.app) as second_client:
        convs = second_client.get("/backend-api/conversations").json()
        assert [c["id"] for c in convs] == [conv_id]

        conv = second_client.get(f"/backend-api/conversation/{conv_id}").json()
        assert len(conv["messages"]) == 2
        assert conv["messages"][0]["content"] == "First turn before restart"

        captured.clear()
        res = second_client.post(
            "/backend-api/f/conversation",
            json={"conversation_id": conv_id, "message": "Second turn after restart"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert res.status_code == 200
        assert captured["email"] == "minh@fpt.com"
        assert captured["user_id"] == "minh@fpt.com"

        conv_after = second_client.get(f"/backend-api/conversation/{conv_id}").json()
        assert len(conv_after["messages"]) == 4

        assert second_client.delete(f"/backend-api/conversation/{conv_id}").json() == {"ok": True}
        assert second_client.get(f"/backend-api/conversation/{conv_id}").status_code == 404


def test_context_and_manual_compact_endpoints_preserve_sql_transcript(monkeypatch, tmp_path):
    import config as cfg
    from agentic_graph import ask_multi_agent as real_ask_multi_agent, build_agentic_graph

    monkeypatch.setattr(cfg, "FAKE_LLM", True)
    monkeypatch.setattr("agents.FAKE_LLM", True)
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "100000")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "1")
    db.configure_database(f"sqlite:///{tmp_path / 'ui_compact.db'}")
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)

    graph = build_agentic_graph(checkpointer=db.get_checkpointer())
    monkeypatch.setattr(ui_server, "MULTI_AGENT", graph)
    monkeypatch.setattr(ui_server, "ask_multi_agent", real_ask_multi_agent)

    with TestClient(ui_server.app) as c:
        assert c.get("/backend-api/conversation/missing/context").status_code == 404
        assert c.post("/backend-api/conversation/missing/compact").status_code == 404

        conv_id = "ui-compact-thread"
        for q in (
            "Hello there, I am Dom.",
            "My laptop screen flickers, I need help",
            "What is the WFH policy?",
        ):
            res = c.post(
                "/backend-api/f/conversation",
                json={"conversation_id": conv_id, "message": q},
            )
            assert res.status_code == 200
            assert "data: [DONE]" in res.text

        ctx_before = c.get(f"/backend-api/conversation/{conv_id}/context")
        assert ctx_before.status_code == 200
        assert ctx_before.json()["turn_count"] == 3
        assert ctx_before.json()["has_summary"] is False

        comp_res = c.post(f"/backend-api/conversation/{conv_id}/compact")
        assert comp_res.status_code == 200
        body = comp_res.json()
        assert body["compacted"] is True
        assert body["removed_count"] > 0
        assert body["context"]["has_summary"] is True
        assert body["context"]["turn_count"] == 1

        # Web UI SQL transcript must remain completely unpruned for the user.
        transcript = c.get(f"/backend-api/conversation/{conv_id}").json()["messages"]
        assert len(transcript) == 6

        # Sending /compact via chat stream compacts without adding a SQL user turn.
        slash_res = c.post(
            "/backend-api/f/conversation",
            json={"conversation_id": conv_id, "message": "/compact"},
        )
        assert slash_res.status_code == 200
        assert "data: [DONE]" in slash_res.text
        transcript_after = c.get(f"/backend-api/conversation/{conv_id}").json()["messages"]
        assert len(transcript_after) == 6
