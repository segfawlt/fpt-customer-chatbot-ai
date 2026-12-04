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
