"""Bridge server connecting roadmap-docs/chat-platform to the live FAQ LangGraph agent."""

import asyncio
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from langgraph.checkpoint.memory import InMemorySaver
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agentic_graph import ask_multi_agent, build_agentic_graph
from config import PROJECT_ROOT, has_api_key
from faq_agent import ask_faq, build_faq_agent  # noqa: F401 - kept for backward compatibility
from rag.eval_runner import ensure_ingested

UI_DIR = PROJECT_ROOT.parent / "roadmap-docs" / "chat-platform"

# One stateful multi-agent graph shared by the local UI server; thread_id isolates conversations.
# Built lazily so `import ui_server` succeeds without OPENAI_API_KEY.
FAQ_AGENT = None
MULTI_AGENT = None


def get_faq_agent():
    global FAQ_AGENT
    if FAQ_AGENT is None:
        FAQ_AGENT = build_faq_agent(checkpointer=InMemorySaver())
    return FAQ_AGENT


def get_multi_agent():
    global MULTI_AGENT
    if MULTI_AGENT is None:
        MULTI_AGENT = build_agentic_graph(checkpointer=InMemorySaver())
    return MULTI_AGENT
CONVERSATIONS: dict[str, dict] = {}
USERS: dict[str, str] = {}
SESSIONS: dict[str, dict] = {}


def _default_name(email: str) -> str:
    local = (email.split("@")[0] if "@" in email else email).strip()
    return local.replace(".", " ").replace("_", " ").title() or "Employee"


def _resolve_session(request: Request) -> tuple[str, str]:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        session = SESSIONS.get(token)
        if session:
            return session["user_id"], session["email"]
    return "u-42", "employee@fpt.com"


async def _ask_with_retry(
    message: str,
    thread_id: str,
    user_id: str = "u-42",
    email: str = "employee@fpt.com",
) -> str:
    """Run ask_multi_agent in a worker thread with one backoff retry on transient 429 limits."""
    for attempt in range(2):
        try:
            res = await asyncio.to_thread(
                ask_multi_agent,
                message,
                app=get_multi_agent(),
                thread_id=thread_id,
                user_id=user_id,
                email=email,
            )
            return res["answer"] or "No answer was generated."
        except Exception as exc:  # noqa: BLE001 - surface error cleanly in UI
            err_text = f"{type(exc).__name__}: {exc}"
            if attempt == 0 and ("429" in err_text or "ratelimit" in err_text.lower()):
                await asyncio.sleep(2.0)
                continue
            return f"Could not generate an answer ({err_text}). Please try again."
    return "Could not generate an answer. Please try again."


async def _json_body(request: Request) -> dict | None:
    """Parsed JSON object from the request body; None when malformed or not an object."""
    try:
        payload = await request.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


async def login(request: Request) -> JSONResponse:
    form = await request.form()
    email = str(form.get("username", "")).strip()
    password = str(form.get("password", ""))
    if not email or not password:
        return JSONResponse({"detail": "Email and password are required."}, status_code=400)

    full_name = USERS.get(email) or _default_name(email)
    token = f"fpt-dev-{uuid.uuid4().hex[:12]}"
    SESSIONS[token] = {"email": email, "user_id": email, "full_name": full_name}
    return JSONResponse({
        "access_token": token,
        "token_type": "bearer",
        "full_name": full_name,
    })


async def register(request: Request) -> JSONResponse:
    payload = await _json_body(request)
    if payload is None:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    email = str(payload.get("email", "")).strip()
    password = str(payload.get("password", ""))
    full_name = str(payload.get("full_name", "")).strip() or _default_name(email)
    if not email or not password:
        return JSONResponse({"detail": "Email and password are required."}, status_code=400)

    USERS[email] = full_name
    return JSONResponse({"email": email, "full_name": full_name})


async def list_conversations(request: Request) -> JSONResponse:
    try:
        skip = max(0, int(request.query_params.get("skip", 0)))
        limit = max(1, int(request.query_params.get("limit", 20)))
    except ValueError:
        return JSONResponse({"detail": "skip and limit must be integers."}, status_code=400)
    ordered = sorted(
        CONVERSATIONS.values(),
        key=lambda c: c["created_at"],
        reverse=True,
    )
    items = [
        {"id": c["id"], "title": c["title"], "created_at": c["created_at"]}
        for c in ordered[skip : skip + limit]
    ]
    return JSONResponse(items)


async def get_conversation(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]
    conv = CONVERSATIONS.get(conv_id)
    if conv is None:
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)
    return JSONResponse(conv)


async def delete_conversation(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]
    CONVERSATIONS.pop(conv_id, None)
    return JSONResponse({"ok": True})


async def chat_stream(request: Request) -> StreamingResponse | JSONResponse:
    payload = await _json_body(request)
    if payload is None:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    message = str(payload.get("message", "")).strip()
    if not message:
        return JSONResponse({"detail": "Message cannot be empty."}, status_code=400)

    conv_id = payload.get("conversation_id") or uuid.uuid4().hex[:12]
    if conv_id not in CONVERSATIONS:
        title = message[:36] + ("…" if len(message) > 36 else "")
        CONVERSATIONS[conv_id] = {
            "id": conv_id,
            "title": title,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "messages": [],
        }

    CONVERSATIONS[conv_id]["messages"].append({
        "role": "user",
        "content": message,
        "ts": int(time.time() * 1000),
    })

    user_id, user_email = _resolve_session(request)

    async def event_stream():
        yield f"data: {json.dumps({'conversation_id': conv_id, 'content': ''})}\n\n"
        answer = await _ask_with_retry(message, conv_id, user_id=user_id, email=user_email)
        CONVERSATIONS[conv_id]["messages"].append({
            "role": "assistant",
            "content": answer,
            "ts": int(time.time() * 1000),
        })

        tokens = re.findall(r"\S+\s*", answer) or [answer]
        for i in range(0, len(tokens), 3):
            piece = "".join(tokens[i : i + 3])
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': piece})}\n\n"
            await asyncio.sleep(0.012)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@asynccontextmanager
async def lifespan(_app: Starlette):
    await asyncio.to_thread(ensure_ingested)
    yield


class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


def create_app() -> Starlette:
    if not UI_DIR.exists():
        raise FileNotFoundError(f"chat-platform UI directory not found: {UI_DIR}")
    routes = [
        Route("/backend-api/auth/login", login, methods=["POST"]),
        Route("/backend-api/auth/register", register, methods=["POST"]),
        Route("/backend-api/conversations", list_conversations, methods=["GET"]),
        Route("/backend-api/conversation/{conv_id}", get_conversation, methods=["GET"]),
        Route("/backend-api/conversation/{conv_id}", delete_conversation, methods=["DELETE"]),
        Route("/backend-api/f/conversation", chat_stream, methods=["POST"]),
        Mount("/", _NoCacheStaticFiles(directory=str(UI_DIR), html=True), name="ui"),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


app = create_app()


def run_ui_server(host: str = "127.0.0.1", port: int = 4180) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    if not has_api_key():
        raise SystemExit("No OPENAI_API_KEY found. Copy env.example to .env, set it, rerun.")
    print(f"FPT Multi-Agent AI Assistant UI running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    run_ui_server()
