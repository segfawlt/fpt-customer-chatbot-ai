"""Bridge server connecting roadmap-docs/chat-platform to the live FAQ LangGraph agent."""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from sqlalchemy import delete, select
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agentic_graph import ask_multi_agent, build_agentic_graph, resume_multi_agent
from compaction import get_thread_context_status, manual_compact_thread
from config import AGENT_MAX_CONCURRENCY, MULTI_AGENT_MODE, PROJECT_ROOT, has_api_key
from harness_graph import ask_harness, build_harness_graph, resume_harness
from hitl import extract_pending_interrupts
from db import (
    ConversationMessageRow,
    ConversationRow,
    SessionRow,
    UserRow,
    close_database,
    delete_thread_checkpoints,
    get_checkpointer,
    get_session,
    init_database,
)
from faq_agent import ask_faq, build_faq_agent  # noqa: F401 - kept for backward compatibility
from memory_store import VALID_NAMESPACES, get_memory_store
from observability import summarize_traces
from rag.eval_runner import ensure_ingested
from rag.response_cache import get_response_cache

UI_DIR = PROJECT_ROOT.parent / "roadmap-docs" / "chat-platform"

# One stateful multi-agent graph shared by the local UI server; thread_id isolates conversations.
# Built lazily so `import ui_server` succeeds without OPENAI_API_KEY.
FAQ_AGENT = None
MULTI_AGENT = None
HARNESS_AGENT = None


def get_faq_agent():
    global FAQ_AGENT
    if FAQ_AGENT is None:
        FAQ_AGENT = build_faq_agent(checkpointer=get_checkpointer())
    return FAQ_AGENT


def get_multi_agent():
    global MULTI_AGENT
    if MULTI_AGENT is None:
        MULTI_AGENT = build_agentic_graph(checkpointer=get_checkpointer())
    return MULTI_AGENT


def get_harness_agent():
    global HARNESS_AGENT
    if HARNESS_AGENT is None:
        HARNESS_AGENT = build_harness_graph(checkpointer=get_checkpointer())
    return HARNESS_AGENT


def get_multi_agent_mode() -> str:
    return os.getenv("MULTI_AGENT_MODE", MULTI_AGENT_MODE).strip().lower()


def _get_active_graph():
    return get_harness_agent() if get_multi_agent_mode() == "harness" else get_multi_agent()


def _safe_context_status(conv_id: str) -> dict | None:
    graph = HARNESS_AGENT if get_multi_agent_mode() == "harness" else MULTI_AGENT
    if graph is None or not hasattr(graph, "get_state"):
        return None
    try:
        return get_thread_context_status(graph, conv_id)
    except Exception:  # noqa: BLE001 - keep SSE stream resilient in tests/offline stubs
        return None


def _default_name(email: str) -> str:
    local = (email.split("@")[0] if "@" in email else email).strip()
    return local.replace(".", " ").replace("_", " ").title() or "Employee"


def _resolve_session(request: Request) -> tuple[str, str]:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            with get_session() as db:
                session = db.get(SessionRow, token)
                if session is not None:
                    return session.user_id, session.email
    return "u-42", "employee@fpt.com"


async def _run_graph_with_retry(fn, error_prefix: str) -> dict:
    """Run an ask or resume function in a worker thread with one 2s backoff retry on 429."""
    for attempt in range(2):
        try:
            res = await asyncio.to_thread(fn)
            return {
                "answer": res.get("answer") or "No answer was generated.",
                "interrupted": bool(res.get("interrupted")),
                "pending_approvals": list(res.get("pending_approvals") or []),
            }
        except Exception as exc:  # noqa: BLE001 - surface error cleanly in UI
            err_text = f"{type(exc).__name__}: {exc}"
            if attempt == 0 and ("429" in err_text or "ratelimit" in err_text.lower()):
                await asyncio.sleep(2.0)
                continue
            return {
                "answer": f"{error_prefix} ({err_text}). Please try again.",
                "interrupted": False,
                "pending_approvals": [],
            }
    return {
        "answer": f"{error_prefix}. Please try again.",
        "interrupted": False,
        "pending_approvals": [],
    }


async def _ask_with_retry(
    message: str,
    thread_id: str,
    user_id: str = "u-42",
    email: str = "employee@fpt.com",
    on_event=None,
) -> dict:
    """Run the configured multi-agent graph with one backoff retry on 429 limits."""
    use_harness = get_multi_agent_mode() == "harness"
    if use_harness:
        return await _run_graph_with_retry(
            lambda: ask_harness(
                message,
                app=get_harness_agent(),
                thread_id=thread_id,
                user_id=user_id,
                email=email,
                max_concurrency=AGENT_MAX_CONCURRENCY,
                on_event=on_event,
            ),
            "Could not generate an answer",
        )
    return await _run_graph_with_retry(
        lambda: ask_multi_agent(
            message,
            app=get_multi_agent(),
            thread_id=thread_id,
            user_id=user_id,
            email=email,
            on_event=on_event,
        ),
        "Could not generate an answer",
    )


async def _resume_with_retry(decision, thread_id: str, on_event=None) -> dict:
    """Resume an interrupted multi-agent thread with one backoff retry on 429 limits."""
    use_harness = get_multi_agent_mode() == "harness"
    if use_harness:
        return await _run_graph_with_retry(
            lambda: resume_harness(
                decision,
                app=get_harness_agent(),
                thread_id=thread_id,
                max_concurrency=AGENT_MAX_CONCURRENCY,
                on_event=on_event,
            ),
            "Could not resume action",
        )
    return await _run_graph_with_retry(
        lambda: resume_multi_agent(
            decision,
            app=get_multi_agent(),
            thread_id=thread_id,
            on_event=on_event,
        ),
        "Could not resume action",
    )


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

    def _create_session() -> tuple[str, str]:
        token = f"fpt-dev-{uuid.uuid4().hex[:12]}"
        with get_session() as db:
            user = db.get(UserRow, email)
            full_name = user.full_name if user is not None else _default_name(email)
            db.add(SessionRow(
                token=token,
                user_id=email,
                email=email,
                full_name=full_name,
                created_at=datetime.now(timezone.utc).isoformat(),
            ))
            db.commit()
        return token, full_name

    token, full_name = await asyncio.to_thread(_create_session)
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

    def _upsert_user() -> None:
        with get_session() as db:
            user = db.get(UserRow, email)
            if user is None:
                db.add(UserRow(
                    email=email,
                    full_name=full_name,
                    created_at=datetime.now(timezone.utc).isoformat(),
                ))
            else:
                user.full_name = full_name
            db.commit()

    await asyncio.to_thread(_upsert_user)
    return JSONResponse({"email": email, "full_name": full_name})


async def list_conversations(request: Request) -> JSONResponse:
    try:
        skip = max(0, int(request.query_params.get("skip", 0)))
        limit = max(1, int(request.query_params.get("limit", 20)))
    except ValueError:
        return JSONResponse({"detail": "skip and limit must be integers."}, status_code=400)

    def _fetch() -> list[dict]:
        with get_session() as db:
            rows = db.scalars(
                select(ConversationRow)
                .order_by(ConversationRow.created_at.desc())
                .offset(skip)
                .limit(limit)
            ).all()
            return [{"id": r.id, "title": r.title, "created_at": r.created_at} for r in rows]

    items = await asyncio.to_thread(_fetch)
    return JSONResponse(items)


def _pending_interrupt_for_thread(conv_id: str) -> list[dict]:
    graph = HARNESS_AGENT if get_multi_agent_mode() == "harness" else MULTI_AGENT
    if graph is None:
        return []
    return extract_pending_interrupts(graph, {"configurable": {"thread_id": conv_id}})


async def get_conversation(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]

    def _fetch() -> dict | None:
        with get_session() as db:
            conv = db.get(ConversationRow, conv_id)
            if conv is None:
                return None
            msgs = db.scalars(
                select(ConversationMessageRow)
                .where(ConversationMessageRow.conversation_id == conv_id)
                .order_by(ConversationMessageRow.id.asc())
            ).all()
            pending = _pending_interrupt_for_thread(conv_id)
            return {
                "id": conv.id,
                "title": conv.title,
                "created_at": conv.created_at,
                "messages": [{"role": m.role, "content": m.content, "ts": m.ts} for m in msgs],
                "pending_interrupt": pending[0] if pending else None,
            }

    conv = await asyncio.to_thread(_fetch)
    if conv is None:
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)
    return JSONResponse(conv)


async def delete_conversation(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]

    def _delete() -> None:
        with get_session() as db:
            db.execute(delete(ConversationRow).where(ConversationRow.id == conv_id))
            db.commit()
        delete_thread_checkpoints(conv_id)

    await asyncio.to_thread(_delete)
    return JSONResponse({"ok": True})


def _thread_exists(conv_id: str) -> bool:
    with get_session() as db:
        if db.get(ConversationRow, conv_id) is not None:
            return True
    graph = HARNESS_AGENT if get_multi_agent_mode() == "harness" else MULTI_AGENT
    if graph is not None and hasattr(graph, "get_state"):
        try:
            vals = graph.get_state({"configurable": {"thread_id": conv_id}}).values or {}
            if vals.get("messages") or vals.get("conversation_id"):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


async def get_conversation_context(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]

    def _fetch() -> dict | None:
        if not _thread_exists(conv_id):
            return None
        return get_thread_context_status(_get_active_graph(), conv_id)

    status = await asyncio.to_thread(_fetch)
    if status is None:
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)
    return JSONResponse(status)


async def compact_conversation(request: Request) -> JSONResponse:
    conv_id = request.path_params["conv_id"]

    def _compact() -> dict | None:
        if not _thread_exists(conv_id):
            return None
        return manual_compact_thread(_get_active_graph(), conv_id)

    result = await asyncio.to_thread(_compact)
    if result is None:
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)
    return JSONResponse(result)


def _save_user_message(conv_id: str, message: str, user_email: str) -> None:
    with get_session() as db:
        conv = db.get(ConversationRow, conv_id)
        if conv is None:
            title = message[:36] + ("…" if len(message) > 36 else "")
            db.add(ConversationRow(
                id=conv_id,
                title=title,
                user_email=user_email,
                created_at=datetime.now(timezone.utc).isoformat(),
            ))
            db.flush()
        db.add(ConversationMessageRow(
            conversation_id=conv_id,
            role="user",
            content=message,
            ts=int(time.time() * 1000),
        ))
        db.commit()


def _save_assistant_message(conv_id: str, answer: str) -> None:
    with get_session() as db:
        if db.get(ConversationRow, conv_id) is None:
            db.add(ConversationRow(
                id=conv_id,
                title=conv_id[:36],
                user_email="employee@fpt.com",
                created_at=datetime.now(timezone.utc).isoformat(),
            ))
            db.flush()
        db.add(ConversationMessageRow(
            conversation_id=conv_id,
            role="assistant",
            content=answer,
            ts=int(time.time() * 1000),
        ))
        db.commit()


def _sse_response(generator) -> StreamingResponse:
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _stream_graph_turn(conv_id: str, runner) -> StreamingResponse:
    """Stream an ask or resume graph turn as SSE frames (live trace, interrupt, or text tokens)."""
    async def event_stream():
        yield f"data: {json.dumps({'conversation_id': conv_id, 'content': ''})}\n\n"
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def push_event(ev: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ("trace", ev))

        async def run_task() -> dict:
            try:
                return await runner(push_event)
            finally:
                queue.put_nowait(("done", None))

        task = asyncio.create_task(run_task())
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "done":
                    break
                if kind == "trace":
                    yield f"data: {json.dumps({'conversation_id': conv_id, 'trace': payload})}\n\n"
            res = await task
        finally:
            if not task.done():
                task.cancel()
        if res.get("interrupted"):
            intr = (res.get("pending_approvals") or [{}])[0]
            yield f"data: {json.dumps({'conversation_id': conv_id, 'interrupt': intr})}\n\n"
            yield "data: [DONE]\n\n"
            return

        answer = res["answer"]
        await asyncio.to_thread(_save_assistant_message, conv_id, answer)

        tokens = re.findall(r"\S+\s*", answer) or [answer]
        for i in range(0, len(tokens), 3):
            piece = "".join(tokens[i : i + 3])
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': piece})}\n\n"
            await asyncio.sleep(0.012)
        ctx = await asyncio.to_thread(_safe_context_status, conv_id)
        if ctx is not None:
            yield f"data: {json.dumps({'conversation_id': conv_id, 'context': ctx})}\n\n"
        yield "data: [DONE]\n\n"

    return _sse_response(event_stream())


async def chat_stream(request: Request) -> StreamingResponse | JSONResponse:
    payload = await _json_body(request)
    if payload is None:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    message = str(payload.get("message", "")).strip()
    if not message:
        return JSONResponse({"detail": "Message cannot be empty."}, status_code=400)

    conv_id = payload.get("conversation_id")
    if message.lower() in ("/memory", "/memory forget"):
        user_id, _ = await asyncio.to_thread(_resolve_session, request)

        async def memory_stream():
            store = get_memory_store()
            if message.lower() == "/memory forget":
                removed = await asyncio.to_thread(store.forget_user_memories, user_id)
                summary_text = f"Forgot {removed} saved cross-thread memories for {user_id}."
            else:
                items = await asyncio.to_thread(store.list_memories, user_id)
                if not items:
                    summary_text = "No cross-thread memories saved yet."
                else:
                    lines = [f"Saved memories ({len(items)}):"]
                    lines.extend(f"- [{m['namespace']}] {m['content']}" for m in items)
                    summary_text = "\n".join(lines)
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': summary_text})}\n\n"
            yield "data: [DONE]\n\n"

        return _sse_response(memory_stream())

    if message.lower() == "/traces":
        async def traces_stream():
            st = await asyncio.to_thread(summarize_traces)
            summary_text = (
                f"Traces: count={st['trace_count']}, avg_latency={st['avg_latency_ms']:.1f}ms, "
                f"p95={st['p95_latency_ms']:.1f}ms, tokens={st['total_tokens']}, "
                f"error_rate={st['error_rate']:.1%}."
            )
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': summary_text})}\n\n"
            yield "data: [DONE]\n\n"

        return _sse_response(traces_stream())

    if message.lower() in ("/cache", "/cache clear"):
        async def cache_stream():
            cache = get_response_cache()
            if message.lower() == "/cache clear":
                removed = await asyncio.to_thread(cache.clear)
                summary_text = f"Cleared semantic response cache ({removed} entries removed)."
            else:
                st = await asyncio.to_thread(cache.stats)
                summary_text = (
                    f"Response cache: enabled={st['enabled']}, entries={st['entries']}, "
                    f"hits={st['hits']}, misses={st['misses']}, hit_rate={st['hit_rate']:.1%}, "
                    f"threshold={st['threshold']}."
                )
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': summary_text})}\n\n"
            yield "data: [DONE]\n\n"

        return _sse_response(cache_stream())

    if message.lower() == "/compact":
        if not conv_id:
            async def no_conv_stream():
                msg_text = "Start a conversation first before running `/compact`."
                yield f"data: {json.dumps({'conversation_id': None, 'content': msg_text})}\n\n"
                yield "data: [DONE]\n\n"

            return _sse_response(no_conv_stream())

        async def compact_stream():
            res = await asyncio.to_thread(manual_compact_thread, _get_active_graph(), conv_id)
            if res["compacted"]:
                summary_text = (
                    f"Compacted {res['removed_count']} older messages "
                    f"({res['tokens_before']:,} -> {res['tokens_after']:,} tokens)."
                )
            else:
                summary_text = f"Skipped compaction ({res['reason']})."
            yield f"data: {json.dumps({'conversation_id': conv_id, 'content': summary_text, 'context': res['context']})}\n\n"
            yield "data: [DONE]\n\n"

        return _sse_response(compact_stream())

    if conv_id and await asyncio.to_thread(_pending_interrupt_for_thread, conv_id):
        return JSONResponse(
            {"detail": "Pending approval must be resolved before sending a new message."},
            status_code=409,
        )

    conv_id = conv_id or uuid.uuid4().hex[:12]
    user_id, user_email = await asyncio.to_thread(_resolve_session, request)
    await asyncio.to_thread(_save_user_message, conv_id, message, user_email)
    return _stream_graph_turn(
        conv_id,
        lambda on_event: _ask_with_retry(message, conv_id, user_id=user_id, email=user_email, on_event=on_event),
    )


async def confirm_conversation_action(request: Request) -> StreamingResponse | JSONResponse:
    conv_id = request.path_params["conv_id"]
    payload = await _json_body(request)
    if payload is None:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    if not await asyncio.to_thread(_thread_exists, conv_id):
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)
    if not await asyncio.to_thread(_pending_interrupt_for_thread, conv_id):
        return JSONResponse({"detail": "No pending approval for this conversation."}, status_code=409)

    if "decision" in payload:
        decision = payload["decision"]
    else:
        decision = {
            "approved": bool(payload.get("approved")),
            "reason": str(payload.get("reason") or "").strip(),
        }

    return _stream_graph_turn(
        conv_id,
        lambda on_event: _resume_with_retry(decision, conv_id, on_event=on_event),
    )


async def cache_stats(_request: Request) -> JSONResponse:
    stats = await asyncio.to_thread(get_response_cache().stats)
    return JSONResponse(stats)


async def cache_clear(_request: Request) -> JSONResponse:
    removed = await asyncio.to_thread(get_response_cache().clear)
    return JSONResponse({"ok": True, "removed": removed})


async def traces_summary(_request: Request) -> JSONResponse:
    summary = await asyncio.to_thread(summarize_traces)
    return JSONResponse(summary)


async def list_memories(request: Request) -> JSONResponse:
    user_id, _ = await asyncio.to_thread(_resolve_session, request)
    items = await asyncio.to_thread(get_memory_store().list_memories, user_id)
    return JSONResponse({"user_id": user_id, "memories": items})


async def add_memory(request: Request) -> JSONResponse:
    payload = await _json_body(request)
    if payload is None:
        return JSONResponse({"detail": "Invalid JSON body."}, status_code=400)
    content = str(payload.get("content", "")).strip()
    namespace = str(payload.get("namespace", "preference")).strip().lower()
    if not content:
        return JSONResponse({"detail": "Memory content is required."}, status_code=400)
    if namespace not in VALID_NAMESPACES:
        return JSONResponse({"detail": f"Invalid namespace (use {', '.join(VALID_NAMESPACES)})."}, status_code=400)

    user_id, _ = await asyncio.to_thread(_resolve_session, request)
    saved = await asyncio.to_thread(get_memory_store().save_memory, user_id, content, namespace)
    if saved is None:
        return JSONResponse({"detail": "Memory rejected by safety or secret guardrails."}, status_code=400)
    return JSONResponse(saved)


async def delete_single_memory(request: Request) -> JSONResponse:
    memory_id = request.path_params["memory_id"]
    user_id, _ = await asyncio.to_thread(_resolve_session, request)
    deleted = await asyncio.to_thread(get_memory_store().delete_memory, user_id, memory_id)
    if not deleted:
        return JSONResponse({"detail": "Memory not found."}, status_code=404)
    return JSONResponse({"ok": True})


async def forget_memories(request: Request) -> JSONResponse:
    user_id, _ = await asyncio.to_thread(_resolve_session, request)
    removed = await asyncio.to_thread(get_memory_store().forget_user_memories, user_id)
    return JSONResponse({"ok": True, "removed": removed})


@asynccontextmanager
async def lifespan(_app: Starlette):
    global FAQ_AGENT, MULTI_AGENT, HARNESS_AGENT
    await asyncio.to_thread(init_database)
    await asyncio.to_thread(ensure_ingested)
    try:
        yield
    finally:
        FAQ_AGENT = None
        MULTI_AGENT = None
        HARNESS_AGENT = None
        await asyncio.to_thread(close_database)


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
        Route("/backend-api/conversation/{conv_id}/context", get_conversation_context, methods=["GET"]),
        Route("/backend-api/conversation/{conv_id}/compact", compact_conversation, methods=["POST"]),
        Route("/backend-api/conversation/{conv_id}/confirm", confirm_conversation_action, methods=["POST"]),
        Route("/backend-api/cache/stats", cache_stats, methods=["GET"]),
        Route("/backend-api/cache/clear", cache_clear, methods=["POST"]),
        Route("/backend-api/traces/summary", traces_summary, methods=["GET"]),
        Route("/backend-api/memories", list_memories, methods=["GET"]),
        Route("/backend-api/memories", add_memory, methods=["POST"]),
        Route("/backend-api/memories", forget_memories, methods=["DELETE"]),
        Route("/backend-api/memories/{memory_id}", delete_single_memory, methods=["DELETE"]),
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
