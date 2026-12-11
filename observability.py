"""LLMOps structured tracing (local JSONL + optional LangFuse / LangSmith hooks).

Instruments every LangGraph / LangChain turn via standard CallbackHandler hooks:
  - Captures per-LLM-call latency, token usage, model name, and errors.
  - Captures per-tool-call latency, tool name, and errors.
  - Persists trace summaries to `storage/traces.jsonl` (zero external accounts required).
  - Automatically attaches LangFuse `CallbackHandler` when `LANGFUSE_PUBLIC_KEY` and
    `LANGFUSE_SECRET_KEY` are configured and the `langfuse` SDK is installed.
"""

import inspect
import json
import logging
import math
import os
import random
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.errors import GraphInterrupt

import config
from rag.guardrails import check_output_guardrail

logger = logging.getLogger(__name__)
_FILE_LOCK = threading.Lock()


def _extract_usage(response: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from LLMResult."""
    llm_output = getattr(response, "llm_output", None) or {}
    usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
    prompt_t = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    comp_t = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_t = int(usage.get("total_tokens") or (prompt_t + comp_t))
    if total_t > 0:
        return prompt_t, comp_t, total_t

    for gen_list in getattr(response, "generations", None) or ():
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            meta = getattr(msg, "usage_metadata", None) or {}
            if meta:
                p = int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
                c = int(meta.get("output_tokens") or meta.get("completion_tokens") or 0)
                t = int(meta.get("total_tokens") or (p + c))
                prompt_t += p
                comp_t += c
                total_t += t
    return prompt_t, comp_t, total_t


class LocalTraceCallbackHandler(BaseCallbackHandler):
    """Thread-safe LangChain callback handler collecting LLM + tool spans for one turn."""

    def __init__(
        self,
        trace_name: str = "chat_turn",
        thread_id: str = "",
        user_id: str = "",
        traces_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.trace_id = uuid.uuid4().hex[:12]
        self.trace_name = trace_name
        self.thread_id = thread_id
        self.user_id = user_id
        self.traces_path = Path(traces_path) if traces_path is not None else Path(config.TRACES_PATH)
        self._lock = threading.Lock()
        self._started_at = time.perf_counter()
        self._created_iso = datetime.now(timezone.utc).isoformat()
        self._llm_starts: dict[str, tuple[float, str]] = {}
        self._tool_starts: dict[str, tuple[float, str]] = {}
        self.llm_spans: list[dict[str, Any]] = []
        self.tool_spans: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: Any, **kwargs: Any) -> None:
        model = (
            (kwargs.get("invocation_params") or {}).get("model_name")
            or (kwargs.get("invocation_params") or {}).get("model")
            or (serialized or {}).get("name")
            or config.CHATBOT_MODEL
        )
        with self._lock:
            self._llm_starts[str(run_id)] = (time.perf_counter(), str(model))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        self.on_llm_start(serialized, [], run_id=run_id, **kwargs)

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        now = time.perf_counter()
        prompt_t, comp_t, total_t = _extract_usage(response)
        with self._lock:
            start, model = self._llm_starts.pop(str(run_id), (now, config.CHATBOT_MODEL))
            self.llm_spans.append(
                {
                    "model": model,
                    "latency_ms": round((now - start) * 1000.0, 2),
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": total_t,
                    "status": "ok",
                }
            )

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        now = time.perf_counter()
        err_msg = f"{type(error).__name__}: {str(error)[:160]}"
        with self._lock:
            start, model = self._llm_starts.pop(str(run_id), (now, config.CHATBOT_MODEL))
            self.llm_spans.append(
                {
                    "model": model,
                    "latency_ms": round((now - start) * 1000.0, 2),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "status": "error",
                    "error": err_msg,
                }
            )
            self.errors.append(err_msg)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        **kwargs: Any,
    ) -> None:
        name = str((serialized or {}).get("name") or kwargs.get("name") or "tool")
        with self._lock:
            self._tool_starts[str(run_id)] = (time.perf_counter(), name)

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        now = time.perf_counter()
        with self._lock:
            start, name = self._tool_starts.pop(str(run_id), (now, "tool"))
            self.tool_spans.append(
                {
                    "tool": name,
                    "latency_ms": round((now - start) * 1000.0, 2),
                    "status": "ok",
                }
            )

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        now = time.perf_counter()
        err_msg = f"{type(error).__name__}: {str(error)[:160]}"
        with self._lock:
            start, name = self._tool_starts.pop(str(run_id), (now, "tool"))
            self.tool_spans.append(
                {
                    "tool": name,
                    "latency_ms": round((now - start) * 1000.0, 2),
                    "status": "error",
                    "error": err_msg,
                }
            )
            self.errors.append(err_msg)

    def on_chain_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        if isinstance(error, GraphInterrupt):
            return
        err_msg = f"{type(error).__name__}: {str(error)[:160]}"
        with self._lock:
            if err_msg not in self.errors:
                self.errors.append(err_msg)

    def build_record(self, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Build a JSON-serializable summary of this trace."""
        with self._lock:
            total_ms = round((time.perf_counter() - self._started_at) * 1000.0, 2)
            prompt_t = sum(s["prompt_tokens"] for s in self.llm_spans)
            comp_t = sum(s["completion_tokens"] for s in self.llm_spans)
            total_t = sum(s["total_tokens"] for s in self.llm_spans)
            record: dict[str, Any] = {
                "trace_id": self.trace_id,
                "trace_name": self.trace_name,
                "thread_id": self.thread_id,
                "user_id": self.user_id,
                "created_at": self._created_iso,
                "total_latency_ms": total_ms,
                "llm_calls": len(self.llm_spans),
                "tool_calls": len(self.tool_spans),
                "prompt_tokens": prompt_t,
                "completion_tokens": comp_t,
                "total_tokens": total_t,
                "error_count": len(self.errors),
                "errors": list(self.errors),
                "llm_spans": list(self.llm_spans),
                "tool_spans": list(self.tool_spans),
            }
            if extra:
                record.update(extra)
            return record

    def flush(self, extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Persist trace summary to JSONL when tracing is enabled."""
        record = self.build_record(extra=extra)
        if not config.TRACING_ENABLED:
            return record
        try:
            self.traces_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False)
            with _FILE_LOCK:
                with self.traces_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception as exc:  # noqa: BLE001 - tracing must never break chat
            logger.warning("Failed to write trace %s: %s", self.trace_id, exc)
        return record


def _maybe_langfuse_callback(trace_name: str, thread_id: str, user_id: str) -> Any:
    """Attach optional LangFuse CallbackHandler if credentials & SDK are installed."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        try:
            from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]
        except ImportError:
            from langfuse.callback import CallbackHandler  # type: ignore[import-not-found]
        params = inspect.signature(CallbackHandler.__init__).parameters
        if "session_id" in params:
            return CallbackHandler(
                session_id=thread_id or None,
                user_id=user_id or None,
                trace_name=trace_name,
            )
        return CallbackHandler()
    except Exception as exc:  # noqa: BLE001 - fail-open if SDK missing/misconfigured
        logger.warning("LangFuse callback unavailable (continuing with local traces): %s", exc)
        return None


def start_trace(
    trace_name: str = "chat_turn",
    thread_id: str = "",
    user_id: str = "",
    traces_path: Optional[Path] = None,
) -> tuple[Optional[LocalTraceCallbackHandler], list[Any]]:
    """Create local + optional external LangFuse callbacks respecting TRACING_ENABLED & sample rate."""
    if not config.TRACING_ENABLED or config.TRACE_SAMPLE_RATE <= 0.0:
        return None, []
    if config.TRACE_SAMPLE_RATE < 1.0 and random.random() >= config.TRACE_SAMPLE_RATE:
        return None, []
    local = LocalTraceCallbackHandler(
        trace_name=trace_name,
        thread_id=thread_id,
        user_id=user_id,
        traces_path=traces_path,
    )
    callbacks: list[Any] = [local]
    lf = _maybe_langfuse_callback(trace_name, thread_id, user_id)
    if lf is not None:
        callbacks.append(lf)
    return local, callbacks


def summarize_traces(traces_path: Optional[Path] = None, limit: int = 200) -> dict[str, Any]:
    """Compute aggregate latency, token, error, and per-tool telemetry from traces.jsonl."""
    path = Path(traces_path) if traces_path is not None else Path(config.TRACES_PATH)
    base_status = {
        "enabled": bool(config.TRACING_ENABLED),
        "trace_count": 0,
        "avg_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "total_tokens": 0,
        "total_llm_calls": 0,
        "total_tool_calls": 0,
        "error_rate": 0.0,
        "tools": {},
        "langfuse_configured": bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")),
        "langsmith_configured": bool(os.getenv("LANGCHAIN_TRACING_V2") and os.getenv("LANGCHAIN_API_KEY")),
    }
    if not path.exists():
        return base_status

    records: list[dict[str, Any]] = []
    try:
        with _FILE_LOCK:
            if not path.exists():
                return base_status
            with path.open("r", encoding="utf-8") as fh:
                tail = deque(fh, maxlen=max(1, limit))
        for raw in tail:
            raw = raw.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
    except OSError:
        return base_status

    if not records:
        return base_status

    latencies = sorted(float(r.get("total_latency_ms", 0.0)) for r in records)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))
    error_traces = sum(1 for r in records if int(r.get("error_count", 0)) > 0)

    tool_stats: dict[str, dict[str, Any]] = {}
    for rec in records:
        for span in rec.get("tool_spans") or ():
            name = str(span.get("tool", "unknown"))
            bucket = tool_stats.setdefault(name, {"calls": 0, "errors": 0, "total_ms": 0.0})
            bucket["calls"] += 1
            bucket["total_ms"] += float(span.get("latency_ms", 0.0))
            if span.get("status") == "error":
                bucket["errors"] += 1

    formatted_tools = {
        name: {
            "calls": b["calls"],
            "errors": b["errors"],
            "avg_latency_ms": round(b["total_ms"] / b["calls"], 2) if b["calls"] else 0.0,
        }
        for name, b in sorted(tool_stats.items())
    }

    return {
        **base_status,
        "trace_count": len(records),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "p95_latency_ms": round(latencies[p95_idx], 2),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r in records),
        "total_llm_calls": sum(int(r.get("llm_calls", 0)) for r in records),
        "total_tool_calls": sum(int(r.get("tool_calls", 0)) for r in records),
        "error_rate": round(error_traces / len(records), 4),
        "tools": formatted_tools,
    }


def _scrub_text(text: str, max_len: int = 320) -> str:
    raw = str(text or "").strip()
    if config.OUTPUT_GUARDRAILS_ENABLED and raw:
        raw = check_output_guardrail(raw).safe_text
    if len(raw) > max_len:
        return raw[: max_len - 1] + "…"
    return raw


def _safe_tool_args(args: Any, max_len: int = 240) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {"value": _scrub_text(str(args), max_len)} if args else {}
    cleaned: dict[str, Any] = {}
    for k, v in args.items():
        key = str(k)
        if isinstance(v, str):
            cleaned[key] = _scrub_text(v, max_len)
        elif isinstance(v, dict):
            cleaned[key] = _safe_tool_args(v, max_len)
        elif isinstance(v, list):
            cleaned[key] = [
                _scrub_text(item, max_len)
                if isinstance(item, str)
                else (item if isinstance(item, (bool, int, float)) or item is None else _scrub_text(str(item), max_len))
                for item in v[:10]
            ]
        elif isinstance(v, (bool, int, float)) or v is None:
            cleaned[key] = v
        else:
            cleaned[key] = _scrub_text(str(v), max_len)
    return cleaned


def extract_stream_events(chunk: Any) -> list[dict[str, Any]]:
    """Extract scrubbed node, tool_call, and tool_result events from a LangGraph update chunk."""
    if not isinstance(chunk, dict):
        return []
    events: list[dict[str, Any]] = []
    for node_name, update in chunk.items():
        if node_name == "__interrupt__" or not isinstance(update, dict):
            continue
        emitted = False
        for msg in update.get("messages") or ():
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    events.append(
                        {
                            "type": "tool_call",
                            "node": str(node_name),
                            "tool": str(tc.get("name") or ""),
                            "args": _safe_tool_args(tc.get("args") or {}),
                        }
                    )
                    emitted = True
            elif isinstance(msg, ToolMessage):
                events.append(
                    {
                        "type": "tool_result",
                        "node": str(node_name),
                        "tool": str(getattr(msg, "name", "") or node_name),
                        "output": _scrub_text(str(getattr(msg, "content", "") or ""), 320),
                    }
                )
                emitted = True
        if not emitted:
            events.append({"type": "node", "node": str(node_name)})
    return events
