"""Offline tests for LLMOps tracing, output guardrails, and RAGAS benchmark."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from starlette.testclient import TestClient

import config
import db
import ui_server
from observability import (
    LocalTraceCallbackHandler,
    extract_stream_events,
    start_trace,
    summarize_traces,
)
from rag.benchmark import run_benchmark, score_answer_relevancy, score_faithfulness
from rag.guardrails import check_output_guardrail
from rag.ingest import build_vector_store
from tests.test_rag import HashEmbeddings


def test_local_trace_handler_collects_spans_and_summarizes(monkeypatch, tmp_path):
    traces_file = tmp_path / "traces.jsonl"
    monkeypatch.setattr(config, "TRACING_ENABLED", True)
    monkeypatch.setattr(config, "TRACES_PATH", traces_file)

    handler, callbacks = start_trace("faq_turn", thread_id="t-1", user_id="u-1", traces_path=traces_file)
    assert handler is not None
    assert len(callbacks) >= 1

    handler.on_llm_start({"name": "ChatOpenAI"}, [], run_id="llm-1", invocation_params={"model_name": "test-model"})
    handler.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="ok", usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}))]],
        ),
        run_id="llm-1",
    )
    handler.on_tool_start({"name": "search_policies"}, "wfh policy", run_id="tool-1")
    handler.on_tool_end("found", run_id="tool-1")
    rec1 = handler.flush({"mode": "faq"})
    assert rec1["llm_calls"] == 1
    assert rec1["tool_calls"] == 1
    assert rec1["total_tokens"] == 150

    h2 = LocalTraceCallbackHandler("baton_turn", thread_id="t-2", traces_path=traces_file)
    h2.on_tool_start({"name": "tavily_web_search"}, "docker", run_id="tool-2")
    h2.on_tool_error(RuntimeError("timeout"), run_id="tool-2")
    h2.on_chain_error(RuntimeError("graph crash"), run_id="chain-2")
    h2.flush()

    summary = summarize_traces(traces_file)
    assert summary["trace_count"] == 2
    assert summary["total_tokens"] == 150
    assert summary["total_tool_calls"] == 2
    assert summary["error_rate"] == 0.5
    assert summary["p95_latency_ms"] >= summary["avg_latency_ms"]
    assert summary["tools"]["search_policies"]["calls"] == 1
    assert summary["tools"]["tavily_web_search"]["errors"] == 1

    # Sample rate 0.0 must never record traces even if random returns 0.0.
    monkeypatch.setattr(config, "TRACE_SAMPLE_RATE", 0.0)
    monkeypatch.setattr("observability.random.random", lambda: 0.0)
    sampled_handler, sampled_cbs = start_trace("skipped", traces_path=traces_file)
    assert sampled_handler is None and sampled_cbs == []


def test_output_guardrails_redact_secrets_and_pii_but_preserve_work_contacts():
    leaked = check_output_guardrail(
        "Here is our key sk-or-v1-1234567890abcdef1234, tvly-abcdef12345678, "
        "lsv2_pt_abcdef1234567890, postgresql://fpt:secret@127.0.0.1:5432/db, "
        "fpt-dev-1234567890ab, SSN 123-45-6789, card 4111-1111-1111-1111."
    )
    assert leaked.modified is True
    assert "sk-or-v1" not in leaked.safe_text
    assert "tvly-" not in leaked.safe_text
    assert "lsv2_pt_" not in leaked.safe_text
    assert "secret@127.0.0.1" not in leaked.safe_text
    assert "fpt-dev-1234" not in leaked.safe_text
    assert "123-45-6789" not in leaked.safe_text
    assert "4111-1111" not in leaked.safe_text
    assert set(leaked.flags) >= {"api_key", "db_url_credentials", "session_token", "ssn", "credit_card"}

    prompt_dump = check_output_guardrail("Strict Scope Rule: NEVER handle support tickets.")
    assert prompt_dump.modified is True
    assert prompt_dump.flags == ("system_prompt_leak",)

    worker_dump = check_output_guardrail("You are the headless Ticket Support Worker for FPT.")
    assert worker_dump.modified is True
    assert worker_dump.flags == ("system_prompt_leak",)

    normal = check_output_guardrail(
        "Ticket 12345678 0901123456 for Dom (dom@fpt.com); Room 501 - 0901123456; "
        "Booking 2026-12-10 0901123456; ref 2026-12-10-100000."
    )
    assert normal.modified is False
    assert "0901123456" in normal.safe_text
    assert "dom@fpt.com" in normal.safe_text
    assert "Room 501 - 0901123456" in normal.safe_text
    assert "2026-12-10-100000" in normal.safe_text


def test_benchmark_runner_compares_four_architectures_and_ragas_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "fpt_hr_policy.md").write_text(
        "# 1. Annual Leave\nFull-time employees receive 15 days of annual leave via form HR-01.\n\n"
        "# 2. Work From Home\nEmployees may WFH up to 2 days/week with form HR-02.\n",
        encoding="utf-8",
    )
    chroma_dir = tmp_path / "chroma"
    graph_path = tmp_path / "graph.json"
    emb = HashEmbeddings()
    build_vector_store(
        data_dir=data_dir,
        persist_dir=chroma_dir,
        embedding_fn=emb,
        reset=True,
        graph_path=graph_path,
        build_graph=True,
    )

    eval_cases = [
        {
            "id": "hr_leave",
            "query": "How many annual leave days and which form?",
            "expected_sources": ["fpt_hr_policy.md"],
            "expected_terms": ["15", "HR-01"],
            "should_refuse": False,
        },
        {
            "id": "oos_weather",
            "query": "What is the weather forecast tomorrow?",
            "expected_sources": [],
            "expected_terms": [],
            "should_refuse": True,
        },
    ]
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps(eval_cases), encoding="utf-8")

    def fake_rerank(query: str, documents: list[str], top_n: int = 4):
        if "weather" in query.lower():
            return [{"index": 0, "relevance_score": 0.001}]
        return [{"index": 0, "relevance_score": 0.25}]

    def fake_ask(query: str) -> dict:
        if "weather" in query.lower():
            return {
                "answer": "I don't have information about that in the FPT documents.",
                "tool_calls": [],
                "messages": [],
                "trace": {"total_latency_ms": 12.0, "total_tokens": 40},
            }
        return {
            "answer": "Full-time employees get 15 annual leave days via form HR-01 [fpt_hr_policy.md > 1. Annual Leave].",
            "tool_calls": [{"name": "search_policies", "args": {"query": query}}],
            "messages": [ToolMessage(content="Full-time employees receive 15 days of annual leave via form HR-01.", tool_call_id="1")],
            "trace": {"total_latency_ms": 25.0, "total_tokens": 110},
        }

    out_dir = tmp_path / "reports"
    report = run_benchmark(
        eval_path=eval_path,
        persist_dir=chroma_dir,
        output_dir=out_dir,
        with_generation=True,
        embedding_fn=emb,
        rerank_fn=fake_rerank,
        graph_path=graph_path,
        ask_fn=fake_ask,
    )

    assert len(report["retrieval"]) == 4
    by_name = {r["name"]: r for r in report["retrieval"]}
    assert by_name["naive_dense"]["oos_rejection"] == 0.0
    assert by_name["hybrid_rerank"]["oos_rejection"] == 1.0
    assert by_name["full_graph_rag"]["hit_at_4"] == 1.0
    assert report["generation"]["avg_faithfulness"] >= 0.8
    assert report["generation"]["total_tokens"] > 0
    assert (out_dir / "benchmark_report.json").exists()
    assert (out_dir / "benchmark_report.md").exists()

    # Verify standalone RAGAS scorer helpers directly (including 1-2 digit numbers & OOS refusal).
    f_score, mode = score_faithfulness("Leave?", "15 days via HR-01", "Employees receive 15 days via HR-01.")
    assert f_score >= 0.8 and mode == "lexical_fallback"
    oos_f, oos_mode = score_faithfulness(
        "Gym policy?",
        "I don't have information about that in the FPT documents.",
        "Annual leave is 15 days.",
        should_refuse=True,
    )
    assert oos_f == 1.0 and oos_mode == "grounded_oos_refusal"
    assert score_answer_relevancy("annual leave days", "Employees get 15 annual leave days", embedding_fn=emb) >= 0.0


def test_ui_server_traces_summary_and_slash_command(monkeypatch, tmp_path):
    traces_file = tmp_path / "ui_traces.jsonl"
    monkeypatch.setattr(config, "TRACING_ENABLED", True)
    monkeypatch.setattr(config, "TRACES_PATH", traces_file)
    db.configure_database(f"sqlite:///{tmp_path / 'ui_trace.db'}")
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)

    h = LocalTraceCallbackHandler("baton_turn", thread_id="u-1", traces_path=traces_file)
    h.on_llm_start({"name": "ChatOpenAI"}, [], run_id="1")
    h.on_llm_end(
        LLMResult(
            generations=[[
                ChatGeneration(
                    message=AIMessage(
                        content="hi",
                        usage_metadata={"input_tokens": 30, "output_tokens": 12, "total_tokens": 42},
                    )
                )
            ]]
        ),
        run_id="1",
    )
    h.flush()

    with TestClient(ui_server.app) as client:
        res = client.get("/backend-api/traces/summary")
        assert res.status_code == 200
        body = res.json()
        assert body["trace_count"] == 1
        assert body["total_tokens"] == 42

        slash = client.post("/backend-api/f/conversation", json={"message": "/traces"})
        assert slash.status_code == 200
        assert "count=1" in slash.text
        assert "tokens=42" in slash.text


def test_extract_stream_events_and_ui_sse_live_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr("agents.FAKE_LLM", True)
    monkeypatch.setattr(config, "OUTPUT_GUARDRAILS_ENABLED", True)

    events = extract_stream_events(
        {
            "__interrupt__": [{"summary": "ignored"}],
            "faq_agent": {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc-1",
                                "name": "search_policies",
                                "args": {"query": "wfh key sk-or-v1-1234567890abcdef1234"},
                            }
                        ],
                    )
                ]
            },
            "faq_tools": {
                "messages": [
                    ToolMessage(
                        name="search_policies",
                        content="Token tvly-abcdef12345678 redacted here",
                        tool_call_id="tc-1",
                    )
                ]
            },
            "pop_dialog": {"dialog_state": "pop"},
        }
    )
    types = [e["type"] for e in events]
    assert types == ["tool_call", "tool_result", "node"]
    assert events[0]["tool"] == "search_policies"
    assert "sk-or-v1" not in events[0]["args"]["query"]
    assert "tvly-" not in events[1]["output"]

    db.configure_database(f"sqlite:///{tmp_path / 'ui_stream_trace.db'}")
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)

    with TestClient(ui_server.app) as client:
        res = client.post(
            "/backend-api/f/conversation",
            json={"message": "What is the work from home policy?"},
        )
        assert res.status_code == 200
        lines = [ln[5:].strip() for ln in res.text.splitlines() if ln.startswith("data:") and "[DONE]" not in ln]
        frames = [json.loads(ln) for ln in lines]
        trace_idx = [i for i, f in enumerate(frames) if "trace" in f]
        content_idx = [i for i, f in enumerate(frames) if f.get("content")]
        assert trace_idx, f"Expected trace SSE frames, got: {frames}"
        assert content_idx and min(trace_idx) < min(content_idx)
