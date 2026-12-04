"""Offline deterministic tests for 3-tier harness compaction and safety rails."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage

import compaction
import config
import rag.retriever as retriever_mod
from agentic_graph import ask_multi_agent, build_agentic_graph
from harness_graph import ask_harness, build_harness_graph


def test_compaction_budget_per_model_and_overrides(monkeypatch):
    monkeypatch.delenv("MODEL_CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("COMPACT_TRIGGER_TOKENS", raising=False)

    b_flint = compaction.get_compaction_budget("~recursive/flint-latest:free")
    assert b_flint.model_window == 262_144
    assert b_flint.autocompact_tokens == 150_000
    assert b_flint.microcompact_tokens == 120_000

    b_4o = compaction.get_compaction_budget("openai/gpt-4o-mini")
    assert b_4o.model_window == 128_000
    assert b_4o.autocompact_tokens == 128_000 - 8192 - 12000

    b_small = compaction.get_compaction_budget("liquid/lfm-3-1.7b:free")
    assert b_small.model_window == 32_768
    assert b_small.autocompact_tokens == 32_768 - 8192 - 12000

    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "64000")
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "30000")
    b_env = compaction.get_compaction_budget("openai/gpt-4o-mini")
    assert b_env.model_window == 64_000
    assert b_env.autocompact_tokens == 30_000


def test_tier1_microcompact_clears_old_tool_outputs_preserving_recent_and_ids(monkeypatch):
    bulky = "policy chunk " * 120  # > 800 chars
    messages = [
        HumanMessage(content="turn 1", id="h1"),
        AIMessage(content="", tool_calls=[{"name": "search_policies", "args": {"query": "wfh"}, "id": "tc1", "type": "tool_call"}], id="a1"),
        ToolMessage(content=bulky, tool_call_id="tc1", name="search_policies", id="t1"),
        AIMessage(content="WFH is 2 days.", id="a2"),
        HumanMessage(content="turn 2", id="h2"),
        AIMessage(content="", tool_calls=[{"name": "search_policies", "args": {"query": "leave"}, "id": "tc2", "type": "tool_call"}], id="a3"),
        ToolMessage(content=bulky, tool_call_id="tc2", name="search_policies", id="t2"),
        AIMessage(content="Leave is 12 days.", id="a4"),
        HumanMessage(content="turn 3", id="h3"),
        AIMessage(content="Anything else?", id="a5"),
    ]

    # Below microcompact threshold: untouched (cache-friendly).
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "50000")
    seen_below: list[list] = []
    compaction.invoke_llm_with_compaction_guard(
        None,
        "SYS",
        {"messages": messages, "summary": ""},
        lambda _llm, msgs: seen_below.append(msgs) or AIMessage(content="ok"),
    )
    assert seen_below[0][3].content == bulky

    # Above microcompact threshold: old tool message stubbed, recent turn kept intact.
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "300")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "2")
    seen_above: list[list] = []
    compaction.invoke_llm_with_compaction_guard(
        None,
        "SYS",
        {"messages": messages, "summary": ""},
        lambda _llm, msgs: seen_above.append(msgs) or AIMessage(content="ok"),
    )
    prompt_msgs = seen_above[0][1:]  # skip SystemMessage
    assert prompt_msgs[2].content.startswith("[Compacted tool output from search_policies")
    assert prompt_msgs[2].tool_call_id == "tc1"
    assert prompt_msgs[2].name == "search_policies"
    assert prompt_msgs[6].content == bulky  # inside protected last 2 turns


def test_find_safe_cut_index_never_splits_tool_pairs():
    messages = [
        HumanMessage(content="q1", id="h1"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "call_1", "type": "tool_call"}], id="a1"),
        ToolMessage(content="r1", tool_call_id="call_1", id="tm1"),
        AIMessage(content="ans1", id="a2"),
        HumanMessage(content="q2", id="h2"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "call_2", "type": "tool_call"}], id="a3"),
        # Missing ToolMessage for call_2 before q3 -> must not cut at h3!
        HumanMessage(content="q3", id="h3"),
        AIMessage(content="ans3", id="a4"),
        HumanMessage(content="q4", id="h4"),
        AIMessage(content="ans4", id="a5"),
    ]
    cut = compaction.find_safe_cut_index(messages, keep_recent_turns=2, force=False)
    assert cut == 4  # cut at h2 (index 4), never at h3 (index 6)
    assert isinstance(messages[cut], HumanMessage)


def test_post_turn_autocompact_in_harness_and_agentic_graphs(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setattr("agents.FAKE_LLM", True)
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "140")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "2")

    class _StubRetriever:
        def retrieve(self, _query, source=None, top_n=4):
            return [
                Document(
                    page_content="[fpt_it_security_policy.md > VPN-403] Re-enroll device certificate.",
                    metadata={"source": "fpt_it_security_policy.md", "section": "VPN-403", "chunk_id": "sec:1", "rerank_score": 0.2},
                )
            ]

    monkeypatch.setattr(retriever_mod, "_DEFAULT_RETRIEVER", _StubRetriever())

    # 1. Parallel harness graph: compact runs strictly post-turn, never mid-wave.
    h_app = build_harness_graph()
    for text in (
        "Hi, I am Dom (dom@fpt.com) needing support.",
        "Open a support ticket for VPN-403 laptop certificate failure.",
        "What is the WFH policy for employees?",
        "Also check VPN-403 certificate policy details.",
        "Thanks, one final check on leave policy please.",
    ):
        res = ask_harness(text, app=h_app, thread_id="t-compact-harness")
        assert res["nodes"][-1] == "compact"
        assert res["nodes"].count("compact") == 1

    h_vals = h_app.get_state({"configurable": {"thread_id": "t-compact-harness"}}).values
    assert h_vals["summary"]
    assert "dom@fpt.com" in h_vals["summary"]
    assert "TKT-" in h_vals["summary"] or "VPN-403" in h_vals["summary"]
    assert len([m for m in h_vals["messages"] if isinstance(m, HumanMessage)]) <= 2

    # 2. Baton-pass agentic graph: preserves active dialog_state across compaction.
    a_app = build_agentic_graph()
    for text in (
        "Hi, I am Dom (dom@fpt.com).",
        "My laptop won't boot, I need a support ticket.",
        "What is the WFH policy?",
        "What is the leave policy?",
    ):
        res = ask_multi_agent(text, app=a_app, thread_id="t-compact-agentic")
        assert res["nodes"][-1] == "compact"

    a_vals = a_app.get_state({"configurable": {"thread_id": "t-compact-agentic"}}).values
    assert a_vals["summary"]
    assert len([m for m in a_vals["messages"] if isinstance(m, HumanMessage)]) <= 2

    # Seed an active specialist on dialog_state and ensure compaction does not drop it.
    a_app.update_state({"configurable": {"thread_id": "t-compact-agentic"}}, {"dialog_state": "ticket_agent"})
    res_follow = ask_multi_agent(
        "I'm Dom, phone 0901, and my email is on file",
        app=a_app,
        thread_id="t-compact-agentic",
    )
    assert res_follow["nodes"][0] == "ticket_agent"
    assert res_follow["nodes"][-1] == "compact"


def test_circuit_breaker_anti_thrashing_and_fail_open(monkeypatch):
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "100")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "1")
    monkeypatch.setenv("COMPACT_MAX_FAILURES", "3")

    messages = [
        HumanMessage(content="turn 1 " + "x" * 200, id="h1"),
        AIMessage(content="reply 1 " + "y" * 200, id="a1"),
        HumanMessage(content="turn 2 " + "z" * 200, id="h2"),
        AIMessage(content="reply 2", id="a2"),
    ]

    # Fail open and trip circuit breaker after 3 consecutive errors.
    monkeypatch.setattr(compaction, "summarize_turns", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("429 down")))
    state = {"messages": messages, "summary": "", "compact_failures": 0}
    for expected_fail in (1, 2, 3):
        patch, res = compaction.compact_state(state, force=False)
        assert not res.compacted
        assert res.failures == expected_fail
        assert res.circuit_open is (expected_fail == 3)
        state["compact_failures"] = patch["compact_failures"]

    # 4th call short-circuits without invoking summarizer.
    called = False

    def _should_not_run(*_a, **_k):
        nonlocal called
        called = True
        return "summary"

    monkeypatch.setattr(compaction, "summarize_turns", _should_not_run)
    patch4, res4 = compaction.compact_state(state, force=False)
    assert not called
    assert res4.reason == "circuit_open"
    assert patch4 == {}

    # Anti-thrashing guard: reject compaction that saves < 15% tokens.
    monkeypatch.setenv("COMPACT_MIN_REDUCTION_RATIO", "0.15")
    monkeypatch.setattr(compaction, "summarize_turns", lambda *_a, **_k: "S" * 2000)
    patch_anti, res_anti = compaction.compact_state(
        {"messages": messages, "summary": "", "compact_failures": 0},
        force=False,
    )
    assert not res_anti.compacted
    assert res_anti.reason == "insufficient_reduction"
    assert patch_anti["compact_failures"] == 1


def test_summarizer_overflow_guard_and_backward_compat_state(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    long_msgs = [
        HumanMessage(content=f"Turn {i} question about HR-0{i}", id=f"h{i}")
        for i in range(1, 35)
    ]
    bounded = compaction._bound_summarizer_input(long_msgs, existing_summary="", input_limit=180)
    assert "[Earlier turns omitted to fit summarizer context window]" in bounded
    assert "Turn 34" in bounded

    # Pre-existing checkpoint state without summary / compact_failures / last_compact_msg_id.
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "100")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "1")
    legacy_state = {
        "messages": [
            HumanMessage(content="Old question " + "a" * 300, id="lh1"),
            AIMessage(content="Old answer TKT-9999 " + "b" * 300, id="la1"),
            HumanMessage(content="New question", id="lh2"),
            AIMessage(content="New answer", id="la2"),
        ]
    }
    patch, res = compaction.compact_state(legacy_state, force=False)
    assert res.compacted is True
    assert "TKT-9999" in patch["summary"]
    assert all(isinstance(m, RemoveMessage) for m in patch["messages"])


def test_tier3_reactive_overflow_recovery_and_single_retry(monkeypatch):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    monkeypatch.setenv("COMPACT_TRIGGER_TOKENS", "100000")
    monkeypatch.setenv("COMPACT_KEEP_RECENT_TURNS", "1")

    messages = [
        HumanMessage(content="First turn TKT-101 " + "x" * 400, id="rh1"),
        AIMessage(content="Created TKT-101 " + "y" * 400, id="ra1"),
        HumanMessage(content="Follow up", id="rh2"),
    ]
    attempts = 0

    def _flaky_invoke(_llm, sent_msgs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("Error code: 400 - maximum context length exceeded")
        return AIMessage(content=f"recovered with {len(sent_msgs)} msgs")

    reply, patch = compaction.invoke_llm_with_compaction_guard(
        None,
        "SYS",
        {"messages": messages, "summary": ""},
        _flaky_invoke,
    )
    assert attempts == 2
    assert "recovered" in reply.content
    assert "TKT-101" in patch["summary"]
    assert len(patch["messages"]) == 2

    # Never retry more than once if the second call also fails.
    always_attempts = 0

    def _always_overflow(_llm, _msgs):
        nonlocal always_attempts
        always_attempts += 1
        raise RuntimeError("prompt is too long")

    with pytest.raises(RuntimeError, match="prompt is too long"):
        compaction.invoke_llm_with_compaction_guard(
            None,
            "SYS",
            {"messages": messages, "summary": ""},
            _always_overflow,
        )
    assert always_attempts == 2
