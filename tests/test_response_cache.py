"""Offline tests for the lane-scoped semantic response cache."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starlette.testclient import TestClient

import config
import db
import harness_graph
import ui_server
from langgraph.checkpoint.memory import InMemorySaver
from rag.response_cache import (
    SemanticResponseCache,
    compute_corpus_fingerprint,
    set_response_cache,
)


class _TopicFakeEmbeddings:
    """Deterministic unit embeddings separating WFH, leave, and unrelated topics."""

    @staticmethod
    def _vec(text: str) -> list[float]:
        q = text.lower()
        if "wfh" in q or "work from home" in q or "remote" in q:
            return [1.0, 0.0, 0.0, 0.0]
        if "leave" in q or "vacation" in q:
            return [0.0, 1.0, 0.0, 0.0]
        if "docker" in q or "502" in q:
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_cache_hit_miss_and_stats(tmp_path):
    cache = SemanticResponseCache(
        cache_path=tmp_path / "cache.json",
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    assert cache.store(
        "What is the WFH policy for employees?",
        "Employees may WFH up to 2 days/week [fpt_hr_policy.md > 3. Work From Home].",
        lane="faq",
        corpus_fingerprint="fp-1",
    )

    hit = cache.lookup("Can staff work from home?", lane="faq", corpus_fingerprint="fp-1")
    assert hit is not None
    assert hit["score"] >= 0.85
    assert "fpt_hr_policy.md" in hit["answer"]

    miss = cache.lookup("How many annual leave days do we get?", lane="faq", corpus_fingerprint="fp-1")
    assert miss is None

    st = cache.stats()
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["hit_rate"] == 0.5
    assert st["entries"] == 1


def test_cache_ttl_expiration_and_disk_reload(tmp_path):
    cache_path = tmp_path / "cache.json"
    cache = SemanticResponseCache(
        cache_path=cache_path,
        threshold=0.85,
        ttl_seconds=100,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    cache.store("Docker 502 bad gateway", "Check upstream container port.", lane="it", now=1000.0)

    reloaded = SemanticResponseCache(
        cache_path=cache_path,
        threshold=0.85,
        ttl_seconds=100,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    assert reloaded.lookup("Fix docker 502 error", lane="it", now=1050.0) is not None
    assert reloaded.lookup("Fix docker 502 error", lane="it", now=1200.0) is None
    assert reloaded.stats()["entries"] == 0


def test_cache_lane_isolation_and_corpus_fingerprint_invalidation(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    policy = data_dir / "hr.md"
    policy.write_text("# Leave\n12 days", encoding="utf-8")
    fp1 = compute_corpus_fingerprint(data_dir)

    cache = SemanticResponseCache(
        cache_path=tmp_path / "cache.json",
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    cache.store("What is the remote work rule?", "2 days WFH.", lane="faq", corpus_fingerprint=fp1)

    # Same wording in IT lane must never collide with FAQ cache.
    assert cache.lookup("What is the remote work rule?", lane="it") is None

    # Editing policy corpus invalidates stale FAQ entries cleanly.
    policy.write_text("# Leave\n15 days updated", encoding="utf-8")
    fp2 = compute_corpus_fingerprint(data_dir)
    assert fp2 != fp1
    assert cache.lookup("What is the remote work rule?", lane="faq", corpus_fingerprint=fp2) is None

    assert cache.invalidate_lane("faq") == 1
    assert cache.stats()["entries"] == 0


def test_cache_skips_errors_oos_and_short_queries(tmp_path):
    cache = SemanticResponseCache(
        cache_path=tmp_path / "cache.json",
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    assert cache.store("What is the WFH policy?", "TOOL ERROR: Tavily unavailable", lane="it") is False
    assert cache.store("What is the gym stipend?", "No relevant FPT policy found.", lane="faq") is False
    assert cache.store("What is the pet stipend?", "I don't have information about that in the FPT documents.", lane="faq") is False
    assert cache.store("hi", "Hello there, how can I help?", lane="faq") is False
    assert cache.lookup("hi", lane="faq") is None
    assert cache.stats()["entries"] == 0


def test_cache_reloads_when_disk_changes_externally(tmp_path):
    cache_path = tmp_path / "shared_cache.json"
    live_server_cache = SemanticResponseCache(
        cache_path=cache_path,
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    live_server_cache.store("What is the WFH policy?", "2 days WFH.", lane="faq", corpus_fingerprint="fp-1")
    assert live_server_cache.lookup("Can staff work from home?", lane="faq", corpus_fingerprint="fp-1") is not None

    # Simulate external `python -m rag.ingest` process invalidating FAQ lane on disk.
    cli_cache = SemanticResponseCache(
        cache_path=cache_path,
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    assert cli_cache.invalidate_lane("faq") == 1
    assert live_server_cache.lookup("Can staff work from home?", lane="faq", corpus_fingerprint="fp-1") is None


def test_harness_faq_worker_uses_cache_on_repeat_query(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FAKE_LLM", True)
    cache = SemanticResponseCache(
        cache_path=tmp_path / "cache.json",
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    set_response_cache(cache)

    calls = {"retrieve": 0}

    from langchain_core.documents import Document

    def fake_retrieve_hit(self, *_args, **_kwargs):
        calls["retrieve"] += 1
        return [Document(page_content="WFH allowed 2 days/week.", metadata={"source": "fpt_hr_policy.md", "section": "3. WFH", "chunk_id": "fpt_hr_policy.md:0", "rerank_score": 0.2})]

    monkeypatch.setattr("rag.retriever.PolicyRetriever.retrieve", fake_retrieve_hit)
    app = harness_graph.build_harness_graph(checkpointer=InMemorySaver(), hitl_enabled=False)

    res1 = harness_graph.ask_harness("What is the WFH policy?", app=app, thread_id="cache-t1")
    assert calls["retrieve"] == 1
    assert "fpt_hr_policy.md" in res1["answer"]

    res2 = harness_graph.ask_harness("Explain the work from home policy for employees?", app=app, thread_id="cache-t2")
    assert calls["retrieve"] == 1  # Cache hit skipped search_policies completely
    assert "fpt_hr_policy.md" in res2["answer"]
    assert cache.stats()["hits"] >= 1


def test_ui_server_cache_endpoints_and_slash_commands(monkeypatch, tmp_path):
    db.configure_database(f"sqlite:///{tmp_path / 'ui_cache.db'}")
    monkeypatch.setattr(ui_server, "ensure_ingested", lambda: None)
    cache = SemanticResponseCache(
        cache_path=tmp_path / "cache.json",
        threshold=0.85,
        ttl_seconds=86400,
        embeddings=_TopicFakeEmbeddings(),
        enabled=True,
    )
    cache.store("What is the WFH policy?", "2 days per week.", lane="faq", corpus_fingerprint="fp")
    set_response_cache(cache)

    with TestClient(ui_server.app) as client:
        st = client.get("/backend-api/cache/stats")
        assert st.status_code == 200
        assert st.json()["entries"] == 1

        slash_stats = client.post("/backend-api/f/conversation", json={"message": "/cache"})
        assert slash_stats.status_code == 200
        assert "entries=1" in slash_stats.text

        slash_clear = client.post("/backend-api/f/conversation", json={"message": "/cache clear"})
        assert slash_clear.status_code == 200
        assert "1 entries removed" in slash_clear.text

        cleared = client.post("/backend-api/cache/clear")
        assert cleared.status_code == 200
        assert cleared.json()["ok"] is True
        assert client.get("/backend-api/cache/stats").json()["entries"] == 0
