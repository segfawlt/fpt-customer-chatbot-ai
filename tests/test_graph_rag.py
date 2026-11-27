"""Offline deterministic tests for Phase 2 Local GraphRAG."""

import hashlib
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import rag.retriever as retriever_mod
from rag.graph_extract import extract_chunk_deterministic, extract_section_llm_enrichment
from rag.graph_store import KnowledgeGraphStore
from rag.ingest import build_vector_store, chunk_documents, load_policy_files
from rag.retriever import PolicyRetriever, search_policies


class HashEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 32
        for word in text.lower().split():
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            vec[h % 32] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_deterministic_extraction_captures_hr_and_it_entities():
    hr_chunk = Document(
        page_content=(
            "[fpt_hr_policy.md > 3. Work From Home (WFH) Policy]\n"
            "Interns and employees in probation period require Delivery Manager approval "
            "via form HR-02 submitted 24 hours in advance."
        ),
        metadata={"source": "fpt_hr_policy.md", "section": "3. Work From Home (WFH) Policy", "chunk_id": "fpt_hr_policy.md:2"},
    )
    it_chunk = Document(
        page_content=(
            "[fpt_it_security_policy.md > 2. VPN & Remote Network Access]\n"
            "If GlobalProtect VPN displays VPN-403, restart GlobalProtect or contact IT Helpdesk."
        ),
        metadata={"source": "fpt_it_security_policy.md", "section": "2. VPN & Remote Network Access", "chunk_id": "fpt_it_security_policy.md:1"},
    )

    hr_ext = extract_chunk_deterministic(hr_chunk)
    hr_labels = {n.label for n in hr_ext.nodes}
    assert {"Intern", "Probationary Staff", "Delivery Manager", "HR-02", "24 hours"} <= hr_labels
    assert any(e.relation == "USES_OR_SUBJECT_TO" for e in hr_ext.edges)

    it_ext = extract_chunk_deterministic(it_chunk)
    it_labels = {n.label for n in it_ext.nodes}
    assert {"GlobalProtect VPN", "VPN-403", "IT Helpdesk"} <= it_labels


def test_graph_save_load_roundtrip_and_cross_section_query(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "fpt_hr_policy.md").write_text(
        "# HR Handbook\n\n"
        "## 2. Annual Leave\n"
        "Interns accrue 1 day leave and submit form HR-01 for 3 days.\n\n"
        "## 3. WFH Policy\n"
        "Interns need Delivery Manager approval via form HR-02 24 hours ahead.\n",
        encoding="utf-8",
    )

    chunks = chunk_documents(load_policy_files(data_dir))
    store = KnowledgeGraphStore.build_from_chunks(chunks)
    graph_file = tmp_path / "graph.json"
    store.save(graph_file)

    reloaded = KnowledgeGraphStore.load(graph_file)
    assert reloaded.stats() == store.stats()

    res = reloaded.query_graph("Which forms apply to interns?")
    assert len(res.chunk_ids) >= 2
    assert any("Intern" in ent for ent in res.matched_entities)
    assert any("HR-01" in t or "HR-02" in t for t in res.triples)


def test_graph_generic_oos_guard_blocks_unrelated_queries(tmp_path):
    chunk = Document(
        page_content="Full-time employees get 15 days annual leave under FPT Software policy.",
        metadata={"source": "fpt_hr_policy.md", "section": "Annual Leave", "chunk_id": "fpt_hr_policy.md:0"},
    )
    store = KnowledgeGraphStore.build_from_chunks([chunk])

    assert store.query_graph("What is the weather in Tokyo tomorrow?").chunk_ids == []
    assert store.query_graph("Tell me a general FPT policy about office pets").chunk_ids == []


def test_retriever_integrates_graph_preserves_oos_gate_and_formats_links(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "storage" / "chroma"
    data_dir.mkdir()
    (data_dir / "fpt_hr_policy.md").write_text(
        "# HR\n\n## WFH\nInterns submit form HR-02 with Delivery Manager approval.\n",
        encoding="utf-8",
    )

    build_vector_store(data_dir, chroma_dir, embedding_fn=HashEmbeddings(), reset=True)
    assert (tmp_path / "storage" / "graph.json").exists()

    def fake_rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
        # Score high for HR/WFH query, low for OOS pet/weather queries.
        is_oos = "weather" in query.lower() or "pet" in query.lower()
        score = 0.005 if is_oos else 0.25
        return [{"index": i, "relevance_score": score} for i in range(min(top_n, len(documents)))]

    retriever = PolicyRetriever(
        persist_dir=chroma_dir,
        embedding_fn=HashEmbeddings(),
        rerank_fn=fake_rerank,
        min_score=0.038,
    )

    docs = retriever.retrieve("What form do interns submit for WFH?")
    assert len(docs) == 1
    assert docs[0].metadata.get("graph_relations")
    assert retriever.retrieve("What is the weather in Tokyo?") == []

    monkeypatch.setattr(retriever_mod, "_DEFAULT_RETRIEVER", retriever)
    tool_output = search_policies.invoke({"query": "intern WFH form HR-02"})
    assert "[Knowledge Graph Links]" in tool_output


def test_tier2_llm_enrichment_caches_and_falls_back_cleanly(tmp_path, caplog):
    cache_dir = tmp_path / "graph_cache"
    calls = {"count": 0}

    def ok_llm(_prompt: str) -> str:
        calls["count"] += 1
        return '{"triples": [{"subject": "Intern", "subject_type": "Stakeholder", "relation": "REQUIRES", "object": "HR-02", "object_type": "Reference"}]}'

    ext1 = extract_section_llm_enrichment(
        "fpt_hr_policy.md", "WFH", "Intern WFH rule", "fpt_hr_policy.md:0", cache_dir=cache_dir, llm_fn=ok_llm
    )
    ext2 = extract_section_llm_enrichment(
        "fpt_hr_policy.md", "WFH", "Intern WFH rule", "fpt_hr_policy.md:0", cache_dir=cache_dir, llm_fn=ok_llm
    )
    assert calls["count"] == 1
    assert len(ext1.edges) == 1 and len(ext2.edges) == 1

    def failing_llm(_prompt: str) -> str:
        raise RuntimeError("rate limit 429")

    with caplog.at_level(logging.WARNING, logger="rag.graph_extract"):
        fallback = extract_section_llm_enrichment(
            "fpt_hr_policy.md", "Other", "Different text", "fpt_hr_policy.md:1", cache_dir=cache_dir, llm_fn=failing_llm
        )
    assert fallback.nodes == [] and fallback.edges == []
    assert any("Graph LLM enrichment failed" in rec.message for rec in caplog.records)
