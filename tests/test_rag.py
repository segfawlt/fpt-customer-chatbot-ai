"""Offline deterministic unit tests for Goal 1a/1b RAG components."""

import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import DATA_DIR
from rag import retriever as retriever_mod
from rag.ingest import _clean_pdf_text, build_vector_store, chunk_documents, load_policy_files
from rag.retriever import PolicyRetriever, rrf_fuse, search_policies, tokenize


class HashEmbeddings(Embeddings):
    """Deterministic 64-dim bag-of-tokens embedding for offline unit tests."""

    dim = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_tokenize_hyphenated_codes():
    tokens = tokenize("Error VPN-403, HR-02, and FIN-04")
    assert "vpn-403" in tokens
    assert "vpn" in tokens
    assert "403" in tokens
    assert "hr-02" in tokens
    assert "hr" in tokens
    assert "02" in tokens
    assert "fin-04" in tokens


def test_rrf_fuses_by_chunk_id_not_object_id():
    # Two distinct Document instances representing the same chunk_id should combine scores.
    vec_doc_only = Document(page_content="only vec", metadata={"chunk_id": "hr.md:0"})
    shared_vec = Document(page_content="shared", metadata={"chunk_id": "hr.md:1"})
    shared_bm25 = Document(page_content="shared", metadata={"chunk_id": "hr.md:1"})
    bm25_doc_only = Document(page_content="only bm25", metadata={"chunk_id": "hr.md:2"})

    assert id(shared_vec) != id(shared_bm25)

    fused = rrf_fuse(
        vector_docs=[vec_doc_only, shared_vec],
        bm25_docs=[bm25_doc_only, shared_bm25],
        k=60,
        top_k=3,
    )
    assert fused[0].metadata["chunk_id"] == "hr.md:1"
    expected_consensus = round(2.0 / 62.0, 6)
    assert fused[0].metadata["rrf_score"] == expected_consensus


def test_retriever_falls_back_to_rrf_when_rerank_fails(tmp_path):
    emb = HashEmbeddings()
    persist_dir = tmp_path / "chroma"
    build_vector_store(data_dir=DATA_DIR, persist_dir=persist_dir, embedding_fn=emb, reset=True)

    def failing_rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
        raise RuntimeError("429 free tier rate limit")

    retriever = PolicyRetriever(
        persist_dir=persist_dir,
        embedding_fn=emb,
        rerank_fn=failing_rerank,
    )
    docs = retriever.retrieve("GlobalProtect error VPN-403", top_n=4)
    assert len(docs) > 0
    assert all(doc.metadata["rank_method"] == "rrf_fallback" for doc in docs)
    assert any("VPN-403" in doc.page_content for doc in docs)


def test_ingest_reset_is_idempotent(tmp_path):
    emb = HashEmbeddings()
    persist_dir = tmp_path / "chroma"

    raw_docs = load_policy_files(DATA_DIR)
    expected_count = len(chunk_documents(raw_docs))
    assert expected_count > 0

    store1 = build_vector_store(
        data_dir=DATA_DIR, persist_dir=persist_dir, embedding_fn=emb, reset=True
    )
    assert len(store1.get()["ids"]) == expected_count

    store2 = build_vector_store(
        data_dir=DATA_DIR, persist_dir=persist_dir, embedding_fn=emb, reset=True
    )
    assert len(store2.get()["ids"]) == expected_count


def test_search_policies_handles_empty_query_gracefully(monkeypatch):
    class NeverCalledRetriever:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("Retriever must not run on empty query")

    monkeypatch.setattr(retriever_mod, "_DEFAULT_RETRIEVER", NeverCalledRetriever())
    result = search_policies.invoke({"query": "   "})
    assert "empty query" in result.lower()


def test_multi_file_source_filter_isolates_document(tmp_path):
    emb = HashEmbeddings()
    persist_dir = tmp_path / "chroma"
    build_vector_store(data_dir=DATA_DIR, persist_dir=persist_dir, embedding_fn=emb, reset=True)

    def identity_rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
        return [
            {"index": i, "relevance_score": max(0.1, 1.0 - i * 0.1)}
            for i in range(min(top_n, len(documents)))
        ]

    retriever = PolicyRetriever(
        persist_dir=persist_dir,
        embedding_fn=emb,
        rerank_fn=identity_rerank,
    )
    docs = retriever.retrieve(
        "leave policy", source="fpt_it_security_policy.md", top_n=4
    )
    assert len(docs) > 0
    assert all(doc.metadata["source"] == "fpt_it_security_policy.md" for doc in docs)
    assert all(doc.metadata["rank_method"] == "rerank" for doc in docs)


def test_retriever_min_score_filters_out_of_scope_without_rrf_fallback(tmp_path):
    emb = HashEmbeddings()
    persist_dir = tmp_path / "chroma"
    build_vector_store(data_dir=DATA_DIR, persist_dir=persist_dir, embedding_fn=emb, reset=True)

    def low_score_rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
        return [
            {"index": i, "relevance_score": 0.02 - i * 0.002}
            for i in range(min(top_n, len(documents)))
        ]

    retriever = PolicyRetriever(
        persist_dir=persist_dir,
        embedding_fn=emb,
        rerank_fn=low_score_rerank,
        min_score=0.038,
    )
    docs = retriever.retrieve("gym membership reimbursement", top_n=4)
    assert docs == []


def test_load_policy_files_supports_txt(tmp_path):
    (tmp_path / "parking.txt").write_text(
        "Basement B2 parking permits require badge registration at reception.",
        encoding="utf-8",
    )
    (tmp_path / "office.md").write_text(
        "# Office Guide\n\n## Cafeteria\nLunch is served from 11:30 to 13:30.",
        encoding="utf-8",
    )
    (tmp_path / "ignored.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")

    docs = load_policy_files(tmp_path)
    chunks = chunk_documents(docs)
    sources = [c.metadata["source"] for c in chunks]

    assert "parking.txt" in sources
    assert "office.md" in sources
    assert "ignored.csv" not in sources

    txt_chunk = next(c for c in chunks if c.metadata["source"] == "parking.txt")
    assert txt_chunk.metadata["section"] == "Full Text"
    assert txt_chunk.metadata["chunk_id"] == "parking.txt:0"
    assert txt_chunk.page_content.startswith("[parking.txt > Full Text]\n")


def test_clean_pdf_text_collapses_word_per_line_artifacts():
    raw = "Final\n \nAssignment\n \n|\n \nFPT\n \nCorporation"
    assert _clean_pdf_text(raw) == "Final Assignment | FPT Corporation"


def test_rag_eval_json_schema():
    """Golden cases stay well-formed: required keys present, and every
    expected_sources entry names a real file in data/ (else the live eval
    could never hit)."""
    eval_path = Path(__file__).resolve().parents[1] / "tests" / "rag_eval.json"
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    required = {"id", "category", "query", "expected_sources", "expected_terms", "should_refuse"}
    data_files = {p.name for p in DATA_DIR.iterdir()}

    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        for key in required:
            assert key in case, f"{case.get('id', '?')}: missing key {key!r}"
        for source in case["expected_sources"]:
            assert source in data_files, f"{case['id']}: source {source!r} not in data/"
