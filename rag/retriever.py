"""Goal 1b: Hybrid retriever (Chroma MMR + BM25Okapi + RRF + OpenRouter Rerank)."""

import re
from pathlib import Path
from typing import Callable, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, get_embeddings, rerank
from rag.ingest import COLLECTION_NAME

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that indexes both VPN-403 and VPN + 403."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


def rrf_fuse(
    vector_docs: list[Document],
    bm25_docs: list[Document],
    k: int = 60,
    top_k: int = 10,
) -> list[Document]:
    """Fuse ranked lists by stable metadata['chunk_id'] using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}

    for docs in (vector_docs, bm25_docs):
        for rank, doc in enumerate(docs, start=1):
            cid = str(doc.metadata.get("chunk_id") or doc.page_content[:100])
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in doc_by_id:
                doc_by_id[cid] = doc

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    fused: list[Document] = []
    for cid, score in ranked[:top_k]:
        orig = doc_by_id[cid]
        meta = dict(orig.metadata)
        meta["rrf_score"] = round(score, 6)
        fused.append(Document(page_content=orig.page_content, metadata=meta))
    return fused


class PolicyRetriever:
    """Lazy hybrid retriever over persisted Chroma chunks + in-memory BM25Okapi."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        embedding_fn=None,
        rerank_fn: Optional[Callable[[str, list[str], int], list[dict]]] = None,
        min_score: float = 0.038,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self._embedding_fn = embedding_fn
        self._rerank_fn = rerank_fn or rerank
        self.min_score = min_score
        self._vector_store: Optional[Chroma] = None
        self._docs: list[Document] = []
        self._bm25: Optional[BM25Okapi] = None

    def _ensure_loaded(self) -> None:
        if self._vector_store is not None:
            return
        emb = self._embedding_fn or get_embeddings()
        self._vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(self.persist_dir),
            embedding_function=emb,
            collection_metadata={"hnsw:space": "cosine"},
        )
        raw = self._vector_store.get(include=["documents", "metadatas"])
        texts = raw.get("documents") or []
        metas = raw.get("metadatas") or [{} for _ in texts]
        self._docs = [
            Document(page_content=text, metadata=dict(meta or {}))
            for text, meta in zip(texts, metas)
        ]
        if self._docs:
            corpus_tokens = [tokenize(doc.page_content) for doc in self._docs]
            self._bm25 = BM25Okapi(corpus_tokens)

    def _bm25_search(self, query: str, source: Optional[str], k: int) -> list[Document]:
        if not self._bm25 or not self._docs or k <= 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        scored_indices = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if score > 0 and (source is None or self._docs[idx].metadata.get("source") == source)
        ]
        scored_indices.sort(key=lambda pair: pair[1], reverse=True)
        return [self._docs[idx] for idx, _ in scored_indices[:k]]

    def retrieve(
        self,
        query: str,
        source: Optional[str] = None,
        top_n: int = 4,
        vector_k: int = 8,
        bm25_k: int = 8,
        fetch_k: int = 20,
        min_score: Optional[float] = None,
    ) -> list[Document]:
        """Run Chroma MMR + BM25 -> RRF -> OpenRouter rerank (with RRF fallback)."""
        if not query or not query.strip():
            return []
        self._ensure_loaded()
        if not self._docs or self._vector_store is None:
            return []

        available = sum(
            1 for doc in self._docs if source is None or doc.metadata.get("source") == source
        )
        if available == 0:
            return []

        effective_fetch_k = min(fetch_k, available)
        effective_vector_k = min(vector_k, effective_fetch_k)
        chroma_filter = {"source": source} if source else None

        vector_docs = self._vector_store.max_marginal_relevance_search(
            query,
            k=effective_vector_k,
            fetch_k=effective_fetch_k,
            lambda_mult=0.6,
            filter=chroma_filter,
        )
        bm25_docs = self._bm25_search(query, source=source, k=bm25_k)
        fused = rrf_fuse(vector_docs, bm25_docs, top_k=max(10, top_n * 2))
        if not fused:
            return []

        try:
            ranked = self._rerank_fn(
                query,
                [doc.page_content for doc in fused],
                top_n,
            )
            ranked_sorted = sorted(
                ranked,
                key=lambda item: float(item.get("relevance_score", 0.0)),
                reverse=True,
            )
            threshold = self.min_score if min_score is None else min_score
            reranked_docs: list[Document] = []
            for item in ranked_sorted[:top_n]:
                idx = item.get("index")
                score = float(item.get("relevance_score", 0.0))
                if isinstance(idx, int) and 0 <= idx < len(fused) and score >= threshold:
                    meta = dict(fused[idx].metadata)
                    meta["rerank_score"] = score
                    meta["rank_method"] = "rerank"
                    reranked_docs.append(
                        Document(page_content=fused[idx].page_content, metadata=meta)
                    )
            if ranked:
                return reranked_docs
        except Exception:
            pass

        fallback_docs: list[Document] = []
        for doc in fused[:top_n]:
            meta = dict(doc.metadata)
            meta["rank_method"] = "rrf_fallback"
            fallback_docs.append(Document(page_content=doc.page_content, metadata=meta))
        return fallback_docs


_DEFAULT_RETRIEVER: Optional[PolicyRetriever] = None


def get_retriever() -> PolicyRetriever:
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = PolicyRetriever()
    return _DEFAULT_RETRIEVER


def reset_retriever() -> None:
    """Clear the cached retriever so BM25 reloads from Chroma on next query."""
    global _DEFAULT_RETRIEVER
    _DEFAULT_RETRIEVER = None


@tool
def search_policies(query: str, source: Optional[str] = None) -> str:
    """Search internal FPT documents (HR policies, IT security policies, and the FPT Corporation in Japan case study PDF).

    Pass concise search keywords (for example, "intern WFH approval HR-02",
    "GlobalProtect error VPN-403", or "FPT Corporation founded 1988 Japan revenue").
    Optionally filter by exact filename via `source`.
    """
    if not query or not query.strip():
        return "No relevant FPT policy documents found for an empty query."
    try:
        docs = get_retriever().retrieve(query, source=source, top_n=4)
    except Exception as exc:  # noqa: BLE001 - report observation into context
        return f"TOOL ERROR (search_policies): {type(exc).__name__}: {exc}"

    if not docs:
        return "No relevant FPT policy documents found for that query."

    blocks: list[str] = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        score = float(meta.get("rerank_score", meta.get("rrf_score", 0.0)))
        header = (
            f"[{i}] [source={meta.get('source', 'unknown')} | "
            f"section={meta.get('section', 'General')} | "
            f"chunk_id={meta.get('chunk_id', '')} | "
            f"score={score:.3f}]"
        )
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)
