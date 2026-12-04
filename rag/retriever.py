"""Goal 1b + Phase 0: Hybrid retriever (Query Transform -> Chroma MMR + BM25Okapi -> RRF -> OpenRouter Rerank -> U-shape reorder)."""

import logging
import re
import threading
from pathlib import Path
from typing import Callable, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from rank_bm25 import BM25Okapi

from config import CHROMA_DIR, GRAPH_PATH, get_embeddings, rerank
from rag.graph_store import KnowledgeGraphStore
from rag.guardrails import check_input_guardrail
from rag.ingest import COLLECTION_NAME
from rag.query_transform import QueryTransformer, TransformMode

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that indexes both VPN-403 and VPN + 403."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


def rrf_fuse_lists(
    ranked_lists: list[list[Document]],
    k: int = 60,
    top_k: int = 12,
) -> list[Document]:
    """Fuse any number of ranked document lists by stable metadata['chunk_id'] via RRF."""
    scores: dict[str, float] = {}
    doc_by_id: dict[str, Document] = {}

    for docs in ranked_lists:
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


def rrf_fuse(
    vector_docs: list[Document],
    bm25_docs: list[Document],
    k: int = 60,
    top_k: int = 10,
) -> list[Document]:
    """Fuse vector and BM25 ranked lists via Reciprocal Rank Fusion."""
    return rrf_fuse_lists([vector_docs, bm25_docs], k=k, top_k=top_k)


def reorder_lost_in_middle(docs: list[Document]) -> list[Document]:
    """Place highest-ranked chunks at context edges ([1, 3, ..., 4, 2])."""
    if len(docs) <= 2:
        return list(docs)
    front = docs[0::2]
    back = list(reversed(docs[1::2]))
    return front + back


class PolicyRetriever:
    """Lazy hybrid retriever over persisted Chroma chunks + in-memory BM25Okapi."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        embedding_fn=None,
        rerank_fn: Optional[Callable[[str, list[str], int], list[dict]]] = None,
        min_score: float = 0.038,
        transform_mode: Optional[TransformMode] = None,
        transformer: Optional[QueryTransformer] = None,
        apply_lost_in_middle: bool = True,
        graph_path: Optional[Path] = None,
        use_graph: bool = True,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self._embedding_fn = embedding_fn
        self._active_embedding_fn = embedding_fn
        self._rerank_fn = rerank_fn or rerank
        self.min_score = min_score
        self.apply_lost_in_middle = apply_lost_in_middle
        self.use_graph = use_graph
        self._graph_path = (
            Path(graph_path)
            if graph_path is not None
            else (
                GRAPH_PATH
                if self.persist_dir.resolve() == CHROMA_DIR.resolve()
                else self.persist_dir.parent / "graph.json"
            )
        )

        if transformer is not None:
            self._transformer = transformer
        else:
            # Keep injected offline HashEmbeddings runs transform-free unless overridden.
            resolved_mode: TransformMode = (
                transform_mode
                if transform_mode is not None
                else ("none" if embedding_fn is not None else "multi_query")
            )
            self._transformer = QueryTransformer(mode=resolved_mode)

        self._vector_store: Optional[Chroma] = None
        self._docs: list[Document] = []
        self._doc_by_id: dict[str, Document] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._graph_store: Optional[KnowledgeGraphStore] = None
        self._load_lock = threading.Lock()
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            emb = self._embedding_fn or get_embeddings()
            self._active_embedding_fn = emb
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
            self._doc_by_id = {
                str(doc.metadata.get("chunk_id")): doc
                for doc in self._docs
                if doc.metadata.get("chunk_id")
            }
            if self._docs:
                corpus_tokens = [tokenize(doc.page_content) for doc in self._docs]
                self._bm25 = BM25Okapi(corpus_tokens)
            if self.use_graph and self._graph_path.exists():
                try:
                    self._graph_store = KnowledgeGraphStore.load(self._graph_path)
                except Exception as exc:  # noqa: BLE001 - degrade gracefully if graph JSON is invalid
                    logger.warning("Failed to load GraphRAG store %s (%s); continuing without graph", self._graph_path, exc)
                    self._graph_store = None
            self._loaded = True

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
        transform_mode: Optional[TransformMode] = None,
    ) -> list[Document]:
        """Run Query Transform -> batched Chroma MMR + BM25 -> RRF -> Rerank -> U-shape reorder."""
        if not query or not query.strip():
            return []
        self._ensure_loaded()
        if not self._docs or self._vector_store is None or self._active_embedding_fn is None:
            return []

        available = sum(
            1 for doc in self._docs if source is None or doc.metadata.get("source") == source
        )
        if available == 0:
            return []

        effective_fetch_k = min(fetch_k, available)
        effective_vector_k = min(vector_k, effective_fetch_k)
        chroma_filter = {"source": source} if source else None

        tr = self._transformer.transform(query, mode=transform_mode)
        dense_queries = list(tr.search_queries) + list(tr.dense_extra_queries)
        bm25_queries = list(tr.search_queries)
        if not dense_queries:
            return []

        vectors = self._active_embedding_fn.embed_documents(dense_queries)
        ranked_lists: list[list[Document]] = []
        for vec in vectors:
            ranked_lists.append(
                self._vector_store.max_marginal_relevance_search_by_vector(
                    vec,
                    k=effective_vector_k,
                    fetch_k=effective_fetch_k,
                    lambda_mult=0.6,
                    filter=chroma_filter,
                )
            )
        for bq in bm25_queries:
            ranked_lists.append(self._bm25_search(bq, source=source, k=bm25_k))

        graph_matched_entities: list[str] = []
        if self.use_graph and self._graph_store is not None:
            graph_res = self._graph_store.query_graph(
                query,
                source=source,
                max_hops=2,
                max_chunks=bm25_k,
            )
            graph_matched_entities = graph_res.matched_entities
            graph_docs = [
                self._doc_by_id[cid] for cid in graph_res.chunk_ids if cid in self._doc_by_id
            ]
            if graph_docs:
                ranked_lists.append(graph_docs)

        fused = rrf_fuse_lists(ranked_lists, top_k=max(12, top_n * 3))
        if not fused:
            return []

        def _attach_graph_metadata(meta: dict) -> None:
            if not (self.use_graph and self._graph_store is not None):
                return
            cid = str(meta.get("chunk_id", ""))
            rels = self._graph_store.relations_for_chunks([cid], limit=4) if cid else []
            if rels:
                meta["graph_relations"] = rels
            if graph_matched_entities:
                meta["graph_matched_entities"] = graph_matched_entities

        try:
            # Always score against the original user query so variants cannot cause OOS drift.
            ranked = self._rerank_fn(
                query,
                [doc.page_content for doc in fused],
                top_n,
            )
            if ranked:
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
                        meta["transform_mode"] = tr.mode_used
                        meta["expanded_query_count"] = len(dense_queries)
                        _attach_graph_metadata(meta)
                        reranked_docs.append(
                            Document(page_content=fused[idx].page_content, metadata=meta)
                        )
                if not reranked_docs:
                    logger.info(
                        "Rerank filtered all %d candidates below min_score=%.4f for query %r (OOS)",
                        len(ranked),
                        threshold,
                        query[:120],
                    )
                    return []
                return (
                    reorder_lost_in_middle(reranked_docs)
                    if self.apply_lost_in_middle
                    else reranked_docs
                )

            logger.warning(
                "Reranker returned empty results for query %r (%d candidates); falling back to RRF top-%d",
                query[:120],
                len(fused),
                top_n,
            )
        except Exception as exc:  # noqa: BLE001 - log degradation explicitly before RRF fallback
            logger.warning(
                "Rerank failed (%s: %s) for query %r; falling back to RRF top-%d",
                type(exc).__name__,
                exc,
                query[:120],
                top_n,
            )

        fallback_docs: list[Document] = []
        for doc in fused[:top_n]:
            meta = dict(doc.metadata)
            meta["rank_method"] = "rrf_fallback"
            meta["transform_mode"] = tr.mode_used
            meta["expanded_query_count"] = len(dense_queries)
            _attach_graph_metadata(meta)
            fallback_docs.append(Document(page_content=doc.page_content, metadata=meta))
        return (
            reorder_lost_in_middle(fallback_docs)
            if self.apply_lost_in_middle
            else fallback_docs
        )


_DEFAULT_RETRIEVER: Optional[PolicyRetriever] = None
_RETRIEVER_LOCK = threading.Lock()


def get_retriever() -> PolicyRetriever:
    global _DEFAULT_RETRIEVER
    with _RETRIEVER_LOCK:
        if _DEFAULT_RETRIEVER is None:
            _DEFAULT_RETRIEVER = PolicyRetriever()
        return _DEFAULT_RETRIEVER


def reset_retriever() -> None:
    """Clear the cached retriever so BM25 reloads from Chroma on next query."""
    global _DEFAULT_RETRIEVER
    with _RETRIEVER_LOCK:
        _DEFAULT_RETRIEVER = None


@tool
def search_policies(query: str, source: Optional[str] = None) -> str:
    """Search internal FPT documents (HR policies, IT security policies, and the FPT Corporation in Japan case study PDF).

    Pass concise search keywords (for example, "intern WFH approval HR-02",
    "GlobalProtect error VPN-403", or "FPT Corporation founded 1988 Japan revenue").
    Optionally filter by exact filename via `source`.
    """
    guard = check_input_guardrail(query)
    if not guard.allowed:
        if guard.reason == "empty_query":
            return "No relevant FPT policy documents found for an empty query."
        return f"GUARDRAIL BLOCKED ({guard.reason}): {guard.user_message}"

    try:
        docs = get_retriever().retrieve(guard.cleaned_query, source=source, top_n=4)
    except Exception as exc:  # noqa: BLE001 - report observation into context
        return f"TOOL ERROR (search_policies): {type(exc).__name__}: {exc}"

    if not docs:
        return "No relevant FPT policy documents found for that query."

    blocks: list[str] = []
    graph_links: list[str] = []
    seen_links: set[str] = set()
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        score = float(meta.get("rerank_score", meta.get("rrf_score", 0.0)))
        header = (
            f"[{i}] [source={meta.get('source', 'unknown')} | "
            f"section={meta.get('section', 'General')} | "
            f"modality={meta.get('modality', 'text')} | "
            f"chunk_id={meta.get('chunk_id', '')} | "
            f"score={score:.3f}]"
        )
        blocks.append(f"{header}\n{doc.page_content}")
        for rel in meta.get("graph_relations") or ():
            if rel not in seen_links and len(graph_links) < 6:
                seen_links.add(rel)
                graph_links.append(rel)
    if graph_links:
        blocks.append("[Knowledge Graph Links]\n" + "\n".join(f"- {line}" for line in graph_links))
    return "\n\n".join(blocks)
