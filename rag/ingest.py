"""Goal 1a: Multi-file policy ingestion into local Chroma.

Supports .md (section-header aware), .pdf (page-aware via pypdf), and .txt
files placed in data/. Every chunk receives a deterministic chunk_id and a
[source > section] context prefix so embeddings and BM25 share the same scope.
"""

import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

from config import CHROMA_DIR, DATA_DIR, GRAPH_PATH, get_embeddings
from rag.graph_store import KnowledgeGraphStore
from rag.multimodal import (
    IMAGE_EXTENSIONS,
    clean_extracted_text,
    extract_pdf_multimodal,
    load_image_file,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "fpt_policies"
SUPPORTED_EXTENSIONS = (".md", ".pdf", ".txt", *IMAGE_EXTENSIONS)
_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)


def _clean_pdf_text(raw: str) -> str:
    """Normalize word-per-line PDF extraction artifacts while preserving paragraph breaks."""
    return clean_extracted_text(raw)


def _format_md_section(metadata: dict) -> str:
    parts = [metadata.get(key) for key in ("h1", "h2", "h3") if metadata.get(key)]
    return " > ".join(parts) if parts else "General"


def _load_pdf_fallback_pypdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    docs: list[Document] = []
    for idx, page in enumerate(reader.pages):
        text = _clean_pdf_text(page.extract_text() or "")
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "section": f"p.{idx + 1}", "modality": "text"},
                )
            )
    return docs


def _load_single_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []
        sections = _HEADER_SPLITTER.split_text(text)
        return [
            Document(
                page_content=doc.page_content.strip(),
                metadata={
                    "source": path.name,
                    "section": _format_md_section(doc.metadata),
                    "modality": "text",
                },
            )
            for doc in sections
            if doc.page_content.strip()
        ]
    if suffix == ".pdf":
        try:
            return extract_pdf_multimodal(path)
        except Exception as exc:  # noqa: BLE001 - fall back to plain pypdf if PyMuPDF fails
            logger.warning("Multimodal PDF load failed for %s (%s); using pypdf fallback", path.name, exc)
            return _load_pdf_fallback_pypdf(path)
    if suffix == ".txt":
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={"source": path.name, "section": "Full Text", "modality": "text"},
            )
        ]
    if suffix in IMAGE_EXTENSIONS:
        return load_image_file(path)
    return []


def load_policy_files(data_dir: Path = DATA_DIR) -> list[Document]:
    """Load all .md, .pdf, and .txt policy files from data_dir."""
    data_path = Path(data_dir)
    if not data_path.exists():
        return []
    docs: list[Document] = []
    files = sorted(
        p for p in data_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for path in files:
        docs.extend(_load_single_file(path))
    return docs


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split documents recursively and attach chunk_id, modality, and [source > section] header."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    split_docs: list[Document] = []
    for doc in docs:
        modality = str(doc.metadata.get("modality", "text"))
        # Preserve intact Markdown tables up to 2x chunk_size so headers stay joined to rows.
        if modality == "table" and len(doc.page_content.strip()) <= chunk_size * 2:
            split_docs.append(doc)
        else:
            split_docs.extend(splitter.split_documents([doc]))

    counts: Counter[str] = Counter()
    chunks: list[Document] = []
    for doc in split_docs:
        text = doc.page_content.lstrip().strip()
        if not text:
            continue
        source = str(doc.metadata.get("source", "unknown"))
        section = str(doc.metadata.get("section", "General"))
        modality = str(doc.metadata.get("modality", "text"))
        chunk_id = f"{source}:{counts[source]}"
        counts[source] += 1
        prefix = f"[{source} > {section}]"
        if not text.startswith(prefix):
            text = f"{prefix}\n{text}"
        meta = {"source": source, "section": section, "modality": modality, "chunk_id": chunk_id}
        if doc.metadata.get("page") is not None:
            meta["page"] = doc.metadata["page"]
        chunks.append(Document(page_content=text, metadata=meta))
    return chunks


def _open_chroma(persist_dir: Path, embedding_fn) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(persist_dir),
        embedding_function=embedding_fn,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_graph_store(
    chunks: list[Document],
    graph_path: Path = GRAPH_PATH,
    use_llm: bool = False,
) -> KnowledgeGraphStore:
    """Extract entities and relations from chunks and persist local knowledge graph JSON."""
    store = KnowledgeGraphStore.build_from_chunks(chunks, use_llm=use_llm)
    store.save(graph_path)
    return store


def build_vector_store(
    data_dir: Path = DATA_DIR,
    persist_dir: Path = CHROMA_DIR,
    embedding_fn=None,
    reset: bool = True,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    graph_path: Optional[Path] = None,
    build_graph: bool = True,
    use_llm_graph: bool = False,
) -> Chroma:
    """Ingest policy files into local Chroma (idempotent when reset=True) and local GraphRAG store."""
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    emb = embedding_fn or get_embeddings()

    raw_docs = load_policy_files(data_dir)
    chunks = chunk_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    vector_store = _open_chroma(persist_path, emb)
    if reset:
        vector_store.delete_collection()
        vector_store = _open_chroma(persist_path, emb)

    if chunks:
        vector_store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
        if build_graph:
            resolved_graph_path = (
                Path(graph_path)
                if graph_path is not None
                else (
                    GRAPH_PATH
                    if persist_path.resolve() == CHROMA_DIR.resolve()
                    else persist_path.parent / "graph.json"
                )
            )
            build_graph_store(chunks, graph_path=resolved_graph_path, use_llm=use_llm_graph)
    if persist_path.resolve() == CHROMA_DIR.resolve():
        try:
            from rag.response_cache import get_response_cache

            get_response_cache().invalidate_lane("faq")
        except Exception as exc:  # noqa: BLE001 - cache invalidation must not break ingest
            logger.warning("Failed to invalidate FAQ response cache after ingest: %s", exc)
    return vector_store


def summarize_chunks(chunks: list[Document]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for chunk in chunks:
        counts[str(chunk.metadata.get("source", "unknown"))] += 1
    return dict(sorted(counts.items()))


def summarize_modalities(chunks: list[Document]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for chunk in chunks:
        counts[str(chunk.metadata.get("modality", "text"))] += 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    use_llm_graph = "--llm-graph" in sys.argv
    raw_docs = load_policy_files(DATA_DIR)
    chunks = chunk_documents(raw_docs)
    per_file = summarize_chunks(chunks)
    per_modality = summarize_modalities(chunks)
    build_vector_store(DATA_DIR, CHROMA_DIR, reset=True, use_llm_graph=use_llm_graph)
    graph_stats = KnowledgeGraphStore.load(GRAPH_PATH).stats() if GRAPH_PATH.exists() else {}
    print(f"Ingested {len(chunks)} chunks from {len(per_file)} files into {CHROMA_DIR}:")
    for name, count in per_file.items():
        print(f"  - {name}: {count} chunks")
    print(f"Modalities: {per_modality}")
    if graph_stats:
        print(
            f"Graph: {graph_stats['nodes']} nodes, {graph_stats['edges']} edges -> {GRAPH_PATH}"
        )
