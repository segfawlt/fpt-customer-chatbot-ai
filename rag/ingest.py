"""Goal 1a: Multi-file policy ingestion into local Chroma.

Supports .md (section-header aware), .pdf (page-aware via pypdf), and .txt
files placed in data/. Every chunk receives a deterministic chunk_id and a
[source > section] context prefix so embeddings and BM25 share the same scope.
"""

import re
from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

from config import CHROMA_DIR, DATA_DIR, get_embeddings

COLLECTION_NAME = "fpt_policies"
SUPPORTED_EXTENSIONS = (".md", ".pdf", ".txt")
_HEADER_SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)


def _clean_pdf_text(raw: str) -> str:
    """Normalize word-per-line PDF extraction artifacts while preserving paragraph breaks."""
    text = re.sub(r"\n \n(?! )", " ", raw)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _format_md_section(metadata: dict) -> str:
    parts = [metadata.get(key) for key in ("h1", "h2", "h3") if metadata.get(key)]
    return " > ".join(parts) if parts else "General"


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
                metadata={"source": path.name, "section": _format_md_section(doc.metadata)},
            )
            for doc in sections
            if doc.page_content.strip()
        ]
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs: list[Document] = []
        for idx, page in enumerate(reader.pages):
            text = _clean_pdf_text(page.extract_text() or "")
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "section": f"p.{idx + 1}"},
                    )
                )
        return docs
    if suffix == ".txt":
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        return [Document(page_content=text, metadata={"source": path.name, "section": "Full Text"})]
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
    """Split documents recursively and attach chunk_id + contextual [source > section] header."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )
    split_docs = splitter.split_documents(docs)
    counts: Counter[str] = Counter()
    chunks: list[Document] = []
    for doc in split_docs:
        text = doc.page_content.lstrip().strip()
        if not text:
            continue
        source = str(doc.metadata.get("source", "unknown"))
        section = str(doc.metadata.get("section", "General"))
        chunk_id = f"{source}:{counts[source]}"
        counts[source] += 1
        prefix = f"[{source} > {section}]"
        if not text.startswith(prefix):
            text = f"{prefix}\n{text}"
        chunks.append(
            Document(
                page_content=text,
                metadata={"source": source, "section": section, "chunk_id": chunk_id},
            )
        )
    return chunks


def _open_chroma(persist_dir: Path, embedding_fn) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(persist_dir),
        embedding_function=embedding_fn,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_vector_store(
    data_dir: Path = DATA_DIR,
    persist_dir: Path = CHROMA_DIR,
    embedding_fn=None,
    reset: bool = True,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> Chroma:
    """Ingest policy files into local Chroma (idempotent when reset=True)."""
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
    return vector_store


def summarize_chunks(chunks: list[Document]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for chunk in chunks:
        counts[str(chunk.metadata.get("source", "unknown"))] += 1
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    raw_docs = load_policy_files(DATA_DIR)
    chunks = chunk_documents(raw_docs)
    per_file = summarize_chunks(chunks)
    build_vector_store(DATA_DIR, CHROMA_DIR, reset=True)
    print(f"Ingested {len(chunks)} chunks from {len(per_file)} files into {CHROMA_DIR}:")
    for name, count in per_file.items():
        print(f"  - {name}: {count} chunks")
