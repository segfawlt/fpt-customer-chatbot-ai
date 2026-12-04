"""Offline deterministic unit tests for Phase 1 Lean Multimodal RAG ingestion."""

import hashlib
import io
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pymupdf
from PIL import Image, ImageDraw

from rag import ingest as ingest_mod
from rag.ingest import build_vector_store, chunk_documents
from rag.multimodal import extract_pdf_multimodal, load_image_file
from rag.retriever import PolicyRetriever
from tests.test_rag import HashEmbeddings


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int], text: str = "") -> bytes:
    img = Image.new("RGB", (width, height), color)
    if text:
        ImageDraw.Draw(img).text((12, max(8, height // 3)), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_pdf_extracts_markdown_table_with_modality_table(tmp_path):
    pdf_path = tmp_path / "travel_caps.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 35), "FPT Software Domestic Business Travel Caps")
    page.draw_rect(pymupdf.Rect(50, 50, 420, 110))
    page.draw_line((50, 70), (420, 70))
    page.draw_line((50, 90), (420, 90))
    page.draw_line((170, 50), (170, 110))
    page.draw_line((295, 50), (295, 110))
    headers = [("Role", 60), ("Meal Cap", 180), ("Hotel Cap", 305)]
    row1 = [("Staff", 60), ("350,000 VND", 180), ("1,500,000 VND", 305)]
    row2 = [("Manager", 60), ("500,000 VND", 180), ("2,000,000 VND", 305)]
    for label, x in headers:
        page.insert_text((x, 65), label)
    for label, x in row1:
        page.insert_text((x, 85), label)
    for label, x in row2:
        page.insert_text((x, 105), label)
    doc.save(str(pdf_path))
    doc.close()

    ocr_calls: list[int] = []
    extracted = extract_pdf_multimodal(
        pdf_path,
        cache_dir=tmp_path / "cache",
        ocr_fn=lambda img: (ocr_calls.append(len(img)) or "unexpected ocr"),
        enable_vlm=False,
        enable_ocr=True,
    )
    tables = [d for d in extracted if d.metadata.get("modality") == "table"]
    texts = [d for d in extracted if d.metadata.get("modality") == "text"]
    assert len(tables) == 1
    assert "| Role | Meal Cap | Hotel Cap |" in tables[0].page_content
    assert "350,000 VND" in tables[0].page_content
    assert len(texts) == 1
    assert "FPT Software Domestic Business Travel Caps" in texts[0].page_content
    for cell_val in ("350,000 VND", "500,000 VND", "1,500,000 VND", "2,000,000 VND"):
        assert cell_val not in texts[0].page_content
    assert ocr_calls == []

    chunks = chunk_documents(extracted, chunk_size=120, chunk_overlap=20)
    table_chunks = [c for c in chunks if c.metadata.get("modality") == "table"]
    # Table < 2x chunk_size (240 chars) stays intact as a single chunk.
    assert len(table_chunks) == 1
    assert table_chunks[0].metadata["chunk_id"] == "travel_caps.pdf:0"


def test_pdf_table_only_page_does_not_trigger_scanned_ocr(tmp_path):
    pdf_path = tmp_path / "table_only.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(50, 50, 320, 110))
    page.draw_line((50, 80), (320, 80))
    page.draw_line((185, 50), (185, 110))
    page.insert_text((60, 70), "Code")
    page.insert_text((195, 70), "Rule")
    page.insert_text((60, 100), "HR-01")
    page.insert_text((195, 100), "Annual leave")
    doc.save(str(pdf_path))
    doc.close()

    ocr_calls: list[int] = []
    extracted = extract_pdf_multimodal(
        pdf_path,
        cache_dir=tmp_path / "cache",
        ocr_fn=lambda img: (ocr_calls.append(len(img)) or "HR-01 Annual leave"),
        enable_vlm=False,
        enable_ocr=True,
    )
    assert len([d for d in extracted if d.metadata.get("modality") == "table"]) == 1
    assert [d for d in extracted if d.metadata.get("modality") == "text"] == []
    assert [d for d in extracted if d.metadata.get("modality") == "ocr"] == []
    assert ocr_calls == []


def test_pdf_conditional_ocr_skips_digital_and_runs_on_scanned_page(tmp_path):
    pdf_path = tmp_path / "mixed_scan.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 60),
        "FPT Software HR-01 digital policy page describing standard annual leave rules and carry-over deadlines.",
    )
    p2 = doc.new_page()
    scanned_png = _make_png_bytes(240, 160, (245, 245, 245), text="HR-99")
    p2.insert_image(pymupdf.Rect(40, 40, 280, 200), stream=scanned_png)
    doc.save(str(pdf_path))
    doc.close()

    ocr_calls: list[int] = []

    def fake_ocr(img_bytes: bytes) -> str:
        ocr_calls.append(len(img_bytes))
        return "Scanned approval memo HR-99"

    extracted = extract_pdf_multimodal(
        pdf_path,
        cache_dir=tmp_path / "cache",
        ocr_fn=fake_ocr,
        enable_vlm=False,
        enable_ocr=True,
    )
    modalities_by_page = {(d.metadata["page"], d.metadata["modality"]): d for d in extracted}
    assert (1, "text") in modalities_by_page
    assert (2, "ocr") in modalities_by_page
    assert (1, "ocr") not in modalities_by_page
    # Page 2 had both full-page scanned OCR and figure-level OCR fallback when VLM is disabled;
    # Page 1 digital text never triggered OCR.
    assert len(ocr_calls) >= 1
    assert "HR-99" in modalities_by_page[(2, "ocr")].page_content


def test_pdf_skips_small_icons_and_repeated_header_logos(tmp_path):
    pdf_path = tmp_path / "logos_and_chart.pdf"
    tiny_icon = _make_png_bytes(40, 40, (200, 50, 50))
    repeated_logo = _make_png_bytes(160, 160, (30, 90, 200))
    unique_chart = _make_png_bytes(200, 200, (40, 170, 90), text="85%")

    doc = pymupdf.open()
    for page_idx in range(3):
        page = doc.new_page()
        page.insert_text(
            (50, 50),
            f"FPT Operations Report page {page_idx + 1} with sufficient digital text to skip full-page OCR.",
        )
        page.insert_image(pymupdf.Rect(20, 20, 100, 100), stream=repeated_logo)
        if page_idx == 0:
            page.insert_image(pymupdf.Rect(120, 20, 160, 60), stream=tiny_icon)
        if page_idx == 1:
            page.insert_image(pymupdf.Rect(60, 140, 260, 340), stream=unique_chart)
    doc.save(str(pdf_path))
    doc.close()

    vlm_calls: list[str] = []

    def fake_vlm(img_bytes: bytes, mime_type: str) -> str:
        vlm_calls.append(hashlib.sha256(img_bytes).hexdigest())
        return "Bar chart showing Q4 cloud growth 85%"

    extracted = extract_pdf_multimodal(
        pdf_path,
        cache_dir=tmp_path / "cache",
        vlm_fn=fake_vlm,
        enable_vlm=True,
        enable_ocr=False,
    )
    captions = [d for d in extracted if d.metadata.get("modality") == "image_caption"]
    assert len(vlm_calls) == 1
    assert len(captions) == 1
    assert captions[0].metadata["page"] == 2
    assert "85%" in captions[0].page_content


def test_media_caption_sha256_cache_avoids_repeat_vlm_calls(tmp_path):
    pdf_path = tmp_path / "cached_chart.pdf"
    unique_chart = _make_png_bytes(200, 180, (120, 180, 240))
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "FPT Cloud Migration Milestone Summary page with digital prose.")
    page.insert_image(pymupdf.Rect(50, 100, 250, 280), stream=unique_chart)
    doc.save(str(pdf_path))
    doc.close()

    cache_dir = tmp_path / "media_cache"
    calls = 0

    def counting_vlm(img_bytes: bytes, mime_type: str) -> str:
        nonlocal calls
        calls += 1
        return "Architecture diagram of FPT hybrid retriever"

    first = extract_pdf_multimodal(pdf_path, cache_dir=cache_dir, vlm_fn=counting_vlm, enable_ocr=False)
    second = extract_pdf_multimodal(pdf_path, cache_dir=cache_dir, vlm_fn=counting_vlm, enable_ocr=False)

    assert calls == 1
    assert any(d.metadata.get("modality") == "image_caption" for d in first)
    assert any(d.metadata.get("modality") == "image_caption" for d in second)


def test_vlm_failure_logs_warning_and_degrades_to_ocr(tmp_path, caplog):
    img_path = tmp_path / "vpn_diagram.png"
    img_path.write_bytes(_make_png_bytes(220, 160, (255, 255, 255)))

    def failing_vlm(_: bytes, __: str) -> str:
        raise RuntimeError("429 VLM upstream limit")

    with caplog.at_level(logging.WARNING, logger="rag.multimodal"):
        docs = load_image_file(
            img_path,
            cache_dir=tmp_path / "cache",
            vlm_fn=failing_vlm,
            ocr_fn=lambda _: "VPN-403 Certificate Diagram",
            enable_vlm=True,
            enable_ocr=True,
        )

    assert len(docs) == 1
    assert docs[0].metadata["modality"] == "ocr"
    assert "VPN-403" in docs[0].page_content
    assert any(
        r.levelno == logging.WARNING
        and "VLM captioning failed" in r.message
        and "falling back to OCR" in r.message
        for r in caplog.records
    )


def test_standalone_png_ingested_into_chroma_and_retrieved_with_modality(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    img_path = data_dir / "vpn_flow.png"
    img_path.write_bytes(_make_png_bytes(240, 180, (230, 240, 255)))

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(
        ingest_mod,
        "load_image_file",
        lambda path: load_image_file(
            path,
            cache_dir=cache_dir,
            vlm_fn=lambda _, __: "GlobalProtect VPN-403 certificate renewal flowchart step 1 to 3",
            enable_ocr=False,
        ),
    )

    emb = HashEmbeddings()
    persist_dir = tmp_path / "chroma"
    build_vector_store(data_dir=data_dir, persist_dir=persist_dir, embedding_fn=emb, reset=True)

    retriever = PolicyRetriever(
        persist_dir=persist_dir,
        embedding_fn=emb,
        rerank_fn=lambda q, docs, n: [
            {"index": i, "relevance_score": max(0.2, 0.9 - i * 0.1)}
            for i in range(min(n, len(docs)))
        ],
    )
    results = retriever.retrieve("VPN-403 flowchart", top_n=4)
    assert len(results) == 1
    assert results[0].metadata["source"] == "vpn_flow.png"
    assert results[0].metadata["modality"] == "image_caption"
