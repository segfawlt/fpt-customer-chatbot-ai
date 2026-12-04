"""Phase 1: Lean Multimodal ingestion helpers (PyMuPDF tables/images + RapidOCR + cached VLM)."""

import hashlib
import io
import json
import logging
import re
from pathlib import Path
from typing import Callable, Optional

import pymupdf
from langchain_core.documents import Document
from PIL import Image

from config import FAKE_LLM, MEDIA_CACHE_DIR, VLM_MODEL, describe_image, has_api_key

logger = logging.getLogger(__name__)

SCANNED_PAGE_CHAR_THRESHOLD = 50
MIN_IMAGE_DIM = 120
REPEATED_IMAGE_PAGE_THRESHOLD = 3
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

_OCR_ENGINE = None


def clean_extracted_text(raw: str) -> str:
    """Normalize word-per-line PDF extraction artifacts while preserving paragraph breaks."""
    text = re.sub(r"\n \n(?! )", " ", raw or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _span_in_excluded_rects(bbox: object, exclude_rects: list[pymupdf.Rect]) -> bool:
    if not bbox or not exclude_rects:
        return False
    srect = pymupdf.Rect(bbox)
    area = srect.get_area()
    center = pymupdf.Point((srect.x0 + srect.x1) / 2.0, (srect.y0 + srect.y1) / 2.0)
    for rect in exclude_rects:
        if rect.contains(center):
            return True
        if area > 0:
            inter = srect & rect
            if not inter.is_empty and (inter.get_area() / area) > 0.5:
                return True
    return False


def _extract_text_excluding_rects(page: pymupdf.Page, exclude_rects: list[pymupdf.Rect]) -> str:
    """Extract digital page text while skipping spans inside extracted table regions."""
    if not exclude_rects:
        return clean_extracted_text(page.get_text("text") or "")

    page_dict = page.get_text("dict")
    blocks_out: list[str] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines_out: list[str] = []
        for line in block.get("lines", []):
            spans_out = [
                span.get("text", "")
                for span in line.get("spans", [])
                if not _span_in_excluded_rects(span.get("bbox"), exclude_rects)
            ]
            line_text = "".join(spans_out)
            if line_text.strip():
                lines_out.append(line_text)
        if lines_out:
            blocks_out.append("\n".join(lines_out))
    return clean_extracted_text("\n\n".join(blocks_out))


def format_markdown_table(rows: list[list]) -> str:
    """Convert extracted table cells into a normalized GFM Markdown table."""
    if not rows:
        return ""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "\\|")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    # Drop completely blank gutter columns produced by tight ruling detection.
    keep_cols = [c for c in range(max_cols) if any(r[c] for r in padded)]
    if len(keep_cols) < 2:
        return ""

    norm = [[r[c] for c in keep_cols] for r in padded]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join("---" for _ in norm[0]) + " |"
    body = ["| " + " | ".join(row) + " |" for row in norm[1:]]
    return "\n".join([header, sep, *body])


def run_ocr(image_bytes: bytes) -> str:
    """Lazily run local RapidOCR (ONNX) on PNG/JPEG image bytes."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    results, _ = _OCR_ENGINE(image_bytes)
    if not results:
        return ""
    lines = [str(item[1]).strip() for item in results if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines).strip()


def _load_cache(cache_dir: Optional[Path], sha256: str, model: str) -> Optional[str]:
    if not cache_dir:
        return None
    cache_file = Path(cache_dir) / f"{sha256}.json"
    if not cache_file.exists():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("model") == model and str(data.get("caption", "")).strip():
            return str(data["caption"]).strip()
    except (OSError, ValueError):
        return None
    return None


def _save_cache(
    cache_dir: Optional[Path],
    sha256: str,
    model: str,
    caption: str,
    modality: str,
) -> None:
    if not cache_dir or not caption.strip():
        return
    try:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "sha256": sha256,
            "model": model,
            "modality": modality,
            "caption": caption.strip(),
        }
        (cdir / f"{sha256}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Failed to write media cache for %s: %s", sha256[:12], exc)


def describe_media_bytes(
    image_bytes: bytes,
    mime_type: str = "image/png",
    label: str = "image",
    cache_dir: Optional[Path] = MEDIA_CACHE_DIR,
    vlm_fn: Optional[Callable[[bytes, str], str]] = None,
    ocr_fn: Optional[Callable[[bytes], str]] = None,
    enable_vlm: bool = True,
    enable_ocr: bool = True,
    model_name: str = VLM_MODEL,
) -> tuple[str, str]:
    """Caption image bytes using SHA-256 cache -> Vision LLM -> RapidOCR fallback."""
    if not image_bytes:
        return ("", "")

    sha256 = hashlib.sha256(image_bytes).hexdigest()
    if enable_vlm:
        cached = _load_cache(cache_dir, sha256, model_name)
        if cached:
            return (cached, "image_caption")

        can_call_vlm = vlm_fn is not None or (not FAKE_LLM and has_api_key())
        if can_call_vlm:
            caller = vlm_fn or (lambda b, m: describe_image(b, mime_type=m))
            try:
                caption = (caller(image_bytes, mime_type) or "").strip()
                if caption:
                    _save_cache(cache_dir, sha256, model_name, caption, "image_caption")
                    return (caption, "image_caption")
                logger.warning(
                    "VLM returned empty caption for %s; falling back to OCR",
                    label,
                )
            except Exception as exc:  # noqa: BLE001 - degrade gracefully to local OCR
                logger.warning(
                    "VLM captioning failed (%s: %s) for %s; falling back to OCR",
                    type(exc).__name__,
                    exc,
                    label,
                )

    if enable_ocr:
        ocr_caller = ocr_fn or run_ocr
        try:
            ocr_text = (ocr_caller(image_bytes) or "").strip()
            if ocr_text:
                return (ocr_text, "ocr")
        except Exception as exc:  # noqa: BLE001 - report OCR error without failing whole ingest
            logger.warning("OCR failed (%s: %s) for %s", type(exc).__name__, exc, label)

    return ("", "")


def _image_mime(ext: str) -> str:
    clean = ext.lower().lstrip(".")
    if clean == "jpg":
        clean = "jpeg"
    return f"image/{clean or 'png'}"


def extract_pdf_multimodal(
    path: Path,
    cache_dir: Optional[Path] = MEDIA_CACHE_DIR,
    ocr_fn: Optional[Callable[[bytes], str]] = None,
    vlm_fn: Optional[Callable[[bytes, str], str]] = None,
    enable_vlm: bool = True,
    enable_ocr: bool = True,
) -> list[Document]:
    """Extract text, Markdown tables, scanned-page OCR, and unique figures from a PDF."""
    docs: list[Document] = []
    with pymupdf.open(str(path)) as pdf:
        # Pass 1: detect repeated logos/headers appearing across >= 3 distinct pages.
        hash_pages: dict[str, set[int]] = {}
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                extracted = pdf.extract_image(xref)
                raw = extracted.get("image") if extracted else None
                if not raw:
                    continue
                sha = hashlib.sha256(raw).hexdigest()
                hash_pages.setdefault(sha, set()).add(page_idx + 1)

        repeated_hashes = {
            sha for sha, pages in hash_pages.items() if len(pages) >= REPEATED_IMAGE_PAGE_THRESHOLD
        }

        # Pass 2: extract tables, digital/scanned text, and unique figures per page.
        for page_idx in range(len(pdf)):
            p_num = page_idx + 1
            page = pdf[page_idx]

            table_rects: list[pymupdf.Rect] = []
            try:
                table_finder = page.find_tables()
                for t_idx, tab in enumerate(getattr(table_finder, "tables", []) or [], start=1):
                    md_table = format_markdown_table(tab.extract() or [])
                    if md_table:
                        if getattr(tab, "bbox", None) is not None:
                            table_rects.append(pymupdf.Rect(tab.bbox))
                        docs.append(
                            Document(
                                page_content=md_table,
                                metadata={
                                    "source": path.name,
                                    "section": f"p.{p_num} (table {t_idx})",
                                    "modality": "table",
                                    "page": p_num,
                                },
                            )
                        )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Table extraction failed on %s p.%d: %s", path.name, p_num, exc)

            full_page_text = clean_extracted_text(page.get_text("text") or "")
            is_digital_page = len(full_page_text) >= SCANNED_PAGE_CHAR_THRESHOLD or bool(table_rects)
            if is_digital_page:
                page_text = (
                    _extract_text_excluding_rects(page, table_rects)
                    if table_rects
                    else full_page_text
                )
                if page_text:
                    docs.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": path.name,
                                "section": f"p.{p_num}",
                                "modality": "text",
                                "page": p_num,
                            },
                        )
                    )
            elif enable_ocr:
                try:
                    png_bytes = page.get_pixmap(dpi=200).tobytes("png")
                    ocr_text = ((ocr_fn or run_ocr)(png_bytes) or "").strip()
                    if ocr_text:
                        docs.append(
                            Document(
                                page_content=ocr_text,
                                metadata={
                                    "source": path.name,
                                    "section": f"p.{p_num} (ocr)",
                                    "modality": "ocr",
                                    "page": p_num,
                                },
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Scanned-page OCR failed on %s p.%d: %s", path.name, p_num, exc)

            seen_page_hashes: set[str] = set()
            fig_idx = 0
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                extracted = pdf.extract_image(xref)
                if not extracted or not extracted.get("image"):
                    continue
                img_bytes: bytes = extracted["image"]
                width = int(extracted.get("width") or 0)
                height = int(extracted.get("height") or 0)
                if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                    continue

                sha = hashlib.sha256(img_bytes).hexdigest()
                if sha in repeated_hashes or sha in seen_page_hashes:
                    continue
                seen_page_hashes.add(sha)

                mime = _image_mime(str(extracted.get("ext") or "png"))
                text, modality = describe_media_bytes(
                    img_bytes,
                    mime_type=mime,
                    label=f"{path.name}:p.{p_num}",
                    cache_dir=cache_dir,
                    vlm_fn=vlm_fn,
                    ocr_fn=ocr_fn,
                    enable_vlm=enable_vlm,
                    enable_ocr=enable_ocr,
                )
                if text:
                    fig_idx += 1
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": path.name,
                                "section": f"p.{p_num} (figure {fig_idx})",
                                "modality": modality,
                                "page": p_num,
                                "image_sha256": sha,
                            },
                        )
                    )
    return docs


def load_image_file(
    path: Path,
    cache_dir: Optional[Path] = MEDIA_CACHE_DIR,
    ocr_fn: Optional[Callable[[bytes], str]] = None,
    vlm_fn: Optional[Callable[[bytes, str], str]] = None,
    enable_vlm: bool = True,
    enable_ocr: bool = True,
) -> list[Document]:
    """Load and describe a standalone image file (.png/.jpg/.jpeg/.webp)."""
    img_bytes = Path(path).read_bytes()
    with Image.open(io.BytesIO(img_bytes)) as im:
        width, height = im.size
    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        logger.info("Skipping small image %s (%dx%d < %d)", path.name, width, height, MIN_IMAGE_DIM)
        return []

    sha = hashlib.sha256(img_bytes).hexdigest()
    mime = _image_mime(path.suffix)
    text, modality = describe_media_bytes(
        img_bytes,
        mime_type=mime,
        label=path.name,
        cache_dir=cache_dir,
        vlm_fn=vlm_fn,
        ocr_fn=ocr_fn,
        enable_vlm=enable_vlm,
        enable_ocr=enable_ocr,
    )
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={
                "source": path.name,
                "section": "Image",
                "modality": modality,
                "image_sha256": sha,
            },
        )
    ]
