---
title: Normalize pypdf word-per-line newlines before RecursiveCharacterTextSplitter
category: integration-issues
module: rag/ingest.py
tags: [rag, pypdf, chunking, pdf-ingestion]
problem_type: integration-issue
date: 2026-11-20
---

# Normalize pypdf word-per-line newlines before RecursiveCharacterTextSplitter

## Problem

`pypdf.PdfReader.pages[i].extract_text()` extracted the 31-page `fpt_japan_case_study.pdf` with `\n \n` between nearly every word (`"Final\n \nAssignment\n \n|\n \nInternational\n \nBusiness"`).

## Symptoms

- Raw text inflated chunk counts (`212` chunks instead of `179`) because `\n \n` consumed the `chunk_size=700` budget.
- `RecursiveCharacterTextSplitter` split on `"\n"` in the middle of sentences and left stray leading `". "` on chunks because `keep_separator` defaulted to `"start"`.

## What Didn't Work

- Passing `page.extract_text().strip()` directly into `RecursiveCharacterTextSplitter` left word-per-line newlines intact in both Chroma embeddings and BM25 tokens.

## Solution

1. Added `_clean_pdf_text(raw: str) -> str` in `rag/ingest.py`:
   ```python
   text = re.sub(r"\n \n(?! )", " ", raw)
   text = re.sub(r"[ \t]+", " ", text)
   text = re.sub(r"\n{3,}", "\n\n", text)
   return text.strip()
   ```
2. Set `keep_separator="end"` in `RecursiveCharacterTextSplitter(...)` inside `chunk_documents()`.

## Why This Works

PDF text streams with single-word text operators emit `"\n \n"` without extra trailing spaces between words, whereas paragraph transitions have extra spacing or consecutive newlines. Collapsing `r"\n \n(?! )"` to `" "` restores normal readable sentences while keeping paragraph breaks, and `keep_separator="end"` ensures periods stay attached to the end of the preceding chunk.

## Prevention

- Unit test `test_clean_pdf_text_collapses_word_per_line_artifacts` in `tests/test_rag.py` guards against regressions.
- Whenever onboarding a new PDF, inspect the first few extracted chunks with `chunk_documents()` before finalizing ingestion.

## References

0
