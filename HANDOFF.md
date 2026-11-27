# Session Handoff — `fpt-customer-chatbot-ai`

**Date:** 2026-11-20  
**Repo:** `/home/domixi/Projects/roadmap/fpt-customer-chatbot-ai`  
**Git baseline:** `ed6971c` (`chore: commit initial A01-A03 chatbot baseline`); Goal 1 + PDF + Live Chat UI bridge changes are currently **uncommitted** for review.

---

## 1. Working Agreement & Ownership

- **Division of labor:** Assistant handles scaffolding/plumbing (deps, config wiring, file layout); user owns core design choices (RAG strategy, agent architecture, prompts, thresholds).
- **Day-1 best-practice rule:** Build the production-grade pattern directly when it prevents rework (`create_agent`, multi-file structure-aware chunking, Hybrid + MMR + Rerank, `SqliteSaver`), while skipping heavy infra that doesn't fit policy Q&A (Neo4j GraphRAG, extra HyDE/Multi-Query LLM calls inside tools).
- **Retiring `FAKE_LLM`:** New modules (`rag/`, `faq_agent.py`, `ui_server.py`) stay free of `FAKE_LLM` branches. Use `pytest` with deterministic offline fixtures for unit tests and live OpenRouter calls for agent/eval runs.
- **Module naming guardrail:** `agents.py` already exists at repo root (imported by `agentic_graph.py`). Do **not** create an `agents/` folder until `agents.py` is refactored/retired, or it will shadow `agents.py`.

---

## 2. Environment & OpenRouter Findings (`Observed`)

- **Spend limit:** The configured OpenRouter key has a `$0.00` limit (`:free` models only). Paid embedding models (`openai/text-embedding-3-small`, `baai/bge-m3`, `qwen/qwen3-embedding-8b`, `all-minilm-l6-v2`) return `403`.
- **Embeddings:**
  - `nvidia/nemotron-3.5-embed-8b:free` returns `502` on multi-chunk batches of real policy text.
  - **`nvidia/nemotron-3-embed-1b:free`** works cleanly (`2048` dims; `chunk_size=64` batches 64 chunks in `2.18s`). Always set `check_embedding_ctx_length=False` in `OpenAIEmbeddings` to avoid `tiktoken` errors on OpenRouter slugs.
- **Reranker:** **`nvidia/nemotron-3.5-rerank-8b:free`** works via `POST https://openrouter.ai/api/v1/rerank`.
- **Chat model:** `liquid/lfm-3-1.7b:free` in `.env` handles `create_agent` tool calling, query refinement, and `[source > section]` citations accurately when retrieval stays clean, though free-tier OpenRouter occasionally returns transient `429` rate limits (`ui_server.py` includes a 1-retry 2s backoff). Swap via `CHATBOT_MODEL` in `.env` if needed.

---

## 3. What Was Built & Optimized (Goal 0 + Goal 1 + Live UI Bridge)

### Goal 0 — Baseline & Plumbing
- `.gitignore`: added `.langgraph_api/`, `storage/`, `.pytest_cache/` (keeps `data/*.pdf` ignored).
- `requirements.txt`: installed `langchain>=1.0` (`1.5.2`), `langchain-chroma` (`1.1.0`), `langchain-text-splitters` (`1.1.3`), `rank-bm25` (`0.2.2`), `pypdf` (`7.1.1`), `httpx`, `pytest` (`9.2.0`).
- `config.py` & `env.example`: added `DATA_DIR`, `CHROMA_DIR`, `EMBEDDING_MODEL`, `RERANK_MODEL`, `get_embeddings(chunk_size=64, check_embedding_ctx_length=False)`, and `rerank()`.

### Goal 1a — Multi-File Ingestion & PDF Optimizations (`rag/ingest.py`)
- Corpus in `data/`: `data/fpt_hr_policy.md`, `data/fpt_it_security_policy.md`, and `data/fpt_japan_case_study.pdf` (copied from `/home/domixi/Projects/roadmap/[IB]_Group1_VũThuTrang_23015561.pdf`, 31 pages, gitignored).
- Supports `.md` (`MarkdownHeaderTextSplitter`), `.pdf` (`pypdf.PdfReader`), and `.txt`.
- **PDF normalization (`_clean_pdf_text()`):** Collapses word-per-line `\n \n` extraction artifacts from `pypdf` into continuous prose while preserving paragraph breaks (`212` fragmented chunks reduced to `179` clean chunks).
- **Clean sentence boundaries (`keep_separator="end"`):** `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100, keep_separator="end")` keeps periods attached to the end of chunks instead of prefixing the next chunk.
- **Contextual scope + deterministic IDs:** Prepends `[source > section]` onto every chunk and assigns `chunk_id = f"{source}:{idx}"`, persisting into local Chroma (`storage/chroma/`, `hnsw:space=cosine`, idempotent `reset=True`).

### Goal 1b — Hybrid + MMR + Rerank + Cutoff (`rag/retriever.py`)
- Pipeline: **Chroma MMR** (`fetch_k=20`, `k=8`, `lambda_mult=0.6`) + **BM25Okapi** (built once in RAM from `chroma.get()`, hyphen-aware `tokenize()` indexing both `vpn-403` and `vpn`/`403`) → **`rrf_fuse()`** keyed on `chunk_id` → **OpenRouter `/rerank`** (`top_n=4`, calibrated `min_score=0.038` cutoff).
- **Cutoff & fallback separation:** When the reranker responds without error (`if ranked:`), `retrieve()` returns only chunks with `rerank_score >= 0.038` (returning `[]` on out-of-scope queries instead of leaking unfiltered RRF chunks). `rrf_fallback` triggers only when the reranker call itself fails or returns empty.
- Exposed as `@tool search_policies(query: str, source: Optional[str] = None) -> str` returning formatted `[source | section | chunk_id | score]` observations directly.

### Goal 1c — Standalone FAQ Agent (`faq_agent.py`, `main.py`, `langgraph.json`)
- `build_faq_agent(checkpointer=None, max_searches_per_turn=2)` uses `langchain.agents.create_agent` with `get_llm(temperature=0)`, `[search_policies]`, and **`ToolCallLimitMiddleware(tool_name="search_policies", run_limit=2, exit_behavior="continue")`** so out-of-scope or partial-coverage queries cannot trigger runaway retry loops.
- `checkpointer=None` by design so Goal 3's parent `StateGraph` owns persistence (`--faq` CLI attaches `InMemorySaver`). Default `recursion_limit=16` accounts for `ToolCallLimitMiddleware`'s `.after_model` step (`3` graph steps per tool cycle).
- `FAQ_PROMPT` enforces concise keyword queries, 1 search per sub-topic, max-2-searches budget, partial-coverage grounding (report what the document *does* cover and explicitly note omitted sub-cases), and `[source > section]` citations.
- `get_faq_graph()` zero-arg factory registered in `langgraph.json` (`"faq-agent": "./faq_agent.py:get_faq_graph"`) for LangGraph Studio (`langgraph_cli dev`).

### Live Chat Platform UI Bridge (`ui_server.py`, `main.py --ui`)
- Starlette + Uvicorn server (`./.venv/bin/python main.py --ui` on `http://127.0.0.1:4180`) serving `roadmap-docs/chat-platform/` at `/` and `/backend-api/*` (`auth/login`, `auth/register`, `conversations`, `conversation/{id}`, and SSE `POST /backend-api/f/conversation` wired to `FAQ_AGENT` + `InMemorySaver` + 1-attempt `429` backoff retry).

### Tests & Golden Eval (`tests/`, `rag/eval_runner.py`)
- `tests/test_rag.py`: 9 offline unit tests using `HashEmbeddings` + `tmp_path` (hyphen tokenization, `chunk_id` RRF fusion, rerank error fallback, idempotent reset, empty query guard, multi-file `source` filter, `min_score` OOS filtering without `rrf_fallback`, `.txt` ingestion, `_clean_pdf_text` normalization).
- `tests/rag_eval.json`: 13 golden cases (8 `.md` across direct, exact-code, paraphrase, cross-file; 3 `.pdf` across founding, tsunami response, 2025 foreign revenue; 2 out-of-scope traps).

---

## 4. Verification Results (`Observed`)

| Command | Result |
|---|---|
| `./.venv/bin/python -m rag.ingest` | **187 chunks** from 3 files (`fpt_hr_policy.md`: 5, `fpt_it_security_policy.md`: 3, `fpt_japan_case_study.pdf`: 179) in `storage/chroma/` |
| `./.venv/bin/pytest -v tests/test_rag.py` | **9 passed in 12.30s** |
| `./.venv/bin/python -m rag.eval_runner` | **Hit@4: 11/11 (100%)** (`rerank_score: 0.0633–0.2537`), **OOS filtered (`k=0`): 2/2 (100%)**, and all 3 FAQ agent smoke checks (annual leave, weather OOS, gym/pet policy trap) passed |
| `./.venv/bin/python main.py --faq "What if a full-time employee has an emergency WFH request—which form do they submit?"` | Capped cleanly by `ToolCallLimitMiddleware`; answered accurately citing `fpt_hr_policy.md > 3. Work From Home (WFH) Policy` |
| `./.venv/bin/python main.py --ui` (HTTP + SSE test on `:4180`) | `GET /` `200`, `GET /backend-api/conversations` `200`, `POST /backend-api/auth/login` `200`, `POST /backend-api/f/conversation` streamed `13 September 1988` / `The Food Processing Technology Company` citing `[fpt_japan_case_study.pdf > p.8]` (`saw_done: True`) |

---

## 5. Next Steps

1. **Completed since 2026-11-20:**
   - **Phase 0 (`rag/query_transform.py`, `rag/guardrails.py`, `rag/retriever.py`):** Multi-query/decompose/HyDE/auto expansion, zero-LLM guardrails, explicit rerank `WARNING` fallback, Lost-in-the-Middle reordering (`docs/rag-phase0-architecture.md`).
   - **Phase 1 (`rag/multimodal.py`, `rag/ingest.py`):** PyMuPDF Markdown tables, RapidOCR scanned fallback, SHA-256-cached VLM captions (`docs/rag-phase1-multimodal-guide.md`).
   - **Phase 2 (`rag/graph_extract.py`, `rag/graph_store.py`):** Local NetworkX + JSON GraphRAG wired into RRF before the `0.038` rerank cutoff (`docs/rag-phase2-graphrag-guide.md`).
   - **4-Specialist Multi-Agent Graph (`booking_tools.py`, `it_tools.py`, `ticket_tools.py`, `agents.py`, `agentic_graph.py`, `ui_server.py`):** Booking CRUD with future-time & status guards, Ticket status transition & email guards, strict roadmap IT Support (`tavily_web_search` only with missing-key/API fallback), FAQ (`search_policies` only), `To*Assistant` + `CompleteOrEscalate` + D11 stack-aware re-entry (`docs/multi-agent-architecture.md`).
2. **Remaining Roadmap Deliverables:**
   - **HITL confirmation** (`interrupt_before` / confirmation flow on mutating Ticket & Booking tools).
   - **FAISS response cache** (`0.85` threshold, 24h TTL) & **`SqliteSaver`** (`checkpoints.db`).
   - **MCP Server** *(deferred)*: wrap FPT policy, ticket, and booking tools with `FastMCP` when requested.
