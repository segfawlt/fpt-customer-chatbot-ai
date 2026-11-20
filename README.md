# fpt-customer-chatbot-ai

AI Core for the FPT Customer Service Chatbot — final project for the
**LangGraph and Agentic AI** module (exam spec: `ai/exams/langgraph-project.md`
in the roadmap scrape). Built stage by stage following the module's five
assignments; see `final-project-notes.md` in the roadmap repo for the build road.

## What exists here

Assignments 01–03 (three LangGraph machines) plus Goal 1 (RAG + standalone FAQ
agent) and the dev web-UI bridge:

- `config.py` — `get_llm()` / embeddings / rerank factory; vendor-agnostic via env vars
- A01 `graph.py` — keyword routing + memory chatbot (`state.py`, `nodes.py`)
- A02 `research_graph.py` — ReAct multi-expert loop + iteration seatbelt (`experts.py`, `research.py`)
- A03 `agentic_graph.py` — Primary Assistant + Ticket Agent two-loop machine, the default mode (`agentic.py`, `ticket_tools.py`, `agents.py`)
- Goal 1 `rag/` — multi-file ingestion, hybrid retrieval (Chroma MMR + BM25 + RRF + rerank), golden eval
- `faq_agent.py` — standalone FAQ policy specialist (`--faq`); also backs the web UI
- `ui_server.py` — Starlette/Uvicorn bridge serving `roadmap-docs/chat-platform/` with `/backend-api/*` REST + SSE (`--ui`)
- `tests/` — offline deterministic pytest suites + `rag_eval.json` golden eval cases

## Setup

```
uv venv --python 3.12     # 3.12 so stage-6 ML wheels (faiss etc.) exist later
source .venv/bin/activate
uv pip install -r requirements.txt
cp env.example .env       # then set your OpenRouter key
```

## Run

```
python main.py                       # interactive multi-agent chat (A03 machine + live inspector)
python main.py --basic               # interactive chat with the A01 keyword chatbot
python main.py --demo                # A01 scripted demo: routing paths + memory proof
python main.py --research            # A02 ReAct demo: multi-expert loop + seatbelt proof
python main.py --multi               # A03 scripted demo: the two-loop machine end to end
python main.py --faq "question"      # Goal 1 standalone FAQ agent (one-shot, or REPL without a question)
python main.py --ui                  # serve roadmap-docs/chat-platform on http://127.0.0.1:4180
python main.py --ping                # provider connectivity check (needs key)
FAKE_LLM=1 python main.py --demo     # keyless scripted variants (canned replies)
FAKE_LLM=1 python main.py --research
FAKE_LLM=1 python main.py --multi
FAKE_LLM=1 python main.py
./.venv/bin/pytest -v tests/         # offline tests (FAKE_LLM=1 for the A01-A03 suite)
```

## Layout

```
main.py           entry points: ping / demos / REPLs / --faq / --ui
config.py         LLM, embedding, and rerank wiring (OpenRouter via ChatOpenAI)
graph.py          A01 wiring (state.py, nodes.py)
research_graph.py A02 wiring (experts.py, research.py)
agentic_graph.py  A03 wiring (agentic.py, ticket_tools.py, agents.py)
faq_agent.py      Goal 1c standalone FAQ agent
rag/              Goal 1 RAG pipeline: ingest.py, retriever.py, eval_runner.py
ui_server.py      dev web-UI bridge (Starlette) for roadmap-docs/chat-platform/
tests/            offline pytest suites + rag_eval.json golden eval cases
data/             RAG sources — .md/.txt committed, *.pdf gitignored
env.example       template for .env (never committed)
```

## Provider

LLM access goes through OpenRouter (`https://openrouter.ai/api/v1`), which is
OpenAI-compatible — so the code uses `ChatOpenAI` with a custom `base_url`.
Swap providers by editing `OPENAI_BASE_URL` / `CHATBOT_MODEL` in `.env`; no
code changes.
