# fpt-customer-chatbot-ai

AI Core for the FPT Customer Service Chatbot — final project for the
**LangGraph and Agentic AI** module (exam spec: `ai/exams/langgraph-project.md`
in the roadmap scrape). Built stage by stage following the module's five
assignments; see `final-project-notes.md` in the roadmap repo for the build road.

## What exists here (base scaffold only)

Provider plumbing — the one thing the roadmap does *not* teach, since it
assumes an Anthropic/OpenAI key and we use OpenRouter instead:

- `config.py` — `get_llm()` factory; vendor-agnostic via env vars
- `main.py` — connectivity ping
- `env.example` — template for `.env` (never committed)

Everything else (state schemas, graph, agents, tools, caching, persistence)
is roadmap coursework starting at Assignment 01 and gets built by hand.

## Setup

```
uv venv --python 3.12     # 3.12 so stage-6 ML wheels (faiss etc.) exist later
source .venv/bin/activate
uv pip install -r requirements.txt
cp env.example .env       # then set your OpenRouter key
```

## Run

```
python main.py --ping               # provider connectivity check (needs key)
python main.py --demo               # A01: routing paths + memory proof
python main.py --research           # A02: ReAct multi-expert loop + seatbelt proof
FAKE_LLM=1 python main.py --demo    # same demos keyless (canned replies)
FAKE_LLM=1 python main.py --research
python main.py                      # interactive terminal chat (A01 machine)
```

## Layout (folders appear as stages need them)

```
main.py      connectivity ping
config.py    LLM wiring (OpenRouter via OpenAI-compatible ChatOpenAI)
data/        RAG sources — FSoft_HR.pdf goes here (gitignored)
```

## Provider

LLM access goes through OpenRouter (`https://openrouter.ai/api/v1`), which is
OpenAI-compatible — so the code uses `ChatOpenAI` with a custom `base_url`.
Swap providers by editing `OPENAI_BASE_URL` / `CHATBOT_MODEL` in `.env`; no
code changes.
