# SYSTEM.md — the whole FPT chatbot AI Core, start to finish

A durable reference for **this** repository (`~/Projects/fpt-customer-chatbot-ai`).
Written so that any later question — "what does X do?", "why is it built like
that?", "where does the stack get pushed?", "what's missing?" — can be answered
from this one file instead of re-reading the code.

- **Companion docs:** `AGENTS.md` (how to write code here), `README.md` (setup),
  `../roadmap-docs/final-project-notes.md` (findings + decisions D1–D11).
| **Status as of:** 2026-11-20.
- **Scope:** AI Core (A01–A03 + Goal 1 RAG/FAQ Agent) + dev `chat-platform` UI bridge (`ui_server.py`).

---

## §0. How to use this file

| If you want to know… | Read |
|---|---|
| The 30-second version of the system | §1 |
| The shared vocabulary (whiteboard, clerk, locker…) | §2 |
| How the LLM is wired / how offline mode works | §3 |
| What the four machines are and how they differ | §4 |
| Every detail of machine 1 (A01) | §5 |
| Every detail of machine 2 (A02) | §6 |
| Every detail of machine 3 (A03 — multi-agent baseline) | §7 |
| The RAG pipeline, optimizations & FAQ agent (Goal 1) | §7B |
| Where each defense layer actually lives in code | §8 |
| What every file is for | §9 |
| How to run each mode | §10 |
| What was actually verified, with observed output | §11 |
| What does not exist yet | §12 |
| Decisions and why | §13 |
| Anticipated questions → answer pointers | §14 |
| Vocabulary → plain meaning | §15 |

---

## §1. The 30-second version

Three compiled LangGraph machines share **one engine**:

1. **A01 — base chatbot** (`graph.py`): keyword routing + memory. *Rehearsal.*
2. **A02 — ReAct research loop** (`research_graph.py`): coordinator → experts →
   synthesize, with an iteration seatbelt. *Rehearsal.*
3. **A03 — the FPT multi-agent chatbot** (`agentic_graph.py`): Primary Assistant
   baton-passes to a Ticket Support Agent, which runs its own inner ReAct loop
   over four ticket tools. **This is the product.**

The shared engine, identical in all three:

- **State** = a `TypedDict` with `messages: Annotated[list, add_messages]`.
- **Nodes** = plain functions `(state) -> dict` returning a **patch** (only the
  changed fields).
- **Checkpointer** = `InMemorySaver`, filing boards under a `thread_id`.
- **Provider** = OpenRouter via `ChatOpenAI` with a custom `base_url`.

Machines 1 and 2 each contributed one pattern to machine 3: the message reducer
(memory) and the ReAct loop (the specialist's inner loop).

Three of four defense layers are live (typed schemas, error-as-observation,
iteration seatbelt). The fourth — human-in-the-loop approval — is **not built**.

---

## §2. The vocabulary (use these words; they are in the code comments)

| Term | Meaning here | Harness equivalent |
|---|---|---|
| **Whiteboard** | the state dict every worker reads and writes | the shared context |
| **Node** | one worker doing one job, returning a patch | one tool/step |
| **Reducer** (`add_messages`) | "new notes append, nothing gets erased" | append-only log |
| **Patch** | the dict a node returns — changed fields only | a diff |
| **Signpost** | conditional edge + routing function | a `switch` on state |
| **Clerk** | the checkpointer (saves/restores the board) | session persistence |
| **Locker** | a `thread_id` — one conversation's drawer | session id |
| **ReAct loop** | THINK → ACT (tool_call) → OBSERVE (ToolMessage) → repeat | plan → act → read result |
| **Baton-pass** | a transfer tool: Primary hands control to a specialist | function call, not a fork |
| **Call stack** | `dialog_state` — who currently owns the conversation | call stack |
| **Entry node** | answers the dangling transfer call, pushes the stack | function prologue |
| **Return node** | `pop_dialog_state`: answers `CompleteOrEscalate`, pops | function epilogue |
| **Observation** | a `ToolMessage` — the result of an action | tool output in context |
| **Mock stub** | in-memory ticket store with a production-shaped schema | stub with real contract |
| **HITL** | human-in-the-loop pause (not built yet) | PreToolUse approval hook |

---

## §3. The plumbing — `config.py`

The only file that knows a vendor exists.

| Thing | Where | What it does |
|---|---|---|
| `BASE_URL` | `config.py:20` | `OPENAI_BASE_URL` env, default `https://openrouter.ai/api/v1` |
| `CHATBOT_MODEL` | `config.py:21` | `CHATBOT_MODEL` env, default `openai/gpt-4o-mini` |
| `API_KEY` | `config.py:24` | `OPENAI_API_KEY` env |
| `FAKE_LLM` | `config.py:28` | true when env is `1/true/yes` |
| `has_api_key()` | `config.py:31` | guard used by every interactive entry point |
| `get_llm(temperature=0.7, **kw)` | `config.py:35` | the **one** constructor for every agent |

**Why it exists:** the roadmap assumes an Anthropic/OpenAI key; we use
OpenRouter, which is OpenAI-compatible. Putting the vendor behind one factory
means swapping providers is an `.env` edit, never a code edit. Node code never
names a vendor or a model.

**`FAKE_LLM=1` (offline mode):** every LLM call site branches to a deterministic
canned script. This makes the *whole machine* runnable keyless — routing, loop,
memory, stack transitions — before spending a token. It is a verification tool,
not a fallback.

**`.env`** is gitignored and never read by tooling (blocked path). `env.example`
is the template.

---

## §4. The three machines at a glance

| | Machine 1 (A01) | Machine 2 (A02) | Machine 3 (A03) |
|---|---|---|---|
| Graph builder | `graph.py:build_graph` | `research_graph.py:build_research_graph` | `agentic_graph.py:build_agentic_graph` |
| State type | `AgentState` | `ResearchState` | `AgenticState` |
| Shape | linear + one branch | a loop | two nested loops |
| LLM nodes | 1 (`chatbot_node`) | 1 (`coordinator_node`) | 1 factory, 2 instances |
| Tools | none | 2 expert tools | 4 ticket tools + 1 pseudo-tool |
| Memory | checkpointer | checkpointer | checkpointer |
| Purpose | teach state/reducer/routing | teach the ReAct loop + seatbelt | **the product** |
| Run | `main.py --demo` / `--basic` | `main.py --research` | `main.py` / `--multi` |

---

## §5. Machine 1 — A01 base chatbot

**Files:** `state.py`, `nodes.py`, `graph.py`

### §5.1 The whiteboard — `state.py`

```python
class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]   # I/O, append-only
    user_name: str                                        # context
    session_id: str                                       # context
```

Two field kinds, and the split is the core idea of the module: `messages` is the
conversation (appended by the reducer, never overwritten); `user_name` /
`session_id` are plain values that get replaced on write.

### §5.2 The workers — `nodes.py`

| Function | Line | Job |
|---|---|---|
| `system_message(user_name)` | 22 | builds the persona message |
| `chatbot_node` | 27 | **the only LLM talker** |
| `help_node` | 54 | canned support info, no LLM |
| `goodbye_node` | 65 | canned farewell, no LLM |
| `detect_intent(message)` | 70 | keyword gate, pure code |
| `route_intent(state)` | 85 | signpost: reads state, names the next node |

**Control point — why the system message is injected at call time**
(`nodes.py:35`): the `add_messages` reducer appends, so a `SystemMessage`
returned from a node would land at the *end* of history. Building it inside
`chatbot_node` keeps it first, exactly once, every turn. It is never stored in
state.

**Control point — `route_intent` scans backwards** (`nodes.py:92`): the last
note on the board after `chatbot_node` runs is the *bot's* reply, not the user's
message. So it walks `reversed(messages)` for the most recent `HumanMessage`.
(An earlier version read `messages[-1]` — that was a real bug, fixed.)

### §5.3 The wiring — `graph.py` (no business logic, pure map)

```
PHONE BOOK                          MAP
"chatbot" -> chatbot_node           START -> chatbot
"help"    -> help_node              chatbot -> (ask route_intent) -> help | general(END) | goodbye
"goodbye" -> goodbye_node           help -> END ; goodbye -> END
```

- `add_node` × 3 registers the phone book (`graph.py:26-28`).
- `add_edge(START, "chatbot")` — every turn starts at the talker (line 31).
- `add_conditional_edges("chatbot", route_intent, {...})` — the one signpost
  (line 36). The dict maps the routing function's **return word** to a node.
  `"general"` maps to `END` — the chatbot already answered, nothing left to do.
- `compile(checkpointer=InMemorySaver())` — freeze the map and hire the clerk.

### §5.4 How memory actually works here

`run_turn` (`main.py:26`) sends context **only on the first turn**; from turn 2
the payload is just the message. The clerk restores `user_name`/`session_id`
from the locker. That is the persistence proof, and it is why the same
`run_turn` works for turn 2 and turn 3 without re-sending anything.

Two lockers = two separate boards. `demo()` proves it: `dom-123` holds N
messages, `someone-else` holds 1.

---

## §6. Machine 2 — A02 ReAct research loop

**Files:** `experts.py`, `research.py`, `research_graph.py`

### §6.1 The consultants — `experts.py`

Two `@tool` functions, each backed by its own persona prompt and its own
specialist LLM call:

| Tool | Persona | Answers about |
|---|---|---|
| `ai_research_expert(query)` | `RESEARCH_PERSONA` (line 28) | ML papers, architectures, trends |
| `financial_analyst(query)` | `FINANCE_PERSONA` (line 38) | stocks, market position, valuations |

Both funnel through `_consult` (line 49). Its `try/except` **is defense layer 2**:
any failure returns an error string — `TOOL ERROR (...)` — which lands in the
coordinator's context as an observation it can react to. A bad call is
information, never an exception.

`EXPERT_TOOLS` (line 84) is the list handed to `bind_tools`.

### §6.2 The loop's brain — `research.py`

| Piece | Line | Role |
|---|---|---|
| `COORDINATOR_PROMPT` | 25 | the ReAct personality: 1.THINK 2.ACT 3.synthesize |
| `MAX_ITERATIONS = 5` | 37 | the seatbelt budget |
| `ResearchState` | 40 | `messages` + `max_iterations` + `current_iteration` |
| `coordinator_node` | 48 | THINK + ACT |
| `should_continue` | 99 | the traffic light (pure code) |

`coordinator_node` binds the tools, invokes the LLM with the persona + history,
and returns a patch that **ticks the odometer** (`current_iteration + 1`). The
counter is just state, so it survives every loop turn via the clerk.

`should_continue` is the only thing that decides whether the loop repeats:

```python
wants_tools  = bool(last.tool_calls)
budget_left  = current_iteration < max_iterations
return "tools" if (wants_tools and budget_left) else "end"
```

That single `and` is **defense layer 3**: the LLM decides *quality* (does it
need more info?), the code decides *safety* (is it allowed another turn?).

### §6.3 The wiring — `research_graph.py`

```
START -> coordinator --(should_continue)--> tools | END
              ^                                 |
              +----------- add_edge -----------+
```

- `ToolNode(EXPERT_TOOLS)` (line 31) is LangGraph's **prebuilt** OBSERVE
  executor: runs every `tool_call` in the last AI message, appends results as
  `ToolMessage`s. It has its own error guard (layer 2's backup net).
- `add_edge("tools", "coordinator")` (line 35) **is the loop.**

### §6.4 What the real model did (observed 2026-11-13)

`liquid/lfm-3-1.7b:free` emitted **two parallel `tool_calls` in one turn**
(`ToolNode` handled both), then synthesized at iteration 2. It skips visible
THINK text (empty `content` before `tool_calls`) — the ReAct chain is still
correct because the *message types* carry it, not the prose.

---

## §7. Machine 3 — A03 the FPT multi-agent chatbot (the product)

**Files:** `agentic.py`, `ticket_tools.py`, `agents.py`, `agentic_graph.py`

### §7.1 The shape — two nested loops

```
OUTER LOOP (baton-passing)                     INNER LOOP (mini ReAct per specialist)

START -> primary_assistant --ToTicketAssistant--> entry_ticket --> ticket_agent
              ^   ^                                  (push)          |      |
              |   |                                                  |      |
              |   +------------- pop_dialog <-----------------------+      |
              |                     (pop)          CompleteOrEscalate      |
              |                                                       ticket_tools
              +---(direct answer)----> END <---(plain answer / escalate)--+
```

- **Outer:** Primary owns the conversation when the stack is empty; a routing
  tool passes the baton; `CompleteOrEscalate` returns it.
- **Inner:** inside a specialist, `specialist LLM -> ticket_tools -> specialist
  LLM -> ...` until it answers or escalates. This is A02's ReAct loop reused.

### §7.2 The whiteboard + call stack — `agentic.py`

```python
AgentName = Literal["primary_assistant", "ticket_agent", "it_agent", "booking_agent"]

class AgenticState(TypedDict):
    messages:      Annotated[list[AnyMessage], add_messages]
    dialog_state:  Annotated[list[AgentName], update_dialog_stack]
    conversation_id: str
    user_id:         str
    email:           Optional[str]
```

**`update_dialog_stack` (line 28)** — the reducer that makes the stack a *call
stack*. One instruction in, one of three effects:

| Node returns | Effect |
|---|---|
| no `dialog_state` / `None` / `[]` | no-op (the `[]` guard exists because seeding `[]` once produced `[[]]` garbage) |
| `"pop"` | `left[:-1]` — return to the previous owner |
| an agent name | `left + [right]` — push (baton-pass) |

Defined **before** `AgenticState` on purpose: LangGraph reads the function object
out of the `Annotated` slot, so a string name will not work.

**`pop_dialog_state` (line 63)** — a real node. When a specialist calls
`CompleteOrEscalate`, that tool call is never executed by a `ToolNode`, so it
would be left dangling and the next LLM call would be malformed. This node
answers it with a `ToolMessage` ("Resuming dialog with the Primary
Assistant…") and returns `{"dialog_state": "pop"}`.

**`inject_user_context` (line 90)** — fills `user_id` / `email` into tool-call
arguments from state, **fill-only-if-missing**, one level of nesting deep
(`{"ticket": {...}}`). The model never types these; code does.

**`CompleteOrEscalate` (line 117)** — a schema-only pseudo-tool (`reason: str`).
Every specialist binds it alongside its real tools; when the model calls it, the
conditional edge intercepts and routes to `pop_dialog_state`.

### §7.3 The tools + permanent mock store — `ticket_tools.py`

Four Pydantic contracts, copied field-for-field from the exam's Ticket
data-model table:

| Schema | Line | Required fields |
|---|---|---|
| `CreateTicket` | 32 | `content`, `customer_name`, `customer_phone` (+ optional `description`, `email`) |
| `TrackTicket` | 42 | `ticket_id` |
| `UpdateTicket` | 48 | `ticket_id` + all fields optional |
| `CancelTicket` | 60 | `ticket_id` |

`TicketStatus = Literal["Pending","InProgress","Resolved","Canceled"]` (line 29).

The store: `TICKETS: dict[str, dict] = {}` (line 72) — **in-memory, permanent**
(decision D7). Record keys are exactly the exam table: `ticket_id`, `content`,
`description`, `customer_name`, `customer_phone`, `email`, `status`,
`created_at`.

| Tool | Line | Behavior |
|---|---|---|
| `create_ticket(ticket: CreateTicket)` | 108 | new id = `uuid4().hex[:8]`, status `Pending` |
| `track_ticket(track: TrackTicket)` | 117 | lookup; unknown id → `TOOL ERROR` |
| `update_ticket(update: UpdateTicket)` | 127 | only provided fields change |
| `cancel_ticket(cancel: CancelTicket)` | 147 | sets status `Canceled` |

Every tool takes **one** Pydantic model as its argument, so LangChain derives a
nested JSON schema: the model sees the exact shape, and validation fires at the
boundary (**layer 1**). Business failures ("no ticket with that id") are returned
as strings, never raised (**layer 2**).

**Why this survives a real backend:** when FastAPI exists, only the four tool
*bodies* change (dict → HTTP call). Signatures, schemas, and all agent code stay
untouched.

### §7.4 The agents + handoffs + fallback — `agents.py`

| Piece | Line | What it is |
|---|---|---|
| `ToTicketAssistant` | 33 | baton-pass schema: `request: str` |
| `ToBookingAssistant` | 40 | schema exists, **not wired** |
| `ToITAssistant` | 46 | schema exists, **not wired** |
| `PRIMARY_ROUTES` | 53 | `[ToTicketAssistant]` — grows as specialists come online |
| `PRIMARY_PROMPT` | 60 | Primary persona (greet / route / summarize) |
| `TICKET_PROMPT` | 68 | Ticket persona (ask for missing fields, escalate when done) |
| `make_llm_node` | 78 | factory: `(persona, tools, fake_fn) -> node` |
| `create_entry_node` | 100 | answers the dangling transfer call, pushes the stack |
| `make_tool_node_with_fallback` | 122 | the OBSERVE executor, ours |
| `route_primary` | 156 | `ToTicketAssistant` → `entry_ticket`, else `end` |
| `route_ticket_agent` | 164 | `CompleteOrEscalate` → `pop_dialog`; other calls → `ticket_tools`; none → `end` |
| `fake_primary` | 180 | FAKE-mode script |
| `fake_ticket_agent` | 200 | FAKE-mode script |

**`make_llm_node` (line 78)** — one body, many agents. The persona and tool list
are the only differences. In `FAKE_LLM` it delegates to `fake_state_fn`.

**`create_entry_node` (line 100)** — the baton-pass *in code*. It reads the
transfer call's id, returns a `ToolMessage` telling the specialist it now owns
the conversation, and returns the agent name so the reducer pushes.

**`make_tool_node_with_fallback` (line 122)** — not the prebuilt `ToolNode`.
Ours, because it must do two extra things before every call:
`inject_user_context(...)`, and turn **every** outcome into a `ToolMessage`:
unknown tool name → error observation; any exception → `TOOL ERROR (name):
Type: message. Fix the arguments and retry.` Nothing is ever raised past the
graph.

### §7.5 The wiring — `agentic_graph.py`

Nodes: `primary_assistant`, `entry_ticket`, `ticket_agent` (bound to
`TICKET_TOOLS + [CompleteOrEscalate]`), `ticket_tools`, `pop_dialog`.

Edges:

| From | To | Meaning |
|---|---|---|
| `START` | conditional `route_start` | stack-aware re-entry (D11) |
| `primary_assistant` | conditional `route_primary` | transfer or answer |
| `entry_ticket` | `ticket_agent` | baton passed |
| `pop_dialog` | `primary_assistant` | baton returned |
| `ticket_agent` | conditional `route_ticket_agent` | escalate / tools / answer |
| `ticket_tools` | `ticket_agent` | the inner loop |

**`route_start` (line 35) — the justified deviation (D11).** The official
pattern always re-enters at the Primary. Observed live: the small model then
fails to re-transfer and hallucinates "ticket opened" with no tool call. So a
new turn resumes at the **top of the stack**:

```python
stack = state.get("dialog_state") or []
wired = {"ticket_agent": "ticket_agent"}
if stack and stack[-1] in wired: return wired[stack[-1]]
return "primary_assistant"
```

Extend `wired` as specialists come online.

### §7.6 A full turn, traced

Turn 1 — "My laptop won't boot, I need help":

```
node -> primary_assistant     ACT ToTicketAssistant(request="laptop won't boot")
node -> entry_ticket          [stack: primary_assistant -> ticket_agent]
node -> ticket_agent          says: "I can open that. What's your name and phone?"
```

Turn 2 — "I'm Dom, phone 0901, and my email is on file":

```
node -> ticket_agent          ACT create_ticket(ticket={content: "laptop wont boot",
                              customer_name: "Dom", customer_phone: "0901",
                              email: "dom@fpt.com"})   <- email INJECTED from context
node -> ticket_tools          OBSERVE "Ticket 3f9a2c1b created with status Pending."
node -> ticket_agent          ACT CompleteOrEscalate(reason="ticket created")
node -> pop_dialog            [stack: (empty)]
node -> primary_assistant     says: "Your ticket ... is open, support will follow up."
```

### §7.7 The two entry points into machine 3

**Scripted demo — `multi_demo()` (`main.py:111`)**
Two fixed turns, printing stack transitions, the stored ticket record, and the
whole reasoning chain. Used for verification, not for humans.

**Interactive REPL — `chat_multi()` (`main.py:245`), the default mode**
The auditor-facing surface.

```
python main.py            -> chat_multi()   (machine 3, live inspector)
python main.py --basic    -> chat()         (machine 1)
python main.py --multi    -> multi_demo()   (machine 3, scripted)
```

How it works — the REPL **does not orchestrate the baton-passing; the graph
does.** One `app.stream()` per typed line runs the entire two-loop machine, and
each chunk is one node finishing.

| Function | Line | Job |
|---|---|---|
| `LIVE_THREAD` | 165 | the one locker (`chat-live`) |
| `LIVE_CONTEXT` | 169 | `conversation_id` / `user_id` / `email`, first turn only |
| `fmt_args` | 176 | one-line tool args (nested dicts inlined) |
| `clip` | 188 | whitespace-collapse + truncate |
| `apply_stack` | 194 | display-only mirror of the reducer |
| `print_patch` | 204 | the inspector: node patch → plain language |
| `run_multi_turn` | 225 | one turn: send, stream, print, return stack |
| `chat_multi` | 245 | the REPL loop |

`print_patch` reads exactly what the node **returned** (not the whole board) and
prints one of: `[stack: ...]`, `ACT tool(args)`, `OBSERVE ...`, `says: ...`.
After the stream, `run_multi_turn` re-reads `dialog_state` from
`get_state(...)` as the authoritative post-turn stack.

**The reserved branch for A04:** when `interrupt()` exists, `app.stream` will
yield a chunk containing `__interrupt__`; the REPL adds one branch — print the
proposal, ask `approve? [y/n]`, then `app.invoke(Command(resume="y"), config)`.
Everything else is unchanged.

---

## §7B. Machine 4 (Goal 1) — RAG Pipeline, Optimizations & Standalone FAQ Agent

Unlike machines 1–3, Goal 1 has **no `FAKE_LLM` branches**. Offline correctness is
tested via deterministic `pytest` fixtures (`HashEmbeddings` + `tmp_path`), and
live accuracy is measured against OpenRouter via `rag.eval_runner`.

### §7B.1 Multi-file & multimodal ingestion (`rag/ingest.py`, `rag/multimodal.py`, `config.py`)

```
data/ (.md, .pdf, .txt, .png, .jpg, .jpeg, .webp)
  ├── .md             -> MarkdownHeaderTextSplitter (#, ##, ###) -> modality="text"
  ├── .pdf            -> PyMuPDF extract_pdf_multimodal()
  │                      ├── tables -> GFM Markdown table           -> modality="table"
  │                      ├── digital text (>=50 ch)                -> modality="text"
  │                      ├── scanned (<50 ch) -> RapidOCR ONNX     -> modality="ocr"
  │                      └── images (>=120px, <3 pages) -> SHA-256 cache -> OpenRouter VLM / RapidOCR fallback
  ├── .png/.jpg/.webp -> load_image_file() (SHA-256 cache -> VLM / OCR)
  └── .txt            -> full file read                          -> modality="text"
        │
        ▼
chunk_documents(chunk_size=700, chunk_overlap=100, keep_separator="end")
  -> preserves table chunks whole up to 1,400 chars
  -> prepend "[source > section]\n" + attach modality + chunk_id = "{source}:{idx}"
        │
        ▼
OpenRouter embeddings (nvidia/nemotron-3.5-embed-1b:free, 2048-d, chunk_size=64,
  check_embedding_ctx_length=False) -> local Chroma (storage/chroma/, hnsw:space=cosine)
```

Key ingestion optimizations:
1. **`_clean_pdf_text()` / `clean_extracted_text()`:** Collapses word-per-line `\n \n` artifacts while keeping real paragraph breaks.
2. **Table integrity + `keep_separator="end"`:** Preserves Markdown tables intact up to `1,400` chars so rows stay joined to column headers, and keeps sentence periods attached at chunk ends.
3. **Noise & cost guards (`rag/multimodal.py`):** Skips `< 120×120` icons and repeated `>= 3`-page header/footer logos, runs RapidOCR conditionally on scanned pages, caches VLM captions by SHA-256 under `storage/media_cache/`, and logs `WARNING` on VLM errors before falling back to OCR.
4. **Contextual prefix, modality & deterministic `chunk_id`:** Prepending `[source > section]` gives embeddings and BM25 shared context while tagging `modality` (`text`, `table`, `ocr`, `image_caption`) in retrieved observations.
5. **Embedding config (`config.py`):** `check_embedding_ctx_length=False` prevents `tiktoken` from crashing on OpenRouter model slugs; `chunk_size=64` batches 64 chunks cleanly; `_EOL_EMBEDDING_FALLBACKS` warns and redirects retired slugs.

### §7B.2 Hybrid retrieval, query transform, reranking & guardrails (`rag/`)

```text
query ─► check_input_guardrail() ─► QueryTransformer (multi_query / decompose / hyde / auto / none)
                                           │
                   1 batched embed_documents(dense_queries)
                   ├──► Chroma MMR per dense query (fetch_k=20, k=8, lambda_mult=0.6) ──┐
                   └──► BM25Okapi per search query (k=8, hyphen-aware tokenize())      ──┴──► rrf_fuse_lists() [chunk_id]
                                                                                                    │
                                                                                         top ~12 candidates
                                                                                                    │
                                                                                                    ▼
                                                                     OpenRouter /rerank against ORIGINAL query (top_n=4)
                                                                       ├── score >= 0.038 ─► reorder_lost_in_middle() [1,3,4,2]
                                                                       ├── all < 0.038    ─► [] (OOS filtered, no fallback)
                                                                       └── error / empty  ─► log WARNING ─► rrf_fallback ─► reorder
```

Key retrieval optimizations:
1. **Code-level query transformation (`rag/query_transform.py`):** Supports `multi_query` (default), `decompose`, `hyde` (dense-only via `dense_extra_queries`), heuristic `auto`, and `none`, with `WARNING`-logged fallback to `[original_query]` on error.
2. **Batched embeddings + `rrf_fuse_lists()`:** Calls `embed_documents(dense_queries)` once per retrieve call and merges all MMR and BM25 lists by `chunk_id`.
3. **Hyphen-aware `tokenize()`:** Indexes both `vpn-403` and `vpn` + `403`, catching exact form/error codes (`HR-01`, `HR-02`, `FIN-04`, `VPN-403`) that dense embeddings blur.
4. **Calibrated `min_score=0.038` cutoff on `original_query`:** Reranks strictly against the unmodified user query so query expansion boosts recall without letting out-of-scope queries drift above `0.038`.
5. **Explicit fallback `WARNING` logging + U-shape reorder:** Logs `WARNING` with exception details before falling back to RRF, and applies `reorder_lost_in_middle()` (`[1, 3, 4, 2]`) with zero extra API calls.
6. **Deterministic input guardrails (`rag/guardrails.py`):** Blocks empty, `>1000`-char, and prompt-injection inputs before LLM/retrieval calls without blocking legitimate IT `.env` policy questions.

### §7B.3 How the FAQ Agent is built (`faq_agent.py`)

- **Factory:** `build_faq_agent(checkpointer=None, max_searches_per_turn=2)` uses LangChain 1.x `create_agent(...)` with `get_llm(temperature=0)` and `[search_policies]`.
- **Stateless by design:** `checkpointer=None` by default so Goal 3's parent `StateGraph` owns persistence (`SqliteSaver`); standalone CLI (`--faq`) and `ui_server.py` pass `InMemorySaver()`.
- **Loop guard (`ToolCallLimitMiddleware` + `recursion_limit=16`):** Small free models loop on `search_policies` when an out-of-scope topic sounds policy-related or when a document only partially covers a question. `ToolCallLimitMiddleware(tool_name="search_policies", run_limit=2, exit_behavior="continue")` blocks a 3rd search in the same turn with a `ToolMessage` directive, forcing a grounded final answer. `recursion_limit=16` accommodates the middleware's extra `.after_model` graph step (`3` steps per tool call).
- **Prompt discipline (`FAQ_PROMPT`):** Converts user questions into concise keywords, decomposes multi-part questions, requires `[source > section]` citations, and instructs partial-coverage honesty (state what the document covers and note omitted sub-cases).
- **Studio registration (`langgraph.json`):** `get_faq_graph()` zero-arg wrapper exposes `"faq-agent"` to `python -m langgraph_cli dev`.

### §7B.4 Live Chat Platform UI Bridge (`ui_server.py`, `main.py --ui`)

Serves `roadmap-docs/chat-platform/` at `/` and implements the `/backend-api/*` REST + SSE contract (`auth/login`, `auth/register`, `conversations`, `conversation/{id}`, `POST /backend-api/f/conversation`) backed by `FAQ_AGENT` + `InMemorySaver` with a 1-attempt 2s retry on transient OpenRouter `429` rate limits.

---

## §8. Defense layers (D8) — where each one actually lives

Principle: **a bad call is information, not an exception.** Failures route back
into the model's context as observations it can learn from.

| # | Layer | Where it lives | What it stops |
|---|---|---|---|
| 1 | **Typed schemas** | `ticket_tools.py:32-63` (Pydantic), `experts.py:70/77` (typed signatures) | malformed arguments; LangChain validates and derives the JSON schema the model must fill |
| 2 | **Error-as-observation** | `experts.py:62` (`_consult` try/except), `agents.py:129-146` (fallback tool node), plus prebuilt `ToolNode`'s own guard | exceptions crashing the graph; unknown tool names |
| 3 | **Iteration seatbelt** | `research.py:99` (`should_continue`), `MAX_ITERATIONS = 5` | an indecisive model looping forever |
| 4 | **HITL gate** | **not built** — planned for A04 (`interrupt()` before `create_ticket`) | irreversible actions taken without a human |

Related backstops that are *not* counted as defense layers:
- The `[]` guard in `update_dialog_stack` (a seeding bug, caught in testing).
- `route_start`'s stack-aware re-entry (D11 — a model-reliability fix).
- LangGraph's default `recursion_limit=25` — the only cap on the **outer** loop
  today (open item, §12).

---

## §9. File map — what every file is for

| File | Lines | Role |
|---|---|---|
| `config.py` | 86 | provider factory; the only vendor-aware file |
| `state.py` | 31 | A01 whiteboard |
| `nodes.py` | 95 | A01 workers + routing |
| `graph.py` | 47 | A01 wiring |
| `experts.py` | 84 | A02 consultant tools + personas |
| `research.py` | 106 | A02 coordinator + seatbelt |
| `research_graph.py` | 37 | A02 wiring (the loop) |
| `agentic.py` | ~130 | A03 state, stack reducer, return node, context injection, `CompleteOrEscalate` |
| `ticket_tools.py` | ~185 | Ticket CRUD tools + mock store, email regex validation, `Pending -> InProgress -> Resolved/Canceled` guard |
| `booking_tools.py` | ~175 | Room Booking CRUD tools + mock store, future-datetime validation, email regex, `Scheduled -> Finished/Canceled` guard |
| `it_tools.py` | ~90 | IT Support `tavily_web_search` (`max_results=5`, `search_depth="advanced"`), strict no-RAG boundary, missing-key/outage `WARNING` fallback |
| `agents.py` | ~290 | Routing schemas (`To*Assistant`), prompts, `make_tool_node_with_fallback`, specialist routers, `FAKE_LLM=1` scripts |
| `agentic_graph.py` | ~135 | Complete 4-specialist `StateGraph` (`route_start`, Primary <-> Ticket/Booking/IT/FAQ) + `ask_multi_agent()` |
| `rag/ingest.py` | ~255 | `.md`/`.pdf`/`.txt`/image ingestion, Multimodal table/OCR/VLM, Chroma + local GraphRAG (`storage/graph.json`) |
| `rag/multimodal.py` | ~270 | Phase 1: PyMuPDF tables/images + RapidOCR + SHA-256 cached VLM (`describe_image`) + `WARNING` fallback |
| `rag/graph_extract.py` | ~225 | Phase 2: Two-tier GraphRAG extraction (deterministic regex/entities + cached optional LLM triples) |
| `rag/graph_store.py` | ~285 | Phase 2: Local NetworkX `MultiDiGraph` + JSON store (`storage/graph.json`) with generic-term OOS guard |
| `rag/query_transform.py` | ~160 | Phase 0: `QueryTransformer` (`multi_query`, `decompose`, `hyde`, `auto`) + `WARNING` fallback |
| `rag/guardrails.py` | ~70 | Phase 0: zero-LLM input length/empty/injection guardrails |
| `rag/retriever.py` | ~385 | Hybrid MMR + BM25 + GraphRAG -> `rrf_fuse_lists` -> OpenRouter rerank + `WARNING` fallback -> U-shape reorder |
| `rag/eval_runner.py` | ~225 | Golden retrieval Hit@4 (`--transform-mode`) + OOS filter + live FAQ agent smoke evaluation |
| `docs/rag-phase0-architecture.md` | — | Phase 0 RAG design & learning guide |
| `docs/rag-phase1-multimodal-guide.md` | — | Phase 1 Lean Multimodal RAG design & learning guide |
| `docs/rag-phase2-graphrag-guide.md` | — | Phase 2 Local GraphRAG design & learning guide |
| `docs/multi-agent-architecture.md` | — | 4-specialist Multi-Agent + Tavily IT Support architecture guide |
| `faq_agent.py` | 95 | Goal 1c: standalone `create_agent` FAQ specialist + `ToolCallLimitMiddleware` + `get_faq_graph()` |
| `ui_server.py` | ~225 | Starlette/Uvicorn `/backend-api/*` SSE bridge for `roadmap-docs/chat-platform/` wired to `ask_multi_agent()` |
| `tests/test_rag.py` | ~435 | Offline deterministic RAG, transform, and guardrail unit tests |
| `tests/test_multimodal.py` | ~195 | Offline multimodal table, OCR, logo filter, SHA-256 cache, and VLM fallback unit tests |
| `tests/test_graph_rag.py` | ~130 | Offline GraphRAG extraction, JSON round-trip, cross-section query, OOS guard, and LLM cache/fallback tests |
| `tests/test_multi_agent.py` | ~155 | Offline Booking, hardened Ticket, IT Tavily fallback/isolation, context injection, and 4-specialist graph tests |
| `tests/test_ui_server.py` | 105 | offline HTTP tests for `ui_server.py` (`TestClient`, stubbed FAQ agent) |
| `tests/test_machines.py` | 189 | offline A01–A03 regression: `FAKE_LLM=1` scripts + pure helpers |
| `tests/rag_eval.json` | 138 | 17 golden eval cases (11 `.md`, 3 `.pdf`, 3 OOS) |
| `main.py` | 363 | entry points: ping / demos / REPLs / `--faq` / `--ui` |
| `AGENTS.md` | 65 | how to write code here (teaching-first rules) |
| `langgraph.json` | 10 | LangGraph Studio registration (A01–A03 + `faq-agent`) |
| `requirements.txt` | 16 | LangChain 1.x, LangGraph 1.x, Chroma, BM25, pypdf, pytest |
| `env.example` | — | `.env` template |
| `data/` | — | RAG sources (`.md` + gitignored `*.pdf`) |

---

## §10. Run book

```bash
# ingest RAG corpus (data/ -> storage/chroma/)
./.venv/bin/python -m rag.ingest

# offline RAG unit tests (keyless)
./.venv/bin/pytest -v tests/test_rag.py

# live golden retrieval + FAQ agent eval
./.venv/bin/python -m rag.eval_runner

# standalone FAQ CLI & live chat-platform web UI (port 4180)
./.venv/bin/python main.py --faq "Can interns work from home on Fridays?"
./.venv/bin/python main.py --ui

# LangGraph Studio dev server
./.venv/bin/python -m langgraph_cli dev --port 2024

# provider check (needs a key)
./.venv/bin/python main.py --ping

# machines 1–3
./.venv/bin/python main.py --demo          # routing paths + memory proof
./.venv/bin/python main.py --basic         # interactive keyword chatbot
./.venv/bin/python main.py --research      # ReAct loop + seatbelt proof
./.venv/bin/python main.py                 # DEFAULT: interactive multi-agent chat + inspector
./.venv/bin/python main.py --multi         # scripted two-turn demo

# keyless variants (no API key, no tokens)
FAKE_LLM=1 ./.venv/bin/python main.py --demo
FAKE_LLM=1 ./.venv/bin/python main.py --research
FAKE_LLM=1 ./.venv/bin/python main.py --multi
FAKE_LLM=1 ./.venv/bin/python main.py
```

In the REPL: `quit` / `exit` / Ctrl-C / Ctrl-D to leave.

---

## §11. Verification log — what was actually run

| When | What | Observed |
|---|---|---|
| 2026-11-13 | `--ping` | `pong` from `liquid/lfm-3-1.7b:free` (D1 closed) |
| 2026-11-13 | `--demo` (keyed) | 3 routing paths + memory; separate lockers |
| 2026-11-13 | `--research` (keyless) | scripted loop: expert 1 → expert 2 → synthesis |
| 2026-11-13 | `--research` (keyed) | **two parallel tool_calls in one turn**, synthesized at iteration 2 |
| 2026-11-13 | `--research` (keyed, budget 1) | seatbelt cut the loop after 1 coordinator turn |
| 2026-11-13 | `--multi` (keyed) | turn 2 re-entered `ticket_agent` directly (D11), `create_ticket` with email injected, ticket stored |
| 2026-11-13 | schema wire-format check | nested `CreateTicket` schema inlines correctly via `convert_to_openai_tool` (my `.args` test was the bug, not the code) |
| 2026-11-20 | `pytest -v tests/test_rag.py` | **9 passed in 12.30s** (hyphen tokenization, RRF `chunk_id`, rerank fallback, `min_score` OOS cutoff, idempotent reset, `.txt` & `_clean_pdf_text`) |
| 2026-11-20 | `python -m rag.ingest` | **187 chunks** across 3 files (`fpt_hr_policy.md`: 5, `fpt_it_security_policy.md`: 3, `fpt_japan_case_study.pdf`: 179) |
| 2026-11-20 | `python -m rag.eval_runner` | **Hit@4: 11/11 (100%)** (`0.0633–0.2537`), **OOS filtered (`k=0`): 2/2 (100%)**, and 3 FAQ smoke checks passed |
| 2026-11-20 | `main.py --ui` (:4180) | `GET /` `200`, `/backend-api/conversations` `200`, SSE `/backend-api/f/conversation` streamed PDF facts citing `[fpt_japan_case_study.pdf > p.8]` |

Defenses exercised live: layer 1 (bogus status → `ValidationError` at the
boundary), layer 2 (missing creds / unknown ticket id → `TOOL ERROR`
observations), layer 3 (seatbelt + `ToolCallLimitMiddleware` on `faq_agent`), plus D11 re-entry.

Known cosmetic issue: the model often skips visible THINK prose (empty
`content` before `tool_calls`). The ReAct chain is still correct — message
types carry it.

---

## §12. What does NOT exist yet

| Missing | Blocks on | Notes |
|---|---|---|
| **Goal 3 — FAISS response cache** | nothing | `0.85` similarity threshold, 24h TTL for FAQ & IT Support |
| **Goal 4 — HITL interrupts** | nothing | defense layer 4: `interrupt_before` / confirmation gate on mutating Ticket & Booking tools |
| **Goal 4 — Durable `SqliteSaver` persistence** | nothing | swap `InMemorySaver` → `SqliteSaver` (`checkpoints.db`) + thread management |
| **MCP server / client** *(deferred)* | optional | expose FPT policy, ticket, and booking tools over `FastMCP` when requested |
| **FastAPI backend / Docker / Kong** *(optional)* | optional | deferred (D5); `ui_server.py` provides a dev bridge until then |

---

## §13. Decisions (full text in `../roadmap-docs/final-project-notes.md`)

| # | Decision |
|---|---|
| D1 | OpenRouter via `ChatOpenAI` + custom `base_url`; model in `.env` |
| D2 | `FSoft_HR.pdf` is a placeholder; ingestion must be structure-agnostic |
| D3 | Own repo at `~/Projects/fpt-customer-chatbot-ai` |
| D4 | **Assistant writes the code; the user stays in control by understanding it** |
| D5 | No exam pressure, no deliverable polish — working mechanics only |
| D6 | `liquid/lfm-3-1.7b:free` — watch tool-call reliability; swap = one env line |
| D7 | Ticket/Booking mocks are **permanent** until a real backend; schemas are contract-first |
| D8 | Four defense layers, in build order (§8) |
| D9 | Handoff = transfer tools for entry + `CompleteOrEscalate` for return |
| D10 | Explanations use harness language (§2) |
| D11 | Stack-aware re-entry at `START` — justified deviation from the official pattern |

---

## §14. Anticipated questions → where the answer is

| Question | Answer |
|---|---|
| What does `chatbot_node` actually do? | §5.2 — injects persona at call time, calls LLM, returns one message |
| Why isn't the system message in state? | §5.2 — the reducer appends, so it would land at the end of history |
| What does `route_intent` do? | §5.2 — scans backwards for the last human message, maps keywords to a node name |
| What does `detect_intent` do / is it used? | §5.2 — keyword gate; used *by* `route_intent`; will be replaced by LLM routing later |
| What is `thread_id`? | §2 — a locker label; one conversation's drawer |
| What does the checkpointer affect? | §5.4, §7.7 — persistence between turns; with `SqliteSaver`, across restarts |
| Why is `add_messages` important? | §2, §5.1 — append-not-replace; it is what makes history survive |
| What is a reducer? | §2, §7.2 — merges a node's patch into the current state |
| Why does `update_dialog_stack` return `"pop"` as a string? | §7.2 — one instruction slot, three meanings (push / pop / no-op) |
| Why is `CompleteOrEscalate` never executed? | §7.2 — it is a return-leg baton, intercepted by a conditional edge |
| Why not use the prebuilt `ToolNode` in machine 3? | §7.4 — ours also injects context and converts every error into an observation |
| What happens when a tool fails? | §8 — an error string becomes a `ToolMessage` observation; nothing raises |
| What stops an infinite tool loop? | §8 layer 3 — `should_continue`'s budget check |
| What stops an infinite handoff loop? | §12 — nothing explicit yet; `recursion_limit=25` is the only backstop |
| Why does turn 2 skip the Primary? | §7.5 — `route_start` re-enters at the top of the stack (D11) |
| Where does the email in `create_ticket` come from? | §7.2 — `inject_user_context`, from state, not from the model |
| Why is the ticket store a dict? | §7.3 — D7; contract-first stub, body-only swap later |
| What is the REPL printing? | §7.7 — one node's patch at a time, plus the authoritative stack after the turn |
| What is `FAKE_LLM` for? | §3 — keyless verification of the whole machine |
| What's the next thing to build? | §12 top two rows — A04 HITL + `SqliteSaver` |
| Where do I add a new specialist? | §7.5 — one entry node, one conditional edge, add it to `wired` and `PRIMARY_ROUTES` |

---

## §15. Glossary — plain meanings

- **Agent** — an LLM with a persona, a tool list, and a job.
- **Baton** — control of the conversation. One holder at a time.
- **Board / whiteboard** — the state dict; every worker reads and writes it.
- **Clerk** — the checkpointer; saves and restores boards.
- **Compile** — freeze the node/edge map into a runnable machine.
- **Conditional edge** — a signpost: a function returns a word, a dict maps the
  word to the next node.
- **Handoff** — transferring the baton from one agent to another.
- **Inner loop** — the ReAct loop inside one specialist.
- **Locker** — one `thread_id`'s saved board.
- **Mock / stub** — a stand-in whose *interface* is real even though its body is
  an in-memory dict.
- **Node** — one worker: `(state) -> patch`.
- **Observation** — the result of an action, fed back as a message.
- **Outer loop** — the Primary ⇄ specialist baton-pass loop.
- **Patch** — the dict a node returns: only what changed.
- **Reducer** — the merge rule for a state field.
- **ReAct** — Reason + Act: think, call a tool, read the result, repeat.
- **Seatbelt** — a hard iteration cap enforced by code, not the model.
- **Signpost** — see *conditional edge*.
- **Stack (dialog stack)** — the call stack of who owns the conversation.
- **State** — the shared data passed between nodes.
- **Tool call** — the model asking to run a function, with arguments.
- **Transfer tool** — a schema-only pseudo-tool that means "hand over the baton".