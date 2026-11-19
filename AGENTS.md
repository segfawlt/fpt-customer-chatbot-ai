# AGENTS.md — how to write code in this repo

## Who reads this code

The user is a beginner learning AI engineering by building this project step by
step (roadmap assignments → final project). The code is **teaching material
first, production second**. The user must be able to read every file and
understand what it does without asking.

## Style rules

- **Beginner-friendly above all**: short functions, obvious names, minimal
  abstraction, no clever tricks, no premature optimization.
- **Comments explain WHY and the mental model**, not the what. This repo has a
  shared vocabulary — use it in comments when a concept first appears:
  - `AgentState` = the whiteboard every worker reads/writes
  - node = a worker doing one job, returning a *patch* (changed fields only)
  - reducer (`add_messages`) = "new notes append, nothing gets erased"
  - conditional edge = the signpost / arrow that phones a routing function
  - checkpointer = the clerk; `thread_id` = the locker label
  - ReAct loop = Think → Act (tool_call) → Observe (ToolMessage) → repeat
  - When the user asks to understand a concept, prefer **harness-language**
    mappings (transfer tool ≈ baton-pass, not fork-join; HITL ≈ PreToolUse
    hook; mock tools ≈ stubs with production contracts) — see notes D10.
- **Split files freely** — many small files beat one big one. Keep the existing
  split: `state.py` (state), `nodes.py` (workers), `graph.py` (wiring only,
  no business logic), `config.py` (provider plumbing).
- Match the assignment spec's task order when implementing roadmap material,
  and explain each control point to the user as it's built.

## Conventions already established (do not break)

- **Provider plumbing is ours, not the roadmap's**: everything vendor-specific
  lives in `config.py` + `.env` (`env.example` is the template). Provider is
  OpenRouter via OpenAI-compatible `ChatOpenAI` (decision D1 in
  `~/Projects/ai-roadmap/final-project-notes.md`). Never hardcode a vendor or
  model in node code.
- **`FAKE_LLM=1` offline mode**: any code that calls the LLM must work with
  `FAKE_LLM=1` (canned replies) so the machine can be verified keyless before
  spending tokens.
- **Mock tools are permanent stubs** (decision D7): Ticket/Booking mocks keep
  **contract-first schemas** (typed Pydantic-style signatures) so a future real
  FastAPI backend bolts in with zero agent-code changes. Never let a mock's
  schema drift from the exam's data-model tables.
- **Bad tool calls are information, not exceptions** (decision D8): tools catch
  their own errors and return the error as a string observation into the
  model's context (try → error-string); typed schemas validate at the boundary;
  `max_iterations` seatbelt stays in every ReAct loop; HITL gates irreversible
  ops (added at A04). Never raise past the graph from a tool body.
- **`main.py` modes**: `--ping` (connectivity), `--demo` (scripted verification
  run with node trace), default (interactive chat).
- **Verify every task before presenting it**: run keyless first, then keyed.
  Report real output, never "should work".
- **No deliverable polish** (decision D5): no screenshots, submission formats,
  exam paperwork. Build working mechanics only.

## Scope guardrails

- Roadmap-covered concepts (LangGraph patterns, RAG, agents) follow the spec in
  `~/Projects/ai-roadmap/ai/agents/practice/*.md` — don't invent architecture
  beyond the current stage.
- Decisions and deviations are logged in
  `~/Projects/ai-roadmap/final-project-notes.md` (D1–D6). Read it before making
  structural choices; log new decisions there.
- Never commit `.env`; `data/*.pdf` stays gitignored too.
