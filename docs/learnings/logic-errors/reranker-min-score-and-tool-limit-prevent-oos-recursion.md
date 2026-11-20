---
title: Reranker min_score cutoff and ToolCallLimitMiddleware prevent OOS recursion loops
category: logic-errors
module: "rag/retriever.py, faq_agent.py"
tags: [rag, reranker, langgraph, recursion-limit, middleware]
problem_type: logic-error
date: 2026-11-20
---

# Reranker min_score cutoff and ToolCallLimitMiddleware prevent OOS recursion loops

## Problem

Out-of-scope queries that still sounded HR/policy-related (e.g., gym membership reimbursement and pet insurance) and partial-coverage sub-questions (e.g., asking which emergency WFH form full-time employees submit when `fpt_hr_policy.md` only defines `HR-02` for interns/probationary staff) sent the `liquid/lfm-3-1.7b:free` FAQ agent into repeated `search_policies` retries until LangGraph raised `GraphRecursionError`.

## Symptoms

- Live test failure: `langgraph.errors.GraphRecursionError: Recursion limit of 10 reached without hitting a stop condition.`
- `search_policies` was called 5 times in a single turn with slight keyword rephrasings (`"gym membership reimbursement"`, `"gym"`, `"pet insurance"`, `"\"gym membership\""`, `"pet insurance FPT"`).
- Reranker scores for out-of-scope chunks were `0.0221–0.0344`, compared with `0.0633–0.2537` for true in-scope hits (`0.0387` lowest useful secondary chunk).

## What Didn't Work

- Relying on prompt instructions alone (`"try one rephrased synonym query"`) did not stop small open models when `search_policies` kept returning 4 plausible-looking chunks.
- Adding `ToolCallLimitMiddleware(run_limit=3)` while leaving `recursion_limit=12` still hit `GraphRecursionError` because `ToolCallLimitMiddleware` adds an `.after_model` node, turning each tool cycle into 3 LangGraph steps (`model` -> `after_model` -> `tools`) instead of 2.

## Solution

1. **Calibrated `min_score=0.038` in `PolicyRetriever` (`rag/retriever.py`):** Filter out reranked chunks below `min_score`, and return `reranked_docs` directly whenever the reranker returned a non-empty `ranked` list (`if ranked: return reranked_docs`) instead of falling through to `rrf_fallback` when all chunks are filtered out.
2. **Hard per-turn search budget (`faq_agent.py`):** Attach `ToolCallLimitMiddleware(tool_name="search_policies", run_limit=2, exit_behavior="continue")` to `create_agent(...)` and raise default `recursion_limit` from `10` to `16` in `ask_faq()` and `main.py` (`chat_faq`).
3. **Partial-coverage grounding in `FAQ_PROMPT` (`faq_agent.py`):** Instruct the agent to state what the retrieved section specifies and explicitly note when the exact sub-case is omitted.

## Why This Works

Returning `[]` (`"No relevant FPT policy documents found for that query."`) when `rerank_score < 0.038` removes distracting low-relevance context on out-of-scope queries, while keeping `if ranked:` separate from `except Exception:` ensures `rrf_fallback` still runs on API failure without leaking out-of-scope chunks. For partial-coverage queries where real chunks *do* exceed `0.038`, `ToolCallLimitMiddleware` guarantees at most 2 searches execute per turn and forces a grounded answer well within `recursion_limit=16`.

## Prevention

- Unit test `test_retriever_min_score_filters_out_of_scope_without_rrf_fallback` in `tests/test_rag.py` verifies `retrieve()` returns `[]` rather than falling back to RRF when scores fall below `min_score`.
- `rag/eval_runner.py` checks `OOS filtered (k=0): 2/2 (100%)` and tests `"What is the FPT Software policy on gym membership reimbursement and pet insurance?"` live.

## References

0
