# Learnings Index

Indexed catalog of durable lessons captured by the `compound` skill. Check entries with relevant
tags before non-trivial work.

## Pending Terms

## Promote Candidates

Lessons referenced 3+ times. Promotion is a user decision.

## logic-errors/

- [Reranker min_score cutoff and ToolCallLimitMiddleware prevent OOS recursion loops](./logic-errors/reranker-min-score-and-tool-limit-prevent-oos-recursion.md) — Prevents `GraphRecursionError` on out-of-scope or partially covered policy queries by filtering low-score rerank chunks without RRF fallback and enforcing a per-turn search budget. `#rag #reranker #langgraph #recursion-limit #middleware`

## integration-issues/

- [Normalize pypdf word-per-line newlines before RecursiveCharacterTextSplitter](./integration-issues/pypdf-word-per-line-whitespace-normalization.md) — Collapses `\n \n` word-per-line PDF extraction artifacts and sets `keep_separator="end"` so chunks stay semantically intact. `#rag #pypdf #chunking #pdf-ingestion`
