"""Automated RAGAS-style evaluation & 4-architecture RAG benchmark runner.

Compares four retrieval setups over the golden dataset (`tests/rag_eval.json`):
  1. naive_dense    — Chroma MMR dense-only, no BM25, no query transform, no graph, no reranker
  2. hybrid_rrf     — Dense MMR + BM25 RRF fusion, no query transform, no graph, no reranker
  3. hybrid_rerank  — Multi-query + Dense MMR + BM25 + Cross-Encoder rerank (`0.038` OOS gate)
  4. full_graph_rag — Hybrid + Rerank + Multi-query + Local NetworkX GraphRAG

Optionally (`--with-generation`) runs `AGENT_EVAL_CASES` through `ask_faq()` and scores
RAGAS-style Answer Relevancy and Faithfulness alongside latency & token traces.
"""

import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from langchain_core.messages import ToolMessage

import config
from config import CHROMA_DIR, PROJECT_ROOT, get_embeddings, get_llm, has_api_key
from faq_agent import ask_faq
from rag.eval_runner import AGENT_EVAL_CASES, _normalize_text, _REFUSAL_MARKERS, ensure_ingested
from rag.retriever import PolicyRetriever

logger = logging.getLogger(__name__)

_TRANSIENT_CODES = ("429", "502", "503", "504", "ratelimit", "rate limit", "timeout")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
        "about", "fpt", "policy", "document", "documents", "section",
    }
)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    score = float(np.dot(va / na, vb / nb))
    return max(0.0, min(1.0, score))


def _lexical_faithfulness(answer: str, context: str) -> float:
    """Deterministic fallback score: fraction of non-stopword answer terms/numbers present in context."""
    ans_tokens = {
        tok for tok in re.findall(r"[a-z0-9_-]{3,}|\b\d{1,2}\b", _normalize_text(answer))
        if tok not in _STOPWORDS
    }
    if not ans_tokens:
        return 1.0
    ctx_norm = _normalize_text(context)
    supported = sum(1 for tok in ans_tokens if tok in ctx_norm)
    return round(supported / len(ans_tokens), 4)


def score_faithfulness(
    question: str,
    answer: str,
    context: str,
    judge_llm=None,
    should_refuse: bool = False,
) -> tuple[float, str]:
    """Score answer faithfulness against retrieved context via LLM judge or lexical fallback."""
    if not (answer or "").strip():
        return 0.0, "empty_answer"
    low = _normalize_text(answer)
    is_refusal = any(m in low for m in _REFUSAL_MARKERS)
    if not (context or "").strip():
        if is_refusal:
            return 1.0, "grounded_oos_refusal"
        return 0.0, "no_context"
    if should_refuse and is_refusal:
        return 1.0, "grounded_oos_refusal"

    if config.FAKE_LLM and judge_llm is None:
        return _lexical_faithfulness(answer, context), "lexical_fallback"

    llm = judge_llm or get_llm(temperature=0)
    prompt = (
        "You are a strict RAG faithfulness evaluator. Given QUESTION, CONTEXT, and ANSWER, "
        "score from 0.0 to 1.0 what fraction of factual claims in ANSWER are directly "
        "supported by CONTEXT (1.0 = fully grounded, 0.0 = fabricated). "
        "If ANSWER honestly states that the documents do not contain information about "
        "the question without fabricating rules or numbers, score it 1.0. "
        'Reply with JSON only: {"score": <float>, "reason": "<short reason>"}.\n\n'
        f"QUESTION: {question}\n\n"
        f"CONTEXT:\n{context[:5000]}\n\n"
        f"ANSWER:\n{answer[:2000]}"
    )
    try:
        resp = llm.invoke(prompt)
        raw = str(getattr(resp, "content", resp) or "").strip()
        match = re.search(r"\{[\s\S]*?\}", raw)
        if match:
            parsed = json.loads(match.group(0))
            val = float(parsed.get("score", 0.0))
            return max(0.0, min(1.0, round(val, 4))), str(parsed.get("reason", "llm_judge"))[:120]
    except Exception as exc:  # noqa: BLE001 - fall back to lexical overlap on judge failure
        logger.warning("Faithfulness judge failed (%s); using lexical fallback", exc)
    return _lexical_faithfulness(answer, context), "lexical_fallback"


def score_answer_relevancy(
    question: str,
    answer: str,
    embedding_fn=None,
) -> float:
    """Compute embedding cosine similarity between question and answer."""
    if not (question or "").strip() or not (answer or "").strip():
        return 0.0
    if config.FAKE_LLM and embedding_fn is None:
        q_toks = set(re.findall(r"[a-z0-9]+", _normalize_text(question)))
        a_toks = set(re.findall(r"[a-z0-9]+", _normalize_text(answer)))
        return round(len(q_toks & a_toks) / max(1, len(q_toks)), 4)
    emb = embedding_fn or get_embeddings()
    try:
        vecs = emb.embed_documents([question, answer])
        if len(vecs) == 2:
            return round(_cosine_sim(vecs[0], vecs[1]), 4)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Answer relevancy embedding failed: %s", exc)
    return 0.0


def _retrieve_with_retry(retriever: PolicyRetriever, query: str, **kwargs) -> list:
    backoffs = (1.5, 3.0, 6.0)
    for attempt in range(len(backoffs) + 1):
        try:
            return retriever.retrieve(query, **kwargs)
        except Exception as exc:  # noqa: BLE001
            low = str(exc).lower()
            if attempt < len(backoffs) and any(tok in low for tok in _TRANSIENT_CODES):
                time.sleep(backoffs[attempt])
                continue
            raise
    return []


def build_architecture_configs(
    persist_dir: Path = CHROMA_DIR,
    embedding_fn=None,
    rerank_fn=None,
    graph_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Construct the 4 benchmarked RAG retriever configurations."""
    no_rerank = lambda _q, _docs, _top_n: []  # noqa: E731
    return [
        {
            "name": "naive_dense",
            "label": "Naive Dense (MMR only)",
            "retriever": PolicyRetriever(
                persist_dir=persist_dir,
                embedding_fn=embedding_fn,
                rerank_fn=no_rerank,
                transform_mode="none",
                use_graph=False,
                graph_path=graph_path,
            ),
            "retrieve_kwargs": {"top_n": 4, "bm25_k": 0},
        },
        {
            "name": "hybrid_rrf",
            "label": "Hybrid RRF (Dense + BM25)",
            "retriever": PolicyRetriever(
                persist_dir=persist_dir,
                embedding_fn=embedding_fn,
                rerank_fn=no_rerank,
                transform_mode="none",
                use_graph=False,
                graph_path=graph_path,
            ),
            "retrieve_kwargs": {"top_n": 4, "bm25_k": 8},
        },
        {
            "name": "hybrid_rerank",
            "label": "Hybrid + Transform + Rerank",
            "retriever": PolicyRetriever(
                persist_dir=persist_dir,
                embedding_fn=embedding_fn,
                rerank_fn=rerank_fn,
                transform_mode="none" if (config.FAKE_LLM and embedding_fn is not None) else "multi_query",
                use_graph=False,
                graph_path=graph_path,
            ),
            "retrieve_kwargs": {"top_n": 4, "bm25_k": 8},
        },
        {
            "name": "full_graph_rag",
            "label": "Full Stack (+ GraphRAG)",
            "retriever": PolicyRetriever(
                persist_dir=persist_dir,
                embedding_fn=embedding_fn,
                rerank_fn=rerank_fn,
                transform_mode="none" if (config.FAKE_LLM and embedding_fn is not None) else "multi_query",
                use_graph=True,
                graph_path=graph_path,
            ),
            "retrieve_kwargs": {"top_n": 4, "bm25_k": 8},
        },
    ]


def evaluate_retrieval_architecture(
    cfg: dict[str, Any],
    cases: list[dict[str, Any]],
    sleep_s: float = 0.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run all golden cases against one retrieval architecture and aggregate metrics."""
    retriever: PolicyRetriever = cfg["retriever"]
    kwargs = dict(cfg.get("retrieve_kwargs") or {})

    in_scope_total = 0
    in_scope_hits = 0
    oos_total = 0
    oos_filtered = 0
    recalls: list[float] = []
    precisions: list[float] = []
    latencies_ms: list[float] = []
    misses: list[str] = []

    if verbose:
        print(f"[benchmark] retrieval: {cfg['name']} ({len(cases)} cases)...", flush=True)

    for idx, case in enumerate(cases):
        if idx > 0 and sleep_s > 0:
            time.sleep(sleep_s)
        t0 = time.perf_counter()
        docs = _retrieve_with_retry(retriever, case["query"], **kwargs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if verbose:
            print(f"  [{cfg['name']}] {idx + 1}/{len(cases)} {case['id']} ({latencies_ms[-1]:.0f}ms)", flush=True)

        sources = [str(doc.metadata.get("source", "")) for doc in docs]
        combined = _normalize_text("\n".join(doc.page_content for doc in docs))

        if case.get("should_refuse"):
            oos_total += 1
            if len(docs) == 0:
                oos_filtered += 1
            else:
                misses.append(f"{case['id']}:oos_leaked({len(docs)})")
            continue

        in_scope_total += 1
        expected_sources = list(case.get("expected_sources") or [])
        expected_terms = list(case.get("expected_terms") or [])

        src_ok = all(src in sources for src in expected_sources)
        term_matches = sum(1 for term in expected_terms if _normalize_text(term) in combined)
        recall = (term_matches / len(expected_terms)) if expected_terms else 1.0
        precision = (
            sum(1 for src in sources if src in expected_sources) / len(sources)
            if sources
            else 0.0
        )
        recalls.append(recall)
        precisions.append(precision)

        if src_ok and term_matches == len(expected_terms):
            in_scope_hits += 1
        else:
            misses.append(case["id"])

    return {
        "name": cfg["name"],
        "label": cfg["label"],
        "in_scope_hits": in_scope_hits,
        "in_scope_total": in_scope_total,
        "hit_at_4": round(in_scope_hits / in_scope_total, 4) if in_scope_total else 0.0,
        "oos_filtered": oos_filtered,
        "oos_total": oos_total,
        "oos_rejection": round(oos_filtered / oos_total, 4) if oos_total else 0.0,
        "context_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "context_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0,
        "failed_cases": misses,
    }


def evaluate_generation_suite(
    cases: Optional[list[dict[str, Any]]] = None,
    ask_fn: Callable[[str], dict] = lambda q: ask_faq(q, thread_id=f"bench-{abs(hash(q)) % 100000}"),
    embedding_fn=None,
    judge_llm=None,
    sleep_s: float = 0.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run RAGAS-style Answer Relevancy + Faithfulness across FAQ agent cases."""
    eval_cases = cases if cases is not None else AGENT_EVAL_CASES
    results: list[dict[str, Any]] = []
    backoffs = (3.0, 6.0, 12.0)

    if verbose:
        print(f"[benchmark] generation RAGAS suite ({len(eval_cases)} cases)...", flush=True)

    for idx, case in enumerate(eval_cases):
        if idx > 0 and sleep_s > 0:
            time.sleep(sleep_s)
        res = None
        t0 = time.perf_counter()
        for attempt in range(len(backoffs) + 1):
            try:
                res = ask_fn(case["query"])
                break
            except Exception as exc:  # noqa: BLE001
                low = str(exc).lower()
                if attempt < len(backoffs) and any(tok in low for tok in _TRANSIENT_CODES):
                    time.sleep(backoffs[attempt])
                    continue
                raise
        assert res is not None
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if verbose:
            print(f"  [generation] {idx + 1}/{len(eval_cases)} {case['id']} answered", flush=True)

        answer = str(res.get("answer") or "")
        messages = res.get("messages") or []
        tool_contexts = [
            str(m.content) for m in messages
            if isinstance(m, ToolMessage) and "No relevant FPT policy" not in str(m.content)
        ]
        context = "\n\n".join(tool_contexts)

        faith, faith_mode = score_faithfulness(
            case["query"],
            answer,
            context,
            judge_llm=judge_llm,
            should_refuse=bool(case.get("should_refuse")),
        )
        relevancy = score_answer_relevancy(case["query"], answer, embedding_fn=embedding_fn)
        norm_ans = _normalize_text(answer)
        expected_terms = list(case.get("expected_terms") or [])
        terms_ok = all(_normalize_text(t) in norm_ans for t in expected_terms)
        if case.get("should_refuse"):
            case_ok = any(m in norm_ans for m in _REFUSAL_MARKERS)
        else:
            src_ok = (str(case["expected_source"]).lower() in norm_ans) if case.get("expected_source") else True
            case_ok = src_ok and terms_ok
        trace = res.get("trace") or {}
        results.append(
            {
                "id": case["id"],
                "faithfulness": faith,
                "faithfulness_mode": faith_mode,
                "answer_relevancy": relevancy,
                "citation_or_refusal_ok": case_ok,
                "tool_calls": len(res.get("tool_calls") or []),
                "latency_ms": float(trace.get("total_latency_ms") or wall_ms),
                "total_tokens": int(trace.get("total_tokens", 0)),
            }
        )

    n = len(results) or 1
    in_scope_rows = [r for r, c in zip(results, eval_cases) if not c.get("should_refuse")]
    return {
        "cases": results,
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / n, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in results) / n, 4),
        "in_scope_relevancy": round(
            sum(r["answer_relevancy"] for r in in_scope_rows) / max(1, len(in_scope_rows)),
            4,
        ),
        "pass_rate": round(sum(1 for r in results if r["citation_or_refusal_ok"]) / n, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 1),
        "total_tokens": sum(r["total_tokens"] for r in results),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format retrieval architecture comparison + generation RAGAS report as Markdown."""
    lines = [
        "# RAG Architecture & LLMOps Benchmark Report",
        "",
        f"Generated: `{report['generated_at']}` | Golden cases: `{report['eval_case_count']}`",
        "",
        "## Retrieval Architecture Comparison",
        "",
        "| Architecture | Hit@4 | OOS Filter | Context Recall | Context Precision | Avg Latency |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["retrieval"]:
        hit_str = f"{row['in_scope_hits']}/{row['in_scope_total']} ({row['hit_at_4']:.0%})"
        oos_str = f"{row['oos_filtered']}/{row['oos_total']} ({row['oos_rejection']:.0%})"
        lines.append(
            f"| {row['label']} | {hit_str} | {oos_str} | "
            f"{row['context_recall']:.1%} | {row['context_precision']:.1%} | {row['avg_latency_ms']:.1f} ms |"
        )

    gen = report.get("generation")
    if gen:
        lines.extend(
            [
                "",
                "## FAQ Agent RAGAS-Style Evaluation",
                "",
                "| Case | Faithfulness | Relevancy | Citation/Refusal | Tool Calls | Latency | Tokens |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in gen["cases"]:
            lines.append(
                f"| {c['id']} | {c['faithfulness']:.2f} ({c['faithfulness_mode']}) | "
                f"{c['answer_relevancy']:.2f} | {'PASS' if c['citation_or_refusal_ok'] else 'FAIL'} | "
                f"{c['tool_calls']} | {c['latency_ms']:.1f} ms | {c['total_tokens']} |"
            )
        lines.extend(
            [
                "",
                f"- **Avg Faithfulness:** `{gen['avg_faithfulness']:.2%}` | "
                f"**In-Scope Answer Relevancy:** `{gen['in_scope_relevancy']:.2%}` | "
                f"**Citation/Refusal Pass:** `{gen['pass_rate']:.0%}` | "
                f"**Total Tokens:** `{gen['total_tokens']}`",
            ]
        )
    return "\n".join(lines) + "\n"


def run_benchmark(
    eval_path: Path = PROJECT_ROOT / "tests" / "rag_eval.json",
    persist_dir: Path = CHROMA_DIR,
    output_dir: Path = PROJECT_ROOT / "storage",
    with_generation: bool = False,
    embedding_fn=None,
    rerank_fn=None,
    graph_path: Optional[Path] = None,
    judge_llm=None,
    ask_fn: Optional[Callable[[str], dict]] = None,
    sleep_s: float = 0.0,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the full 4-architecture benchmark and persist JSON + Markdown reports."""
    cases = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    configs = build_architecture_configs(
        persist_dir=persist_dir,
        embedding_fn=embedding_fn,
        rerank_fn=rerank_fn,
        graph_path=graph_path,
    )
    retrieval_rows = [
        evaluate_retrieval_architecture(cfg, cases, sleep_s=sleep_s, verbose=verbose)
        for cfg in configs
    ]

    gen_summary = None
    if with_generation:
        gen_summary = evaluate_generation_suite(
            ask_fn=ask_fn or (lambda q: ask_faq(q, thread_id=f"bench-{abs(hash(q)) % 100000}")),
            embedding_fn=embedding_fn,
            judge_llm=judge_llm,
            sleep_s=max(sleep_s, 1.0 if not config.FAKE_LLM else 0.0),
            verbose=verbose,
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_case_count": len(cases),
        "retrieval": retrieval_rows,
        "generation": gen_summary,
    }
    md_text = render_markdown_report(report)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "benchmark_report.md").write_text(md_text, encoding="utf-8")
    return report


if __name__ == "__main__":
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    if not has_api_key():
        raise SystemExit("OPENAI_API_KEY is required to run live rag.benchmark.")
    ensure_ingested()
    include_gen = "--with-generation" in sys.argv
    report = run_benchmark(with_generation=include_gen, sleep_s=0.4, verbose=True)
    print(render_markdown_report(report))
