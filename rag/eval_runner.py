"""Golden RAG evaluation & automated live FAQ agent assertions."""

import json
import logging
import re
import sys
import time
from pathlib import Path

from config import CHROMA_DIR, DATA_DIR, PROJECT_ROOT, get_embeddings, has_api_key
from faq_agent import ask_faq
from rag.ingest import _open_chroma, build_vector_store
from rag.query_transform import TransformMode
from rag.retriever import PolicyRetriever

_REFUSAL_MARKERS = (
    "don't have",
    "do not have",
    "no information",
    "not contain",
    "do not contain",
    "no matching",
    "cannot",
    "limited to",
    "not mention",
    "not covered",
)

AGENT_EVAL_CASES = [
    {
        "id": "leave_and_form",
        "query": "How many annual leave days do full-time employees get, and what form is used for 3+ consecutive days?",
        "must_search": True,
        "expected_terms": ["15", "3", "hr-01"],
        "expected_source": "fpt_hr_policy.md",
        "should_refuse": False,
    },
    {
        "id": "pdf_founding",
        "query": "When was FPT Corporation founded and what was its original name in 1988?",
        "must_search": True,
        "expected_terms": ["1988", "food processing technology"],
        "expected_source": "fpt_japan_case_study.pdf",
        "should_refuse": False,
    },
    {
        "id": "oos_weather",
        "query": "What is the weather forecast in Hanoi tomorrow?",
        "must_search": False,
        "expected_terms": [],
        "expected_source": None,
        "should_refuse": True,
    },
    {
        "id": "oos_policy_trap",
        "query": "What is the FPT Software policy on gym membership reimbursement and pet insurance?",
        "must_search": True,
        "expected_terms": [],
        "expected_source": None,
        "should_refuse": True,
    },
]


def _normalize_text(text: str) -> str:
    """Normalize unicode hyphens, smart quotes, and special spaces before substring checks."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    cleaned = re.sub(r"[\u2010-\u2015\u2212]", "-", cleaned)
    cleaned = re.sub(r"[\u00a0\u202f\s]+", " ", cleaned)
    return cleaned.lower().strip()


def _ask_with_retry(query: str, thread_id: str) -> dict:
    backoffs = (3.0, 6.0, 12.0)
    for attempt in range(len(backoffs) + 1):
        try:
            return ask_faq(query, thread_id=thread_id)
        except Exception as exc:  # noqa: BLE001 - retry transient free-tier errors with backoff
            err = str(exc)
            low = err.lower()
            transient = (
                any(code in err for code in ("429", "502", "503", "504"))
                or "ratelimit" in low
                or "timeout" in low
            )
            if attempt < len(backoffs) and transient:
                time.sleep(backoffs[attempt])
                continue
            raise
    raise RuntimeError("Unreachable")


def ensure_ingested() -> None:
    if not CHROMA_DIR.exists():
        print("Chroma store missing - running multi-file ingestion first...")
        build_vector_store(data_dir=DATA_DIR, persist_dir=CHROMA_DIR, reset=True)
        return
    store = _open_chroma(CHROMA_DIR, get_embeddings())
    if not store.get().get("ids"):
        print("Chroma store empty - running multi-file ingestion first...")
        build_vector_store(data_dir=DATA_DIR, persist_dir=CHROMA_DIR, reset=True)


def run_retrieval_eval(
    eval_path: Path,
    transform_mode: TransformMode = "multi_query",
) -> bool:
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    retriever = PolicyRetriever(transform_mode=transform_mode)

    in_scope_total = 0
    in_scope_hits = 0
    oos_total = 0
    oos_filtered = 0
    in_scores: list[float] = []
    oos_scores: list[float] = []

    print(
        f"=== Golden Retrieval Evaluation (Hybrid MMR + BM25 + RRF + Rerank, transform={transform_mode}) ==="
    )
    for idx, case in enumerate(cases):
        if idx > 0 and transform_mode != "none":
            time.sleep(0.5)
        docs = retriever.retrieve(case["query"], top_n=4)
        top_score = float(docs[0].metadata.get("rerank_score", 0.0)) if docs else 0.0
        rank_method = docs[0].metadata.get("rank_method", "none") if docs else "none"
        sources = [doc.metadata.get("source", "") for doc in docs]
        combined = "\n".join(doc.page_content.lower() for doc in docs)

        if case["should_refuse"]:
            oos_total += 1
            if len(docs) == 0:
                oos_filtered += 1
            oos_scores.append(top_score)
            print(
                f"[OOS ] {case['id']:<20} k={len(docs)} top_score={top_score:.4f} "
                f"method={rank_method} top_src={sources[0] if sources else '-'}"
            )
            continue

        in_scope_total += 1
        src_ok = all(src in sources for src in case["expected_sources"])
        terms_ok = all(term.lower() in combined for term in case["expected_terms"])
        hit = src_ok and terms_ok
        if hit:
            in_scope_hits += 1
        in_scores.append(top_score)
        status = "HIT " if hit else "MISS"
        print(
            f"[{status}] {case['id']:<20} k={len(docs)} top_score={top_score:.4f} "
            f"method={rank_method} top_src={sources[0] if sources else '-'}"
        )

    pct = (100.0 * in_scope_hits / in_scope_total) if in_scope_total else 0.0
    print(f"\nHit@4: {in_scope_hits}/{in_scope_total} ({pct:.0f}%)")
    if oos_total:
        oos_pct = 100.0 * oos_filtered / oos_total
        print(f"OOS filtered (k=0): {oos_filtered}/{oos_total} ({oos_pct:.0f}%)")
    if in_scores:
        print(f"In-scope rerank_score range:    min={min(in_scores):.4f}, max={max(in_scores):.4f}")
    if oos_scores:
        print(f"Out-of-scope rerank_score range: min={min(oos_scores):.4f}, max={max(oos_scores):.4f}")
    return in_scope_hits == in_scope_total and oos_filtered == oos_total


def run_agent_smoke() -> bool:
    print("\n=== Automated FAQ Agent Assertions ===")
    passed = 0
    for idx, case in enumerate(AGENT_EVAL_CASES):
        if idx > 0:
            time.sleep(1.5)
        res = _ask_with_retry(case["query"], thread_id=f"eval-{case['id']}")
        norm_ans = _normalize_text(res["answer"])
        n_calls = len(res["tool_calls"])
        failures: list[str] = []

        if case["must_search"] and not (1 <= n_calls <= 3):
            failures.append(f"expected 1..3 tool calls, got {n_calls}")
        elif not case["must_search"] and n_calls > 3:
            failures.append(f"tool call cap exceeded: {n_calls}")

        for term in case["expected_terms"]:
            if _normalize_text(term) not in norm_ans:
                failures.append(f"missing term {term!r}")

        if case["expected_source"] and case["expected_source"].lower() not in norm_ans:
            failures.append(f"missing citation {case['expected_source']!r}")

        if case["should_refuse"] and not any(m in norm_ans for m in _REFUSAL_MARKERS):
            failures.append("missing OOS refusal phrasing")

        if failures:
            print(f"[FAIL] {case['id']:<18} calls={n_calls} -> {', '.join(failures)}")
            print(f"  Answer: {res['answer']}")
        else:
            passed += 1
            print(f"[PASS] {case['id']:<18} calls={n_calls} len={len(res['answer'])}")

    total = len(AGENT_EVAL_CASES)
    pct = (100.0 * passed / total) if total else 0.0
    print(f"\nAgent Eval: {passed}/{total} ({pct:.0f}%)")
    return passed == total


_VALID_MODES: tuple[TransformMode, ...] = ("none", "multi_query", "decompose", "hyde", "auto")


def _parse_transform_mode(argv: list[str]) -> TransformMode:
    if "--transform-mode" not in argv:
        return "multi_query"
    idx = argv.index("--transform-mode")
    if idx + 1 >= len(argv):
        raise SystemExit(f"--transform-mode requires one of: {', '.join(_VALID_MODES)}")
    val = argv[idx + 1]
    if val not in _VALID_MODES:
        raise SystemExit(f"Invalid --transform-mode {val!r}; choose from {', '.join(_VALID_MODES)}")
    return val  # type: ignore[return-value]


if __name__ == "__main__":
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    if not has_api_key():
        raise SystemExit("OPENAI_API_KEY is required to run eval_runner.")
    ensure_ingested()
    retrieval_only = "--retrieval-only" in sys.argv
    agent_only = "--agent-only" in sys.argv
    transform_mode = _parse_transform_mode(sys.argv[1:])
    run_retrieval = not agent_only
    run_agent = not retrieval_only

    retrieval_ok = (
        run_retrieval_eval(PROJECT_ROOT / "tests" / "rag_eval.json", transform_mode=transform_mode)
        if run_retrieval
        else True
    )
    if run_retrieval and run_agent:
        time.sleep(3.0)
    agent_ok = run_agent_smoke() if run_agent else True
    if not (retrieval_ok and agent_ok):
        raise SystemExit(1)
