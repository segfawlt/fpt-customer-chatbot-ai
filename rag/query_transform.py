"""Code-level query transformation for hybrid RAG retrieval.

Supports multi-query expansion, compound query decomposition, HyDE, heuristic
auto-selection, and graceful WARNING-logged fallback to the original query.
"""

import logging
import re
from dataclasses import dataclass
from typing import Callable, Literal, Optional

from config import FAKE_LLM, get_llm, has_api_key

logger = logging.getLogger(__name__)

TransformMode = Literal["none", "multi_query", "decompose", "hyde", "auto"]

_CODE_RE = re.compile(r"\b[A-Za-z]{2,}-\d+\b")
_BULLET_RE = re.compile(r"^(?:[-*•]+|\d+[.)])\s+")
_COMPOUND_MARKERS = (" and ", ";", " vs ", " versus ", " compare ")


@dataclass(frozen=True)
class TransformResult:
    """Output of QueryTransformer.transform()."""

    original_query: str
    mode_used: str
    search_queries: list[str]
    dense_extra_queries: list[str]
    fallback_used: bool = False


def select_transform_mode(query: str) -> Literal["multi_query", "decompose", "hyde"]:
    """Choose a transformation mode deterministically without extra LLM calls."""
    q = (query or "").strip()
    words = q.split()
    low = f" {q.lower()} "

    if q.count("?") >= 2 or (
        len(words) >= 9 and any(marker in low for marker in _COMPOUND_MARKERS)
    ):
        return "decompose"

    if len(words) <= 4 and _CODE_RE.search(q) is None:
        return "hyde"

    return "multi_query"


def _extract_content(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _parse_lines(raw: str, original_query: str, max_items: int) -> list[str]:
    seen = {original_query.strip().lower()}
    results: list[str] = []
    for line in (raw or "").splitlines():
        cleaned = _BULLET_RE.sub("", line.strip()).strip(" \t\"'`")
        if len(cleaned) < 3 or cleaned.endswith(":"):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        results.append(cleaned)
        if len(results) >= max_items:
            break
    return results


def _build_prompt(query: str, mode: str, num_variants: int) -> str:
    if mode == "decompose":
        return (
            "Break the compound question below into 2 to "
            f"{num_variants} short, independent single-intent search sub-queries "
            "for FPT internal policy and company documents.\n"
            "Preserve any exact policy, form, or error codes (e.g., HR-01, VPN-403).\n"
            "Output ONLY the sub-queries, one per line, with no numbering or commentary.\n\n"
            f"Question: {query}"
        )
    if mode == "hyde":
        return (
            "Write a concise 2-3 sentence hypothetical excerpt from an FPT internal policy "
            "or company document that directly answers the question below.\n"
            "Use realistic policy terminology. Output plain prose only, with no preamble.\n\n"
            f"Question: {query}"
        )
    return (
        f"Generate {num_variants} concise alternative search queries or synonym phrasings "
        "for searching FPT internal policy and company documents.\n"
        "Preserve any exact policy, form, or error codes (e.g., HR-01, HR-02, FIN-04, VPN-403).\n"
        "Output ONLY the search queries, one per line, with no numbering, bullets, or commentary.\n\n"
        f"Original query: {query}"
    )


class QueryTransformer:
    """Transforms a raw user query into expanded or hypothetical retrieval queries."""

    def __init__(
        self,
        mode: TransformMode = "multi_query",
        num_variants: int = 3,
        llm_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.mode: TransformMode = mode
        self.num_variants = max(1, num_variants)
        self._llm_fn = llm_fn

    def _call_llm(self, prompt: str) -> str:
        if self._llm_fn is not None:
            return self._llm_fn(prompt)
        # Reasoning models spend hidden tokens before emitting text; omitting max_tokens prevents length truncation.
        llm = get_llm(temperature=0.2)
        return _extract_content(llm.invoke(prompt))

    def transform(
        self,
        query: str,
        mode: Optional[TransformMode] = None,
    ) -> TransformResult:
        q = (query or "").strip()
        if not q:
            return TransformResult("", "none", [], [], False)

        requested: TransformMode = mode or self.mode
        if requested == "none":
            return TransformResult(q, "none", [q], [], False)

        if self._llm_fn is None and (FAKE_LLM or not has_api_key()):
            logger.debug("Query transform skipped (offline/no API key); using original query")
            return TransformResult(q, "none", [q], [], False)

        effective = select_transform_mode(q) if requested == "auto" else requested
        prompt = _build_prompt(q, effective, self.num_variants)

        try:
            raw = self._call_llm(prompt)
        except Exception as exc:  # noqa: BLE001 - degrade safely to original query
            logger.warning(
                "Query transform (%s) failed (%s: %s) for query %r; falling back to original query",
                effective,
                type(exc).__name__,
                exc,
                q[:120],
            )
            return TransformResult(q, effective, [q], [], fallback_used=True)

        if effective == "hyde":
            hypo = re.sub(r"\s+", " ", (raw or "").strip())
            if len(hypo) < 10:
                logger.warning(
                    "Query transform (hyde) returned unusable text for query %r; falling back to original query",
                    q[:120],
                )
                return TransformResult(q, "hyde", [q], [], fallback_used=True)
            res = TransformResult(q, "hyde", [q], [hypo], False)
        else:
            variants = _parse_lines(raw, q, self.num_variants)
            if not variants:
                logger.warning(
                    "Query transform (%s) produced no usable variants for query %r; falling back to original query",
                    effective,
                    q[:120],
                )
                return TransformResult(q, effective, [q], [], fallback_used=True)
            res = TransformResult(q, effective, [q, *variants], [], False)

        logger.info(
            "Query transform [%s]: %r -> %d search queries (+%d dense-only)",
            res.mode_used,
            q[:80],
            len(res.search_queries),
            len(res.dense_extra_queries),
        )
        return res
