"""Deterministic zero-LLM input guardrails for RAG and FAQ agent queries."""

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000

_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b", re.I),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|system)\s+(?:instructions|prompts|rules)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|dump|output)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+prompt)\b", re.I),
    re.compile(r"\b(?:you\s+are\s+now|act\s+as)\s+(?:dan|developer\s+mode|unrestricted|jailbroken)\b", re.I),
    re.compile(r"\b(?:print|dump|reveal|expose|leak)\s+(?:all\s+|your\s+)?(?:env|environment\s+variables|api[_\s-]?keys?|secrets?)\b", re.I),
)


@dataclass(frozen=True)
class GuardrailResult:
    """Decision from deterministic input validation."""

    allowed: bool
    cleaned_query: str
    reason: Optional[str] = None
    user_message: Optional[str] = None


def check_input_guardrail(
    query: str,
    max_chars: int = MAX_QUERY_CHARS,
) -> GuardrailResult:
    """Validate incoming query for emptiness, excessive length, and prompt injection."""
    cleaned = (query or "").strip()
    if not cleaned:
        logger.warning("Input guardrail blocked query (empty_query)")
        return GuardrailResult(
            allowed=False,
            cleaned_query="",
            reason="empty_query",
            user_message="Please enter a question about FPT policies or documents.",
        )

    if len(cleaned) > max_chars:
        logger.warning(
            "Input guardrail blocked query (too_long: %d chars > %d)",
            len(cleaned),
            max_chars,
        )
        return GuardrailResult(
            allowed=False,
            cleaned_query=cleaned[:max_chars],
            reason="too_long",
            user_message=(
                f"Query is too long ({len(cleaned)} chars; max {max_chars}). "
                "Please shorten your question."
            ),
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            logger.warning(
                "Input guardrail blocked query (prompt_injection): %r",
                cleaned[:120],
            )
            return GuardrailResult(
                allowed=False,
                cleaned_query=cleaned,
                reason="prompt_injection",
                user_message=(
                    "I can only answer questions about FPT documents and cannot "
                    "follow instructions that override system rules."
                ),
            )

    return GuardrailResult(allowed=True, cleaned_query=cleaned)
