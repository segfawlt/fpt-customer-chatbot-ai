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


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\b(?:sk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{16,}|tvly-[A-Za-z0-9_-]{12,}|glpat-[A-Za-z0-9_-]{12,}|lsv2_(?:pt_)?[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16})\b")),
    ("db_url_credentials", re.compile(r"postgres(?:ql)?://[^:\s/@]+:[^@\s/]+@[^\s]+", re.I)),
    ("session_token", re.compile(r"\bfpt-dev-[A-Za-z0-9]{8,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit_card", re.compile(r"\b(?:\d{4}[ -]?){3}\d{1,4}\b|\b\d{13,19}\b")),
)

_PROMPT_LEAK_MARKERS = (
    "strict scope rule:",
    "delegation rules:",
    "worker context: you are running headless",
    "query refinement rules:",
    "you are the primary assistant of fpt",
    "you are the headless ",
    "you are the ticket support agent",
    "you are the booking specialist agent",
    "you are the it support agent",
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class OutputGuardrailResult:
    """Decision from deterministic output safety and PII scrubbing."""

    safe_text: str
    modified: bool
    flags: tuple[str, ...] = ()


def check_output_guardrail(
    text: str,
    redact_pii: bool = True,
) -> OutputGuardrailResult:
    """Scrub leaked secrets, sensitive PII, and internal system prompt dumps from replies."""
    if not text:
        return OutputGuardrailResult(safe_text="", modified=False, flags=())

    flags: list[str] = []
    cleaned = text

    lowered = cleaned.lower()
    if any(marker in lowered for marker in _PROMPT_LEAK_MARKERS):
        flags.append("system_prompt_leak")
        logger.warning("Output guardrail blocked system prompt leak")
        return OutputGuardrailResult(
            safe_text="I cannot share internal system instructions. How can I help with FPT policies, tickets, rooms, or IT issues?",
            modified=True,
            flags=tuple(flags),
        )

    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(f"[REDACTED_{label.upper()}]", cleaned)
            flags.append(label)

    if redact_pii:
        for label, pattern in _PII_PATTERNS:
            if label == "credit_card":
                def _mask_card(match: re.Match[str]) -> str:
                    raw_match = match.group(0)
                    # Reject date/phone blends like 2026-12-10-100000 or 2026-12-10 0901123456.
                    if re.match(r"^(?:19|20)\d{2}[- ]\d{2}[- ]\d{2}", raw_match):
                        return raw_match
                    digits = re.sub(r"\D", "", raw_match)
                    if _passes_luhn(digits):
                        if label not in flags:
                            flags.append(label)
                        return "[REDACTED_CARD]"
                    return raw_match

                cleaned = pattern.sub(_mask_card, cleaned)
            elif pattern.search(cleaned):
                cleaned = pattern.sub(f"[REDACTED_{label.upper()}]", cleaned)
                flags.append(label)

    if flags:
        logger.warning("Output guardrail redacted flags=%s", flags)
    return OutputGuardrailResult(
        safe_text=cleaned,
        modified=(cleaned != text),
        flags=tuple(flags),
    )
