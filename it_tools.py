"""Goal 2 — IT Support Specialist tools (strictly Tavily web search per roadmap spec).

Strictly separated from FAQ RAG (`search_policies`): the IT Support Agent
troubleshoots external/technical issues via live Tavily web search with
max_results=5 and search_depth="advanced", returning clean observations or
TOOL ERROR strings on missing credentials / API errors.
"""

import logging
from typing import Callable, Optional

from langchain_core.tools import tool

from config import has_tavily_key
from rag.guardrails import check_input_guardrail

logger = logging.getLogger(__name__)

# Optional factory override for offline unit tests.
_SEARCH_CLIENT_FACTORY: Optional[Callable[[], object]] = None


def _get_search_client():
    if _SEARCH_CLIENT_FACTORY is not None:
        return _SEARCH_CLIENT_FACTORY()
    from langchain_tavily import TavilySearch

    return TavilySearch(max_results=5, search_depth="advanced")


def _format_tavily_results(raw) -> str:
    if isinstance(raw, str):
        return raw.strip() or "No relevant web troubleshooting results found."
    if isinstance(raw, dict):
        if raw.get("error"):
            return f"TOOL ERROR (tavily_web_search): {raw['error']}"
        results = raw.get("results") or []
    elif isinstance(raw, list):
        results = raw
    else:
        return str(raw)

    if not results:
        return "No relevant web troubleshooting results found for that query."

    blocks: list[str] = []
    for idx, item in enumerate(results[:5], start=1):
        if isinstance(item, dict):
            title = str(item.get("title") or "Untitled source").strip()
            url = str(item.get("url") or "").strip()
            content = str(item.get("content") or item.get("snippet") or "").strip()
            parts = [f"[{idx}] {title}"]
            if url:
                parts.append(f"URL: {url}")
            if content:
                parts.append(content)
            blocks.append("\n".join(parts))
        else:
            blocks.append(f"[{idx}] {item}")
    return "\n\n".join(blocks)


@tool
def tavily_web_search(query: str) -> str:
    """Search the web via Tavily for technical troubleshooting guides, software errors, and fixes."""
    guard = check_input_guardrail(query)
    if not guard.allowed:
        if guard.reason == "empty_query":
            return "TOOL ERROR (tavily_web_search): query cannot be empty."
        return f"GUARDRAIL BLOCKED ({guard.reason}): {guard.user_message}"

    if _SEARCH_CLIENT_FACTORY is None and not has_tavily_key():
        logger.warning(
            "tavily_web_search skipped for query %r: TAVILY_API_KEY is not configured",
            guard.cleaned_query[:120],
        )
        return (
            "TOOL ERROR (tavily_web_search): TAVILY_API_KEY is not configured in the environment. "
            "Inform the user that live web search is currently unavailable or offer to open a support ticket."
        )

    try:
        client = _get_search_client()
        raw = client.invoke({"query": guard.cleaned_query})
        return _format_tavily_results(raw)
    except Exception as exc:  # noqa: BLE001 - report degraded web search as observation
        logger.warning(
            "tavily_web_search failed (%s: %s) for query %r",
            type(exc).__name__,
            exc,
            guard.cleaned_query[:120],
        )
        return f"TOOL ERROR (tavily_web_search): {type(exc).__name__}: {exc}"


IT_TOOLS = [tavily_web_search]
