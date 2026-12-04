"""Central LLM, embeddings, and reranker wiring.

All provider details live in .env (see env.example): the code never names a
vendor, so switching OpenRouter -> OpenAI -> Anthropic-native is a config edit.
"""

import base64
import logging
import os
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"
MEDIA_CACHE_DIR = PROJECT_ROOT / "storage" / "media_cache"
GRAPH_PATH = PROJECT_ROOT / "storage" / "graph.json"
GRAPH_CACHE_DIR = PROJECT_ROOT / "storage" / "graph_cache"

load_dotenv(PROJECT_ROOT / ".env")

_EOL_EMBEDDING_FALLBACKS = {
    "nvidia/nemotron-3-embed-1b:free": "nvidia/nemotron-3.5-embed-1b:free",
}

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
CHATBOT_MODEL = os.getenv("CHATBOT_MODEL", "~recursive/flint-latest:free")
_raw_embedding_model = os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free")
if _raw_embedding_model in _EOL_EMBEDDING_FALLBACKS:
    EMBEDDING_MODEL = _EOL_EMBEDDING_FALLBACKS[_raw_embedding_model]
    logger.warning(
        "EMBEDDING_MODEL %r reached EOL; falling back to %r. Please update .env.",
        _raw_embedding_model,
        EMBEDDING_MODEL,
    )
else:
    EMBEDDING_MODEL = _raw_embedding_model
RERANK_MODEL = os.getenv("RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b:free")
VLM_MODEL = os.getenv("VLM_MODEL", "nvidia/nemotron-3.5-super-vl:free")
API_KEY = os.getenv("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
DEFAULT_DATABASE_URL = "postgresql://fpt:fpt_dev_password@127.0.0.1:5432/fpt_chatbot"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)

# Parallel harness settings: cap concurrent worker branches to respect free-tier rate limits.
AGENT_MAX_CONCURRENCY = max(1, int(os.getenv("AGENT_MAX_CONCURRENCY", "2")))
MULTI_AGENT_MODE = os.getenv("MULTI_AGENT_MODE", "baton").strip().lower()

# Offline mode: FAKE_LLM=1 makes chatbot_node return canned replies, so the
# whole machine (routing, memory) runs without any API key or spent tokens.
FAKE_LLM = os.getenv("FAKE_LLM", "").lower() in ("1", "true", "yes")


def has_api_key() -> bool:
    return bool(API_KEY)


def has_tavily_key() -> bool:
    return bool(TAVILY_API_KEY)


def get_llm(temperature: float = 0.7, **kwargs) -> ChatOpenAI:
    """One constructor for every agent — swap providers here, once."""
    return ChatOpenAI(
        model=CHATBOT_MODEL,
        temperature=temperature,
        api_key=API_KEY,
        base_url=BASE_URL,
        **kwargs,
    )


def get_embeddings(**kwargs) -> OpenAIEmbeddings:
    """One embedding constructor for RAG and cache — OpenRouter-compatible."""
    kwargs.setdefault("chunk_size", 64)
    kwargs.setdefault("max_retries", 3)
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
        check_embedding_ctx_length=False,
        **kwargs,
    )


def rerank(query: str, documents: list[str], top_n: int = 4) -> list[dict]:
    """Score and rank candidate documents against a query via OpenRouter /rerank."""
    if not documents or top_n <= 0:
        return []
    if not API_KEY:
        raise ValueError("OPENAI_API_KEY is required for rerank")
    resp = httpx.post(
        f"{BASE_URL.rstrip('/')}/rerank",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": RERANK_MODEL,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    return [
        {
            "index": item["index"],
            "relevance_score": float(item.get("relevance_score", 0.0)),
        }
        for item in resp.json().get("results", [])
    ]


_DEFAULT_VLM_PROMPT = (
    "Describe this document visual concisely and factually for enterprise search indexing. "
    "Transcribe all visible titles, axis labels, numbers, table cells, or flowchart node-to-node steps. "
    "Do not invent or extrapolate unseen values."
)


def describe_image(
    image_bytes: bytes,
    mime_type: str = "image/png",
    prompt: Optional[str] = None,
    timeout: float = 45.0,
) -> str:
    """Caption an image or chart via OpenRouter vision chat completions."""
    if not API_KEY:
        raise ValueError("OPENAI_API_KEY is required for describe_image")
    b64 = base64.b64encode(image_bytes).decode("ascii")
    resp = httpx.post(
        f"{BASE_URL.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": VLM_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt or _DEFAULT_VLM_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "").strip()
