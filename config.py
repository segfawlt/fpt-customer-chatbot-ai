"""Central LLM, embeddings, and reranker wiring.

All provider details live in .env (see env.example): the code never names a
vendor, so switching OpenRouter -> OpenAI -> Anthropic-native is a config edit.
"""

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"

load_dotenv(PROJECT_ROOT / ".env")

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
CHATBOT_MODEL = os.getenv("CHATBOT_MODEL", "openai/gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nvidia/nemotron-3-embed-1b:free")
RERANK_MODEL = os.getenv("RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b:free")
API_KEY = os.getenv("OPENAI_API_KEY", "")

# Offline mode: FAKE_LLM=1 makes chatbot_node return canned replies, so the
# whole machine (routing, memory) runs without any API key or spent tokens.
FAKE_LLM = os.getenv("FAKE_LLM", "").lower() in ("1", "true", "yes")


def has_api_key() -> bool:
    return bool(API_KEY)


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
