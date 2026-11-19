"""Central LLM wiring.

All provider details live in .env (see env.example): the code never names a
vendor, so switching OpenRouter -> OpenAI -> Anthropic-native is a config edit.
"""

import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
CHATBOT_MODEL = os.getenv("CHATBOT_MODEL", "openai/gpt-4o-mini")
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
