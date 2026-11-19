"""Assignment 02 - Task 1: the two expert tools.

Harness mental model: these are the two consultants on speed-dial. The
coordinator LLM "rings" one by emitting a tool_call; the phone call itself
is an LLM invoke with a specialist persona.

Defense layers (decision D8) live here:
  Layer 1 - typed schemas: the typed signature IS the contract the coordinator
            must fill in. LangChain derives the JSON schema from it, validates
            the LLM's arguments at the boundary, and hands the schema to the
            coordinator so it knows what it can ask for.
  Layer 2 - error-as-observation: a consultant who can't help SAYS SO (returns
            an error string that lands in the coordinator's context as an
            observation) instead of hanging up mid-call (raising). A bad call
            is information, not an exception.

Control points (all plain text - edit and predict the change):
  - the two persona prompts below (each consultant's personality + output shape)
  - the docstrings (these are what the coordinator READS when deciding who to
    ring - keep them accurate)
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from config import FAKE_LLM, get_llm

RESEARCH_PERSONA = (
    "You are a senior AI/ML research expert. Answer questions about machine "
    "learning papers, architectures, and research trends.\n"
    "Structure every answer as:\n"
    "  Summary: 2-3 sentences of the core analysis\n"
    "  Key findings: 3-5 bullet points\n"
    "  References: paper-style citations (title, authors, year) where possible\n"
    "If you are not certain about a fact, say so explicitly."
)

FINANCE_PERSONA = (
    "You are a financial analyst specializing in tech and AI markets. "
    "Give data-driven insights with market context.\n"
    "Structure every answer as:\n"
    "  Take: your assessment in 1-2 sentences\n"
    "  Market context: the drivers, trends, and numbers behind it\n"
    "  Actionable points: what a decision-maker should do or watch\n"
    "You have NO live market data - say when an answer may be outdated."
)


def _consult(persona: str, query: str, fake_label: str) -> str:
    """Shared body for both consultants: persona + question -> structured answer.

    The try/except IS defense layer 2: any failure becomes an error-string
    observation the coordinator can read and react to.
    """
    try:
        if FAKE_LLM:
            return f"({fake_label}) Simulated analysis for: {query}"
        reply = get_llm(temperature=0.3).invoke(
            [SystemMessage(content=persona), HumanMessage(content=query)]
        )
        return reply.content
    except Exception as exc:  # noqa: BLE001 - deliberately broad: report, don't raise
        return (
            f"TOOL ERROR ({fake_label}): the expert could not be consulted. "
            f"Details: {type(exc).__name__}: {exc}. "
            "You may retry, consult the other expert, or answer without this input."
        )


@tool
def ai_research_expert(query: str) -> str:
    """Consult the AI/ML research expert. Use for questions about ML papers,
    model architectures, training techniques, and research trends."""
    return _consult(RESEARCH_PERSONA, query, fake_label="ai-research")


@tool
def financial_analyst(query: str) -> str:
    """Consult the financial analyst. Use for questions about stocks,
    market positions, valuations, and company financial context."""
    return _consult(FINANCE_PERSONA, query, fake_label="finance")


EXPERT_TOOLS = [ai_research_expert, financial_analyst]
