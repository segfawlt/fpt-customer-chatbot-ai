"""Assignment 01 - Task 2: node functions.

Node signature contract (from the spec checklist):
every node is a plain function  (state) -> dict
returning only the CHANGED fields - a patch, not the full state.
The reducers in AgentState decide how the patch merges in.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing_extensions import Literal

from config import FAKE_LLM, get_llm, has_api_key
from state import AgentState

Intent = Literal["help", "general", "goodbye"]

PERSONALITY = (
    "You are the FPT Customer Service assistant. Be brief and polite."
)


def system_message(user_name: str) -> SystemMessage:
    """Personalization lives here - one knob to control the bot's persona."""
    return SystemMessage(content=f"{PERSONALITY} The user's name is {user_name}.")


def chatbot_node(state: AgentState) -> dict:
    """The only node that talks to the LLM.

    Control point: the personalized system message is injected HERE, at call
    time, not stored in state. Why: the add_messages reducer appends, so a
    system message returned from a node would land at the END of history.
    Injecting at call time keeps it always first, exactly once.
    """
    history = [system_message(state["user_name"]), *state["messages"]]
    if FAKE_LLM:
        # Offline mode: canned reply that PROVES memory - it reports how many
        # messages are on the board right now. Set OPENAI_API_KEY and unset
        # FAKE_LLM to talk to the real model instead.
        reply = AIMessage(
            content=f"(fake LLM) I can see {len(state['messages'])} message(s) on the board."
        )
    else:
        if not has_api_key():
            raise RuntimeError(
                "No OPENAI_API_KEY in .env - copy env.example to .env first, "
                "or set FAKE_LLM=1 for offline mode."
            )
        reply = get_llm().invoke(history)
    # Return just the new message; the reducer appends it to state["messages"].
    return {"messages": [reply]}


def help_node(state: AgentState) -> dict:
    """Canned support info - no LLM. The entire body of the 'help' branch."""
    note = (
        "Here is how to reach FPT support:\n"
        "  - Email: support@fpt.com\n"
        "  - Hotline: 1900 5454 36\n"
        "  - Portal: helpcenter.fpt.com"
    )
    return {"messages": [AIMessage(content=note)]}


def goodbye_node(state: AgentState) -> dict:
    """Canned farewell - no LLM. The entire body of the 'goodbye' branch."""
    return {"messages": [AIMessage(content="Thanks for chatting with FPT support. Goodbye!")]}


def detect_intent(message: str) -> Intent:
    """Deterministic keyword gate - no LLM involved.

    Control point: routing rules are plain code you can read and change.
    Assignment 01 keeps it keyword-based on purpose; later stages swap
    this for LLM-based routing.
    """
    text = message.lower()
    if any(word in text for word in ("help", "support", "issue", "problem")):
        return "help"
    if any(word in text for word in ("bye", "goodbye", "quit", "exit")):
        return "goodbye"
    return "general"


def route_intent(state: AgentState) -> Intent:
    """Conditional-edge function: reads state, names the next node.

    Spec: analyze the LAST USER message. Careful: that is not necessarily
    the last note on the board - after chatbot_node runs, the bot's reply
    is last. So scan backwards for the most recent HumanMessage.
    """
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return detect_intent(message.content)
    return "general"
