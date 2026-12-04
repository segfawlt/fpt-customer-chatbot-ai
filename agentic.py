"""Assignment 03 - Task 1: AgenticState, dialog stack, context injection.

Harness mental model: the dialog stack is a CALL STACK for agents. The
Primary Assistant "calls" a specialist (push - baton-pass); the specialist
"returns" (pop - CompleteOrEscalate); whoever pops hands the baton back.
Routing later (Task 5) reads the TOP of the stack to know which agent owns
the conversation; an empty stack means the Primary Assistant owns it.

AgenticState = the shared whiteboard for ALL five agents (one graph, one
state type - unlike A01/A02 where each machine had its own small state).

Deviation from the theory page, on purpose: it types email as
pydantic EmailStr inside a TypedDict, where it does nothing at runtime.
Real email validation happens in Task 2/3's Pydantic tool schemas instead,
so here email is a plain Optional[str].
"""

from typing import Annotated, Literal, Optional

from langchain_core.messages import AnyMessage, ToolMessage
from langgraph.graph import add_messages
from typing_extensions import NotRequired, TypedDict

# The only names the stack may hold. Task 5's routing tools produce these.
AgentName = Literal["primary_assistant", "ticket_agent", "it_agent", "booking_agent", "faq_agent"]


def update_dialog_stack(left: list[AgentName], right) -> list[AgentName]:
    """The dialog_state reducer (defined BEFORE the class it annotates -
    LangGraph reads the function object itself out of the Annotated slot).

    Runs whenever a node returns a dialog_state patch - which is the ONLY
    door to the stack:

      right is None   -> keep as is
      right == "pop"  -> pop one level (baton back to previous owner)
      otherwise       -> push `right` (baton-pass to that agent)
    """
    if right is None or right == []:
        return left          # no-op patch (also guards against accidental
                             # empty-list seeds - the [[]] bug caught in testing)
    if right == "pop":
        return left[:-1]
    return left + [right]


class AgenticState(TypedDict):
    """The one whiteboard shared by the Primary Assistant and all specialists."""

    # conversation I/O - appended, never erased (same reducer as A01/A02)
    messages: Annotated[list[AnyMessage], add_messages]

    # the call stack: ["primary_assistant", "ticket_agent"] = ticket owns it.
    # Update is a single instruction: an agent name (push), "pop", or omitted.
    dialog_state: Annotated[list[AgentName], update_dialog_stack]

    # context fields (Task 1): seeded at thread start, injected into tool calls
    conversation_id: str
    user_id: str
    email: Optional[str]

    # compaction fields: rolling memory card + circuit-breaker failure counter
    summary: NotRequired[str]
    compact_failures: NotRequired[int]
    last_compact_msg_id: NotRequired[str]


def pop_dialog_state(state: AgenticState) -> dict:
    """A NODE (wired in Task 2+): returns control to the Primary Assistant.

    Called after a specialist used the CompleteOrEscalate tool. Every dangling
    tool call on the last AIMessage needs an answer (a ToolMessage) or the
    coordinator's next LLM call would be malformed - so we answer each one,
    then trigger the pop.
    """
    messages = []
    last = state["messages"][-1] if state["messages"] else None
    for call in (getattr(last, "tool_calls", None) or []):
        if call["name"] == "CompleteOrEscalate":
            content = (
                "Resuming dialog with the Primary Assistant. "
                "Reflect on the conversation so far and assist the user."
            )
        else:
            content = (
                f"Tool call '{call['name']}' canceled because the specialist "
                "escalated back to the Primary Assistant."
            )
        messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
    return {
        "dialog_state": "pop",   # the reducer handles it
        "messages": messages,
    }


# Fields that tools may receive from context instead of trusting the model.
INJECTED_FIELDS = ("user_id", "email")


def inject_user_context(tool_args: dict, state: AgenticState) -> dict:
    """Task 1 item 3: auto-populate user info into tool-call arguments.

    Harness equivalent: the harness fills workspace paths / credentials into
    tool calls itself - the model never types them. Rule: fill ONLY missing
    fields, never overwrite what the model (or user) explicitly provided.

    Handles one level of nesting too: tools built Task 2+ take a Pydantic
    model as their argument ({"ticket": {...}}), and email lives INSIDE it.
    Wired into the real execution path in Task 5 (tool_node_with_fallback).
    """
    def fill(args: dict) -> dict:
        for field in INJECTED_FIELDS:
            if not args.get(field) and state.get(field):
                args[field] = state[field]
        return args

    filled = fill(dict(tool_args))
    for key, value in list(filled.items()):
        if isinstance(value, dict):
            filled[key] = fill(dict(value))
    return filled


from pydantic import BaseModel, Field


class CompleteOrEscalate(BaseModel):
    """The RETURN-leg baton (D9 option B): schema-only pseudo-tool, never
    executed by a ToolNode. Every specialist binds it alongside its real
    tools; when the model calls it, the graph's conditional edge intercepts
    the call and routes to pop_dialog_state (which answers the dangling
    tool_call and pops the stack)."""

    reason: str = Field(
        description="One line: why you are handing control back "
        "(request fully handled, or outside your specialty)."
    )
