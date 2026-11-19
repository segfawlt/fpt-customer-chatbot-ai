"""Assignment 02 - Task 2: the coordinator (the boss on the phone).

ReAct loop roles:
  coordinator_node  = THINK + ACT: reads the board, reasons aloud (ReAct
                      prompt), either calls an expert (tool_calls) or answers.
  should_continue   = the loop's traffic light, pure code: tool_calls present
                      AND seatbelt not spent -> "tools", else END.
  ToolNode (task 3) = OBSERVE executor: runs whatever was called, sticks a
                      ToolMessage on the board; the loop edges send control
                      back to the coordinator.

Defense layer 3 (D8) lives in should_continue: max_iterations caps the loop
no matter how indecisive the model is. The counter is just state, so it
survives across loop turns via the checkpointer like everything else.
"""

from langchain_core.messages import AIMessage, SystemMessage
from typing_extensions import Annotated, Literal, TypedDict

from config import FAKE_LLM, get_llm, has_api_key
from experts import EXPERT_TOOLS
from langgraph.graph import add_messages
from state import AgentState  # noqa: F401 - shares the whiteboard vocabulary

COORDINATOR_PROMPT = (
    "You are a research coordinator answering complex questions by consulting "
    "expert tools. Follow ReAct:\n"
    "1. THINK: reason briefly about what you know and what you still need.\n"
    "2. ACT: if more information would materially improve the answer, call ONE "
    "expert tool with a focused query. Otherwise answer directly.\n"
    "3. When you have consulted enough experts, synthesize a final answer that "
    "combines their observations. Do not call tools again once you can answer.\n"
    "Be concise. If a tool returns a TOOL ERROR, you may retry once or proceed "
    "with what you have."
)

MAX_ITERATIONS = 5  # the seatbelt: hard cap on coordinator turns per question


class ResearchState(TypedDict):
    """A02 whiteboard: conversation + the loop's odometer."""

    messages: Annotated[list, add_messages]
    max_iterations: int            # seatbelt budget (default set at start)
    current_iteration: int         # coordinator turns spent so far


def coordinator_node(state: ResearchState) -> dict:
    """THINK + ACT. Binds the expert tools, then asks the LLM to reason.

    Control point: COORDINATOR_PROMPT above is the whole ReAct personality.
    """
    if not FAKE_LLM and not has_api_key():
        raise RuntimeError("No OPENAI_API_KEY - set .env or FAKE_LLM=1.")

    if FAKE_LLM:
        # Offline mode: deterministic scripted behavior - consult expert 1,
        # then expert 2, then synthesize. Proves the full loop keyless.
        spent = state.get("current_iteration", 0) + 1
        question = next(
            (m.content for m in reversed(state["messages"]) if type(m).__name__ == "HumanMessage"),
            "the question",
        )
        if spent == 1:
            reply = AIMessage(
                content="(fake) THINK: I need the technical view first.",
                tool_calls=[{"name": "ai_research_expert",
                             "args": {"query": f"AI workload comparison: {question}"},
                             "id": "fake_call_1", "type": "tool_call"}],
            )
        elif spent == 2:
            reply = AIMessage(
                content="(fake) THINK: now I need the market view.",
                tool_calls=[{"name": "financial_analyst",
                             "args": {"query": f"Market position: {question}"},
                             "id": "fake_call_2", "type": "tool_call"}],
            )
        else:
            reply = AIMessage(
                content=f"(fake) SYNTHESIS: combining both experts' observations on: {question}"
            )
        return {
            "messages": [reply],
            "current_iteration": spent,
            "max_iterations": state.get("max_iterations", MAX_ITERATIONS),
        }

    llm = get_llm(temperature=0.3).bind_tools(EXPERT_TOOLS)
    reply = llm.invoke([SystemMessage(content=COORDINATOR_PROMPT), *state["messages"]])

    spent = state.get("current_iteration", 0) + 1
    return {
        "messages": [reply],                     # reducer appends (maybe with tool_calls)
        "current_iteration": spent,              # odometer ticks once per THINK+ACT
        "max_iterations": state.get("max_iterations", MAX_ITERATIONS),
    }


def should_continue(state: ResearchState) -> Literal["tools", "end"]:
    """Traffic light. Reads the LAST AIMessage (the coordinator's reply)."""
    last = state["messages"][-1]
    wants_tools = bool(getattr(last, "tool_calls", None))
    budget_left = state["current_iteration"] < state["max_iterations"]
    if wants_tools and budget_left:
        return "tools"
    return "end"
