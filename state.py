"""Assignment 01 - Task 1: AgentState.

AgentState is the single dict that flows through every node of the graph.
Think of it as a whiteboard every worker reads from and writes to.

Two kinds of fields (this split is the core idea of the module):
  - messages : the I/O - the running conversation. Nodes append to it,
               they never overwrite it (that's what the add_messages
               "reducer" enforces).
  - user_name / session_id : context - metadata used for personalization
               and tracking. Plain values, replaced on write.
"""

from typing import Annotated, List

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Shared state of the chatbot agent."""

    # add_messages is a "reducer": when a node returns
    # {"messages": [new_msg]}, LangGraph merges it into the existing list
    # instead of replacing the list. This is what keeps conversation history.
    messages: Annotated[List[AnyMessage], add_messages]

    # Context fields - Task 1 requirement.
    user_name: str
    session_id: str
