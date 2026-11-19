"""Assignment 02 - Task 3: the ReAct research graph.

The first LOOPING map:

    START -> coordinator -> (traffic light should_continue)
                 ^                 | tool_calls -> tools (ToolNode)
                 |                 | no more    -> END
                 └─── results back ┘

ToolNode is LangGraph's prebuilt OBSERVE executor: it runs every tool_call in
the last AIMessage and appends the results as ToolMessages. It also has its
own error guard - a tool that somehow still raises gets converted into an
error ToolMessage (defense layer 2's backup net, D8).

The same InMemorySaver clerk files this graph's boards under thread_ids,
exactly like the A01 chatbot - one engine, two machines.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from experts import EXPERT_TOOLS
from research import ResearchState, coordinator_node, should_continue


def build_research_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("coordinator", coordinator_node)   # THINK + ACT
    builder.add_node("tools", ToolNode(EXPERT_TOOLS))   # OBSERVE (prebuilt - per spec)

    builder.add_edge(START, "coordinator")
    builder.add_conditional_edges("coordinator", should_continue, {"tools": "tools", "end": END})
    builder.add_edge("tools", "coordinator")            # the loop: results -> THINK again

    return builder.compile(checkpointer=InMemorySaver())
