"""Assignment 01 - Task 3: graph wiring.

This file contains NO business logic - it is pure wiring. It builds two
address books and freezes them into a runnable machine:

  PHONE BOOK (slot -> function)         MAP (where can you go from where)
  "chatbot"  -> chatbot_node           START -> chatbot
  "help"     -> help_node              chatbot -> ASK route_intent -> help/END/goodbye
  "goodbye"  -> goodbye_node           help -> END, goodbye -> END

compile() lays the track; checkpointer hires the clerk that saves/reloads
the board under a thread_id between turns.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import chatbot_node, goodbye_node, help_node, route_intent
from state import AgentState


def build_graph():
    builder = StateGraph(AgentState)          # machine runs on the AgentState whiteboard

    # --- phone book: register each worker under its slot name ---
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("help", help_node)
    builder.add_node("goodbye", goodbye_node)

    # --- map: entry point ---
    builder.add_edge(START, "chatbot")        # every turn starts at the talker

    # --- map: the conditional arrow. After "chatbot" finishes, phone
    #     route_intent; the word it returns is looked up in this dict to
    #     pick the next stop ("general" has nothing to add -> END). ---
    builder.add_conditional_edges(
        "chatbot",
        route_intent,
        {"help": "help", "general": END, "goodbye": "goodbye"},
    )

    # --- map: exits after the canned-note workers ---
    builder.add_edge("help", END)
    builder.add_edge("goodbye", END)

    # freeze books into the machine + plug in the memory engine
    return builder.compile(checkpointer=InMemorySaver())
