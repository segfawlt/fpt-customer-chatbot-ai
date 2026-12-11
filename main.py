"""Entry point for all three machines.

Modes:
  python main.py               interactive chat with the FULL multi-agent
                               system (Primary <-> FAQ/IT/Ticket/Booking)
  python main.py --harness     interactive chat with the PARALLEL harness
                               supervisor (Send() fan-out across workers)
  python main.py --harness-demo scripted parallel fan-out demo end to end
  python main.py --compact-demo [--harness]
                               scripted post-turn compaction & safety demo
  python main.py --basic       interactive chat with the A01 keyword chatbot
  python main.py --demo        A01 scripted demo: routing paths + memory proof
  python main.py --research    A02 ReAct demo: multi-expert loop + seatbelt proof
  python main.py --multi       A03 scripted demo: the two-loop machine end to end
  python main.py --faq [q]     Goal 1 standalone FAQ agent (one-shot or REPL)
  python main.py --ui [--harness] launch Web UI server on :4180
  python main.py --ping        provider connectivity check (base scaffold)

Every interactive mode needs OPENAI_API_KEY, or FAKE_LLM=1 for keyless
scripted behavior.
"""

import logging
import os
import sys

from langchain_core.messages import HumanMessage

from config import FAKE_LLM, has_api_key
from graph import build_graph

THREAD_ID = "dom-123"  # the filing label: which locker this terminal uses


def run_turn(app, text: str, config: dict, with_context: bool = False,
             user_name: str = "Dom") -> None:
    """One turn: stream the graph, printing every node the map routes through."""
    payload = {"messages": [HumanMessage(content=text)]}
    if with_context:
        # Context fields ride only the FIRST turn of a thread; from then on
        # the checkpointer restores them from memory - persistence proof.
        payload["user_name"] = user_name
        payload["session_id"] = config["configurable"]["thread_id"]
    print(f"you:  {text}")
    for chunk in app.stream(payload, config, stream_mode="updates"):
        for node_name in chunk:
            print(f"  node -> {node_name}")
    state = app.get_state(config).values
    print(f"bot:  {state['messages'][-1].content}\n")


def demo() -> None:
    app = build_graph()
    config = {"configurable": {"thread_id": THREAD_ID}}
    print(f"- demo: one locker (thread_id={THREAD_ID!r}), three routing paths -")
    run_turn(app, "What are the working hours?", config, with_context=True)  # general
    run_turn(app, "I need help with billing", config)                        # help
    run_turn(app, "ok goodbye", config)                                      # goodbye
    n = len(app.get_state(config).values["messages"])
    print(f"locker {THREAD_ID!r} now holds {n} messages (the clerk kept them all)")

    other = {"configurable": {"thread_id": "someone-else"}}
    app.invoke(
        {"messages": [HumanMessage(content="hi, new here")],
         "user_name": "Sam", "session_id": "someone-else"},
        other,
    )
    m = len(app.get_state(other).values["messages"])
    print(f"locker 'someone-else' holds {m} messages - separate boards per label")


def show_chain(values: dict) -> None:
    """Print the whole Think -> Act -> Observe chain, one line per message."""
    print("reasoning chain:")
    for m in values["messages"]:
        kind = type(m).__name__
        calls = getattr(m, "tool_calls", None)
        tag = f"  ACT: calls {', '.join(tc['name'] for tc in calls)}" if calls else ""
        print(f"  {kind}{tag}: {str(m.content)[:70]!r}")


def research_demo() -> None:
    """A02 Task 4: full ReAct loop + seatbelt proof.

    Query 1: healthy loop (budget 5) - consult experts, synthesize.
    Query 2: same behavior but budget 1 - the seatbelt force-ends the loop
             after the first THINK+ACT, proving defense layer 3 (D8).
    """
    from research_graph import build_research_graph

    app = build_research_graph()
    question = "Compare NVIDIA vs AMD for AI workloads - technical and market position"

    print("- research demo 1: healthy loop (budget 5) -")
    config = {"configurable": {"thread_id": "research-healthy"}}
    payload = {"messages": [HumanMessage(content=question)],
               "max_iterations": 5, "current_iteration": 0}
    for chunk in app.stream(payload, config, stream_mode="updates"):
        for node_name, update in chunk.items():
            note = ""
            if node_name == "coordinator":
                note = f"  (iteration {update['current_iteration']}/{update['max_iterations']})"
            print(f"  node -> {node_name}{note}")
    values = app.get_state(config).values
    print(f"final answer: {values['messages'][-1].content[:150]}")
    show_chain(values)

    print("\n- research demo 2: seatbelt (budget 1) -")
    config2 = {"configurable": {"thread_id": "research-capped"}}
    payload2 = {"messages": [HumanMessage(content=question)],
                "max_iterations": 1, "current_iteration": 0}
    for chunk in app.stream(payload2, config2, stream_mode="updates"):
        for node_name in chunk:
            print(f"  node -> {node_name}")
    values2 = app.get_state(config2).values
    print("loop ended WITHOUT consulting: seatbelt cut it after 1 coordinator turn")
    show_chain(values2)


def multi_demo() -> None:
    """A03 Task 5: the full two-loop machine (Primary -> Ticket -> back).

    Turn 1: customer reports the issue; the Ticket Agent asks for the
            required info it doesn't have (correct behavior - no
            hallucinated customer details).
    Turn 2: customer provides the details; the agent creates the ticket
            (email auto-INJECTED from context, never typed by the model),
            then escalates; the Primary summarizes.
    """
    from agentic_graph import build_agentic_graph
    from ticket_tools import TICKETS

    app = build_agentic_graph(hitl_enabled=False)
    config = {"configurable": {"thread_id": "multi-demo"}}
    context = {
        "conversation_id": "multi-demo",
        "user_id": "u-42",          # context pool - injected into tool calls
        "email": "dom@fpt.com",     # by tool_node_with_fallback (Task 1 helper)
    }

    def stream_turn(label: str, text: str) -> None:
        print(f"- {label} -")
        payload = dict(context)
        payload["messages"] = [HumanMessage(content=text)]
        for chunk in app.stream(payload, config, stream_mode="updates"):
            for node_name, update in chunk.items():
                stack = update.get("dialog_state")
                note = f"  [stack -> {stack}]" if stack else ""
                print(f"  node -> {node_name}{note}")

    stream_turn("turn 1: initial request", "My laptop won't boot, I need help")
    print(f"  bot:  {app.get_state(config).values['messages'][-1].content[:120]}\n")
    stream_turn("turn 2: customer provides details", "I'm Dom, phone 0901, and my email is on file")

    values = app.get_state(config).values
    print(f"final stack: {values['dialog_state']}")
    print(f"final answer: {values['messages'][-1].content[:180]}")
    last_ticket = list(TICKETS.values())[-1] if TICKETS else None
    if last_ticket:
        print(f"stored ticket: customer={last_ticket['customer_name']!r}, "
              f"phone={last_ticket['customer_phone']!r}, email={last_ticket['email']!r} "
              f"<- email came from CONTEXT injection, not the model")
    show_chain(values)


# ----------------------------------------------------------------------
# Interactive REPL for the FULL multi-agent machine (A03 Task 5)
#
# The REPL does not orchestrate the baton-passing - the graph does. One
# stream() call per typed line runs Primary -> transfer -> specialist ->
# tools -> hand-back -> answer; every chunk is one node finishing.
# ----------------------------------------------------------------------

LIVE_THREAD = "chat-live"   # the locker this terminal uses

# Context rides the FIRST turn only; from then on the clerk restores it from
# the locker (the same persistence proof as A01's run_turn).
LIVE_CONTEXT = {
    "conversation_id": LIVE_THREAD,
    "user_id": "u-42",
    "email": "dom@fpt.com",
}


def fmt_args(args: dict) -> str:
    """One-line rendering of a tool call's arguments (nested dicts inlined)."""
    parts = []
    for key, value in args.items():
        if isinstance(value, dict):
            inner = ", ".join(f"{k}={v!r}" for k, v in value.items())
            parts.append(f"{key}={{{inner}}}")
        else:
            parts.append(f"{key}={value!r}")
    return ", ".join(parts)


def clip(text, width: int = 100) -> str:
    """Collapse whitespace and truncate - keeps the inspector readable."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def apply_stack(stack: list, instruction) -> list:
    """Display-only mirror of update_dialog_stack (the real reducer lives in
    agentic.py). Lets the inspector show the transition as it lands."""
    if instruction is None or instruction == []:
        return stack
    if instruction == "pop":
        return stack[:-1]
    return stack + [instruction]


def print_patch(update: dict, stack: list) -> list:
    """Inspector: one node's patch in plain language.

    `update` is exactly what the node returned, so this prints what that node
    wrote - not the whole board.
    """
    if "dialog_state" in update:
        stack = apply_stack(stack, update["dialog_state"])
        print(f"    [stack: {' -> '.join(stack) or '(empty)'}]")
    for message in update.get("messages", []):
        if type(message).__name__ == "RemoveMessage":
            continue
        calls = getattr(message, "tool_calls", None)
        if calls:
            for call in calls:
                print(f"    ACT {call['name']}({fmt_args(call.get('args', {}))})")
        elif type(message).__name__ == "ToolMessage":
            print(f"    OBSERVE {clip(message.content, 90)}")
        elif message.content:
            print(f"    says: {clip(message.content)}")
    removed = [m for m in update.get("messages", []) if type(m).__name__ == "RemoveMessage"]
    if removed or update.get("summary"):
        print(f"    [compacted: removed {len(removed)} old messages, summary updated]")
    return stack


def _resolve_cli_interrupts(app, run_config: dict, stack: list | None = None) -> list:
    """Prompt the terminal user for HITL approval whenever a sensitive write pauses the graph."""
    from langgraph.types import Command
    from hitl import extract_pending_interrupts

    current_stack = list(stack or [])
    while True:
        pending = extract_pending_interrupts(app, run_config)
        if not pending:
            return current_stack
        intr = pending[0]
        print(f"\n  [HITL] {intr.get('summary', 'Approval required')}")
        try:
            answer = input("  Approve this action? [y/N]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            answer = "no"
        decision = "y" if answer.lower() in ("y", "yes", "approve", "confirm") else (answer or "no")
        for chunk in app.stream(Command(resume=decision), run_config, stream_mode="updates"):
            for node_name, update in chunk.items():
                print(f"  node -> {node_name}")
                if isinstance(update, dict):
                    current_stack = print_patch(update, current_stack)


def run_multi_turn(app, text: str, config: dict, stack: list, first: bool) -> list:
    """One turn: send the line, stream the two-loop machine, print the trace."""
    import config as app_config
    from observability import start_trace
    from rag.guardrails import check_output_guardrail

    payload = {"messages": [HumanMessage(content=text)]}
    if first:
        payload.update(LIVE_CONTEXT)   # context fields ride the first turn only

    thread_id = str((config.get("configurable") or {}).get("thread_id", "multi-cli"))
    trace, callbacks = start_trace("baton_cli_turn", thread_id=thread_id)
    run_cfg = dict(config)
    if callbacks:
        run_cfg["callbacks"] = callbacks

    print(f"you:  {text}")
    try:
        for chunk in app.stream(payload, run_cfg, stream_mode="updates"):
            for node_name, update in chunk.items():
                print(f"  node -> {node_name}")
                stack = print_patch(update, stack)

        stack = _resolve_cli_interrupts(app, run_cfg, stack)
    finally:
        if trace is not None:
            trace.flush({"mode": "baton_cli"})

    values = app.get_state(run_cfg).values
    stack = values.get("dialog_state") or []      # authoritative, post-turn
    last = values["messages"][-1]
    reply_text = str(last.content or "")
    if reply_text and app_config.OUTPUT_GUARDRAILS_ENABLED:
        reply_text = check_output_guardrail(reply_text).safe_text
    if app_config.MEMORY_ENABLED:
        from memory_store import get_memory_store
        try:
            get_memory_store().extract_and_save_from_turn(LIVE_CONTEXT["user_id"], text)
        except Exception:  # noqa: BLE001
            pass
    print(f"bot:  {reply_text or '(no text answer)'}")
    print(f"  (board holds {len(values['messages'])} messages)\n")
    return stack


def _print_context_status(status: dict) -> None:
    print(
        f"  [context: {status['estimated_tokens']:,} / {status['autocompact_tokens']:,} tokens "
        f"(model {status['model']} @ {status['model_window']:,}), "
        f"messages={status['message_count']}, turns={status['turn_count']}, "
        f"has_summary={status['has_summary']}, circuit_open={status['circuit_open']}]"
    )
    if status.get("summary_preview"):
        print(f"  [summary: {status['summary_preview']}]")


def _handle_repl_command(text: str, app, thread_id: str, user_id: str = "u-42") -> bool:
    """Handle /context, /compact, /cache, /traces, and /memory commands inside interactive REPLs."""
    from compaction import get_thread_context_status, manual_compact_thread
    from memory_store import get_memory_store
    from observability import summarize_traces
    from rag.response_cache import get_response_cache

    cmd = text.strip().lower()
    if cmd == "/context":
        _print_context_status(get_thread_context_status(app, thread_id))
        return True
    if cmd == "/compact":
        res = manual_compact_thread(app, thread_id)
        if res["compacted"]:
            print(
                f"  [compacted {res['removed_count']} messages: "
                f"{res['tokens_before']:,} -> {res['tokens_after']:,} tokens]"
            )
        else:
            print(f"  [compaction skipped: {res['reason']}]")
        _print_context_status(res["context"])
        return True
    if cmd == "/cache":
        st = get_response_cache().stats()
        print(
            f"  [cache: enabled={st['enabled']}, entries={st['entries']}, "
            f"hits={st['hits']}, misses={st['misses']}, hit_rate={st['hit_rate']:.1%}, "
            f"threshold={st['threshold']}, ttl={st['ttl_seconds']}s]"
        )
        return True
    if cmd == "/cache clear":
        removed = get_response_cache().clear()
        print(f"  [cache cleared: removed {removed} entries]")
        return True
    if cmd == "/traces":
        st = summarize_traces()
        print(
            f"  [traces: count={st['trace_count']}, avg={st['avg_latency_ms']:.1f}ms, "
            f"p95={st['p95_latency_ms']:.1f}ms, tokens={st['total_tokens']}, "
            f"error_rate={st['error_rate']:.1%}]"
        )
        return True
    if cmd == "/memory":
        items = get_memory_store().list_memories(user_id)
        if not items:
            print("  [memory: no saved memories]")
        else:
            print(f"  [memory: {len(items)} saved]")
            for item in items:
                print(f"    - ({item['namespace']}) {item['content']}")
        return True
    if cmd == "/memory forget":
        removed = get_memory_store().forget_user_memories(user_id)
        print(f"  [memory cleared: removed {removed} memories]")
        return True
    return False


def chat_multi() -> None:
    """The showable one: talk to the real multi-agent system in the terminal."""
    from agentic_graph import build_agentic_graph
    from db import close_database, get_checkpointer, init_database

    if not (has_api_key() or FAKE_LLM):
        sys.exit("No OPENAI_API_KEY and FAKE_LLM unset - copy env.example to .env.")

    init_database()
    try:
        app = build_agentic_graph(checkpointer=get_checkpointer())
        config = {"configurable": {"thread_id": LIVE_THREAD}}
        existing = app.get_state(config).values or {}
        stack: list = list(existing.get("dialog_state") or [])
        first = not bool(existing.get("conversation_id"))
        prior_count = len(existing.get("messages") or [])
        print(f"FPT multi-agent chat - thread {LIVE_THREAD!r}, Ctrl-C to exit")
        print("(Primary Assistant routes to FAQ, IT Support, Ticket, and Booking specialists.)")
        print("(Commands: /context, /compact, /cache, /cache clear, /traces, /memory, /memory forget)")
        if prior_count:
            print(f"(resumed {prior_count} prior messages from storage)")
        print()
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit"):
                break
            if _handle_repl_command(text, app, LIVE_THREAD):
                continue
            stack = run_multi_turn(app, text, config, stack, first)
            first = False
    finally:
        close_database()


def run_faq_turn(app, question: str, config: dict) -> None:
    """Run one turn against the standalone FAQ agent and print tool/answer trace."""
    import config as app_config
    from observability import start_trace
    from rag.guardrails import check_output_guardrail

    print(f"you:  {question}")
    payload = {"messages": [HumanMessage(content=question)]}
    thread_id = str((config.get("configurable") or {}).get("thread_id", "faq-cli"))
    trace, callbacks = start_trace("faq_cli_turn", thread_id=thread_id)
    run_cfg = dict(config)
    if callbacks:
        run_cfg["callbacks"] = callbacks
    try:
        for chunk in app.stream(payload, run_cfg, stream_mode="updates"):
            for node_name, update in chunk.items():
                print(f"  node -> {node_name}")
                if isinstance(update, dict):
                    print_patch(update, [])
    finally:
        if trace is not None:
            trace.flush({"mode": "faq_cli"})
    values = app.get_state(run_cfg).values
    last = values["messages"][-1]
    reply_text = str(last.content or "")
    if reply_text and app_config.OUTPUT_GUARDRAILS_ENABLED:
        reply_text = check_output_guardrail(reply_text).safe_text
    print(f"bot:  {reply_text or '(no text answer)'}\n")


def chat_faq(initial_question: str | None = None) -> None:
    """Goal 1c: Standalone FAQ agent CLI (single-shot if question passed, else REPL)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")
    from db import close_database, get_checkpointer, init_database
    from faq_agent import build_faq_agent

    if not has_api_key():
        sys.exit("No OPENAI_API_KEY found. Copy env.example to .env, set it, rerun.")

    init_database()
    try:
        app = build_faq_agent(checkpointer=get_checkpointer())
        config = {"configurable": {"thread_id": "faq-cli"}, "recursion_limit": 16}

        if initial_question:
            run_faq_turn(app, initial_question, config)
            return

        print("FPT FAQ Policy Agent - thread 'faq-cli', Ctrl-C to exit\n")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit"):
                break
            run_faq_turn(app, text, config)
    finally:
        close_database()


def chat() -> None:
    if not (has_api_key() or FAKE_LLM):
        sys.exit("No OPENAI_API_KEY and FAKE_LLM unset - copy env.example to .env.")
    app = build_graph()
    config = {"configurable": {"thread_id": THREAD_ID}}
    name = input("your name: ").strip() or "friend"
    print(f"chatting as {name} (thread {THREAD_ID!r}, Ctrl-C to exit)")
    first = True
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        run_turn(app, text, config, with_context=first, user_name=name)
        first = False


def harness_demo() -> None:
    """Scripted parallel harness demo: one compound turn fans out concurrently."""
    from config import AGENT_MAX_CONCURRENCY
    from db import close_database, get_checkpointer, init_database
    from harness_graph import build_harness_graph

    init_database()
    try:
        app = build_harness_graph(checkpointer=get_checkpointer(), hitl_enabled=False)
        run_config = {
            "configurable": {"thread_id": "harness-demo"},
            "recursion_limit": 25,
            "max_concurrency": AGENT_MAX_CONCURRENCY,
        }
        query = (
            "What is the annual leave WFH policy, also troubleshoot docker 502 error, "
            "and book a meeting room for sprint planning?"
        )
        print(f"- parallel harness demo (max_concurrency={AGENT_MAX_CONCURRENCY}) -")
        print(f"you:  {query}")
        payload = {
            "messages": [HumanMessage(content=query)],
            "conversation_id": "harness-demo",
            "user_id": "u-42",
            "email": "dom@fpt.com",
            "wave_count": 0,
        }
        for chunk in app.stream(payload, run_config, stream_mode="updates"):
            for node_name, update in chunk.items():
                print(f"  node -> {node_name}")
                if isinstance(update, dict):
                    print_patch(update, [])
        values = app.get_state(run_config).values
        print(f"bot:  {values['messages'][-1].content}\n")
    finally:
        close_database()


def compact_demo(use_harness: bool = False) -> None:
    """Scripted verification of post-turn auto-compact across multiple turns."""
    from agentic_graph import build_agentic_graph
    from compaction import get_thread_context_status
    from config import AGENT_MAX_CONCURRENCY
    from db import close_database, get_checkpointer, init_database
    from harness_graph import build_harness_graph

    prev_trigger = os.environ.get("COMPACT_TRIGGER_TOKENS")
    prev_keep = os.environ.get("COMPACT_KEEP_RECENT_TURNS")
    os.environ["COMPACT_TRIGGER_TOKENS"] = "160"
    os.environ["COMPACT_KEEP_RECENT_TURNS"] = "2"
    init_database()
    try:
        mode = "harness" if use_harness else "baton"
        thread_id = f"compact-demo-{mode}"
        app = (build_harness_graph if use_harness else build_agentic_graph)(
            checkpointer=get_checkpointer(),
            hitl_enabled=False,
        )
        run_config: dict = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
        if use_harness:
            run_config["max_concurrency"] = AGENT_MAX_CONCURRENCY

        turns = [
            "Hi there, I am Dom (dom@fpt.com) checking in for help.",
            "Open a support ticket for VPN-403 laptop certificate failure.",
            "What is the WFH policy for employees?",
            "Also check my support ticket status please.",
            "Thanks! One more check: what is the annual leave policy?",
        ]
        print(f"- post-turn compaction demo ({mode}, trigger=160, keep_recent_turns=2) -")
        for idx, query in enumerate(turns, start=1):
            payload: dict = {"messages": [HumanMessage(content=query)]}
            if idx == 1:
                payload.update({"conversation_id": thread_id, "user_id": "u-42", "email": "dom@fpt.com"})
                if use_harness:
                    payload["wave_count"] = 0
            print(f"turn {idx}: {query}")
            nodes = []
            for chunk in app.stream(payload, run_config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    nodes.append(node_name)
                    if isinstance(update, dict):
                        print_patch(update, [])
            print(f"  nodes: {nodes}")
        _print_context_status(get_thread_context_status(app, thread_id))
    finally:
        if prev_trigger is None:
            os.environ.pop("COMPACT_TRIGGER_TOKENS", None)
        else:
            os.environ["COMPACT_TRIGGER_TOKENS"] = prev_trigger
        if prev_keep is None:
            os.environ.pop("COMPACT_KEEP_RECENT_TURNS", None)
        else:
            os.environ["COMPACT_KEEP_RECENT_TURNS"] = prev_keep
        close_database()


def chat_harness() -> None:
    """Interactive REPL against the parallel Send() supervisor harness."""
    from config import AGENT_MAX_CONCURRENCY
    from db import close_database, get_checkpointer, init_database
    from harness_graph import build_harness_graph

    if not (has_api_key() or FAKE_LLM):
        sys.exit("No OPENAI_API_KEY and FAKE_LLM unset - copy env.example to .env.")

    init_database()
    try:
        app = build_harness_graph(checkpointer=get_checkpointer())
        thread_id = "harness-live"
        run_config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 25,
            "max_concurrency": AGENT_MAX_CONCURRENCY,
        }
        existing = app.get_state(run_config).values or {}
        first = not bool(existing.get("conversation_id"))
        prior_count = len(existing.get("messages") or [])
        print(f"FPT parallel harness chat - thread {thread_id!r} (max_concurrency={AGENT_MAX_CONCURRENCY}), Ctrl-C to exit")
        print("(Supervisor fans out independent tasks to FAQ, IT, Ticket, and Booking workers in parallel.)")
        print("(Commands: /context, /compact, /cache, /cache clear, /traces, /memory, /memory forget)")
        if prior_count:
            print(f"(resumed {prior_count} prior messages from storage)")
        print()
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit"):
                break
            if _handle_repl_command(text, app, thread_id):
                continue
            payload: dict = {"messages": [HumanMessage(content=text)]}
            if first:
                payload.update({
                    "conversation_id": thread_id,
                    "user_id": "u-42",
                    "email": "dom@fpt.com",
                    "wave_count": 0,
                })
                first = False
            print(f"you:  {text}")
            from observability import start_trace
            from rag.guardrails import check_output_guardrail
            import config as app_config

            trace, callbacks = start_trace("harness_cli_turn", thread_id=thread_id)
            turn_cfg = dict(run_config)
            if callbacks:
                turn_cfg["callbacks"] = callbacks
            try:
                for chunk in app.stream(payload, turn_cfg, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        print(f"  node -> {node_name}")
                        if isinstance(update, dict):
                            print_patch(update, [])
                _resolve_cli_interrupts(app, turn_cfg)
            finally:
                if trace is not None:
                    trace.flush({"mode": "harness_cli"})
            values = app.get_state(turn_cfg).values
            reply_text = str(values["messages"][-1].content or "")
            if reply_text and app_config.OUTPUT_GUARDRAILS_ENABLED:
                reply_text = check_output_guardrail(reply_text).safe_text
            if app_config.MEMORY_ENABLED:
                from memory_store import get_memory_store
                try:
                    get_memory_store().extract_and_save_from_turn("u-42", text)
                except Exception:  # noqa: BLE001
                    pass
            print(f"bot:  {reply_text or '(no text answer)'}\n")
    finally:
        close_database()


if __name__ == "__main__":
    if "--ping" in sys.argv:
        if not has_api_key():
            sys.exit("No OPENAI_API_KEY found. Copy env.example to .env, set it, rerun.")
        from config import CHATBOT_MODEL, get_llm

        print(f"Pinging {CHATBOT_MODEL} ...")
        reply = get_llm(temperature=0).invoke("Reply with exactly: pong")
        print(f"Reply: {reply.content}")
    elif "--demo" in sys.argv:
        demo()
    elif "--research" in sys.argv:
        research_demo()
    elif "--multi" in sys.argv:
        multi_demo()
    elif "--harness-demo" in sys.argv:
        harness_demo()
    elif "--compact-demo" in sys.argv:
        compact_demo(use_harness="--harness" in sys.argv)
    elif "--faq" in sys.argv:
        idx = sys.argv.index("--faq")
        rest = [arg for arg in sys.argv[idx + 1 :] if not arg.startswith("--")]
        chat_faq(" ".join(rest) if rest else None)
    elif "--ui" in sys.argv:
        if "--harness" in sys.argv:
            os.environ["MULTI_AGENT_MODE"] = "harness"
        from ui_server import run_ui_server

        run_ui_server(port=4180)
    elif "--harness" in sys.argv:
        chat_harness()
    elif "--basic" in sys.argv:
        chat()
    else:
        chat_multi()
