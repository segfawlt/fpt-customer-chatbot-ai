"""Goal 1c: Standalone FAQ Agent built with langchain.agents.create_agent."""

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage

import config as app_config
from config import get_llm
from observability import start_trace
from rag.guardrails import check_input_guardrail, check_output_guardrail
from rag.retriever import search_policies

FAQ_PROMPT = """You are the FPT Knowledge & Policy FAQ Specialist.

Query Refinement Rules:
- Always search internal documents with `search_policies` before answering questions about FPT policies, history, international operations, financial figures, or reports.
- `search_policies` automatically performs multi-query expansion and hybrid reranking in code, so convert the user's question into concise keywords (for example: "intern WFH eligibility HR-02", "VPN-403 certificate", or "FPT Corporation founded 1988 Japan") and call `search_policies` once per topic.
- Budget: Call `search_policies` at most 2 times for any single topic. If the first search returns no relevant documents or only partial details, try at most ONE broader synonym query, then immediately answer using whatever facts were retrieved.

Strict Grounding Rules:
- Answer ONLY using facts explicitly stated in the `search_policies` results.
- Cite the exact filename and section verbatim in brackets (e.g., [fpt_hr_policy.md > 3. Work From Home (WFH) Policy] or [fpt_japan_case_study.pdf > p.8]) for every claim — never paraphrase the filename as "the PDF" or "the policy".
- If a retrieved section covers the general topic (e.g., WFH or leave) but does not specify a rule for the user's exact sub-case, state clearly what the document DOES specify and note that the specific sub-case is not mentioned in the documents.
- If no relevant documents are found after searching, reply clearly: "I don't have information about that in the FPT documents."
- Never guess or invent numbers, dates, forms, or rules that are not in the retrieved text."""


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "\n".join(p for p in parts if p)
    return str(content or "")


def build_faq_agent(checkpointer=None, max_searches_per_turn: int = 2):
    """Build a stateless FAQ ReAct agent (parent owns persistence via checkpointer)."""
    return create_agent(
        model=get_llm(temperature=0),
        tools=[search_policies],
        system_prompt=FAQ_PROMPT,
        middleware=[
            ToolCallLimitMiddleware(
                tool_name="search_policies",
                run_limit=max_searches_per_turn,
                exit_behavior="continue",
            )
        ],
        checkpointer=checkpointer,
    )


def get_faq_graph():
    """Zero-arg factory for LangGraph Studio and langgraph dev."""
    return build_faq_agent()


def ask_faq(
    question: str,
    agent=None,
    thread_id: str = "faq-cli",
    recursion_limit: int = 16,
) -> dict:
    """Ask one question to the FAQ agent and return answer + tool call trace."""
    guard = check_input_guardrail(question)
    if not guard.allowed:
        return {"answer": guard.user_message or "", "tool_calls": [], "blocked_by": guard.reason, "trace": None}

    compiled = agent or build_faq_agent()
    trace, callbacks = start_trace("faq_turn", thread_id=thread_id)
    run_config: dict = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    if callbacks:
        run_config["callbacks"] = callbacks
    trace_summary = None
    try:
        result = compiled.invoke(
            {"messages": [HumanMessage(content=guard.cleaned_query)]},
            config=run_config,
        )
    finally:
        if trace is not None:
            trace_summary = trace.flush({"mode": "faq"})
    messages = result.get("messages", [])

    turn_start = 0
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            turn_start = idx
            break

    tool_calls: list[dict] = []
    for msg in messages[turn_start:]:
        for call in getattr(msg, "tool_calls", None) or []:
            tool_calls.append({"name": call["name"], "args": call.get("args", {})})

    answer = ""
    for msg in reversed(messages[turn_start:]):
        if isinstance(msg, AIMessage) and msg.content:
            answer = _extract_text(msg.content)
            break
    if answer and app_config.OUTPUT_GUARDRAILS_ENABLED:
        answer = check_output_guardrail(answer).safe_text

    return {"answer": answer, "tool_calls": tool_calls, "messages": messages, "trace": trace_summary}
