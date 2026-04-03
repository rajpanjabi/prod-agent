"""
Conditional edge functions — each returns a string node name telling
LangGraph where to route next.

A conditional edge is registered in graph.py like:
    graph.add_conditional_edges("llm_node", route_from_llm)

LangGraph calls route_from_llm(state) after llm_node runs and routes
to whichever node name the function returns.

Phase 1: only route_from_llm exists (tool_calls → exit since no tool_node yet).
Later phases add: route_from_guardrail_in, route_from_guardrail_out, route_from_tool.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.config import get_settings


def route_from_llm(state: dict) -> str:  # type: ignore[type-arg]
    """
    Called after llm_node. Decides what happens next:

    1. If the LLM produced tool_calls AND we haven't hit the iteration limit
       → "tool_node"  (Phase 5: executes the requested tools, loops back to LLM)

    2. If iteration limit reached (infinite loop guard)
       → "exit_node"  (force a final answer, stop looping)

    3. If no tool_calls (LLM gave a plain text answer)
       → "exit_node"  (we're done, return to user)

    Phase 6 will insert guardrail_out_node before exit_node.
    """
    settings = get_settings()
    messages = state.get("messages", [])
    iteration_count = state.get("iteration_count", 0)

    # Get the last message — should be the AIMessage from llm_node
    last_message = messages[-1] if messages else None

    # Check if the LLM requested tool calls
    has_tool_calls = (
        isinstance(last_message, AIMessage)
        and bool(getattr(last_message, "tool_calls", None))
    )

    if has_tool_calls and iteration_count < settings.max_agent_iterations:
        # [Phase 5] tool_node will be wired in here
        # For now, fall through to exit — tools aren't implemented yet
        return "exit_node"

    if iteration_count >= settings.max_agent_iterations:
        # Iteration limit hit — the LLM has been looping too long.
        # Log a warning; the exit_node will return whatever the last response was.
        import logging
        logging.getLogger(__name__).warning(
            "route_from_llm: iteration limit %d reached for session=%s",
            settings.max_agent_iterations,
            state.get("session_id"),
        )

    return "exit_node"


# ── [Phase 6] Guardrail routing ───────────────────────────────────────────────

def route_from_guardrail_in(state: dict) -> str:  # type: ignore[type-arg]
    """
    Called after guardrail_in_node.
    Safe → proceed to LLM. Unsafe → short-circuit to error_node.
    Implemented in Phase 6.
    """
    if not state.get("inbound_safe", True):
        return "error_node"
    return "llm_node"


def route_from_guardrail_out(state: dict) -> str:  # type: ignore[type-arg]
    """
    Called after guardrail_out_node.
    Safe → save memory and finish. Unsafe → error_node.
    Implemented in Phase 6.
    """
    if not state.get("outbound_safe", True):
        return "error_node"
    return "exit_node"
