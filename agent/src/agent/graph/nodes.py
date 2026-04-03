"""
Graph nodes — each node is an async function:
    (AgentState) -> dict   # partial state update

LangGraph merges the returned dict back into the full state.
Only return the fields your node actually changed.

Phase 1 nodes: entry_node, llm_node, exit_node
Later phases add: recall_memory_node, guardrail_in_node, guardrail_out_node,
                  retrieve_node, tool_node, save_memory_node, error_node
"""

from __future__ import annotations

import uuid
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent.config import get_settings

logger = logging.getLogger(__name__)


# ── LLM factory ───────────────────────────────────────────────────────────────

def _build_llm() -> Any:
    """
    Returns the correct LangChain chat model based on LLM_PROVIDER in config.

    Both providers expose the same .ainvoke() / .astream() interface, so the
    rest of the code doesn't need to know which one is active.
    """
    settings = get_settings()

    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=settings.llm_model,
            api_key=settings.groq_api_key,  # type: ignore[arg-type]
            temperature=0,   # deterministic — better for tool use and evals
        )

    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,  # type: ignore[arg-type]
        temperature=0,
    )


# Build once at module load — reused across all requests in this process.
# This avoids re-instantiating the client (and re-reading config) on every turn.
_llm = _build_llm()

SYSTEM_PROMPT = """You are a helpful AI assistant.
Answer clearly and concisely. If you don't know something, say so."""


# ── entry_node ────────────────────────────────────────────────────────────────

async def entry_node(state: dict) -> dict:  # type: ignore[type-arg]
    """
    First node in every turn. Responsibilities:
      1. Assign a trace_id for observability (one per session, not per turn).
      2. Initialise iteration_count and other bookkeeping fields.
      3. [Phase 3] Load short-term history from Redis and prepend to messages.
      4. [Phase 8] Open a Langfuse trace span.

    Returns only the fields it sets — LangGraph merges these into full state.
    """
    # Re-use existing trace_id across turns in the same session.
    # This links all turns in Langfuse under one session trace.
    trace_id = state.get("trace_id") or str(uuid.uuid4())

    logger.info(
        "entry_node: session=%s turn=%s trace=%s",
        state.get("session_id"),
        state.get("turn_id"),
        trace_id,
    )

    # [Phase 3] Redis short-term memory load goes here.
    # For now, history starts empty each turn.
    short_term_history: list[dict] = []  # type: ignore[type-arg]

    # [Phase 7] Episodic memory recall (Qdrant) goes here.
    episodic_memories: list[str] = []

    return {
        "trace_id": trace_id,
        "iteration_count": 0,
        "short_term_history": short_term_history,
        "episodic_memories": episodic_memories,
        "intermediate_steps": ["Thinking..."],
        "inbound_safe": True,       # [Phase 6] guardrail_in_node will set this
        "outbound_safe": True,      # [Phase 6] guardrail_out_node will set this
        "inbound_violation": None,
        "retrieved_chunks": [],
        "retrieval_query": None,
        "error": None,
    }


# ── llm_node ──────────────────────────────────────────────────────────────────

async def llm_node(state: dict) -> dict:  # type: ignore[type-arg]
    """
    Core LLM call. Responsibilities:
      1. Build the full message list (system prompt + history + current messages).
      2. Call the LLM (Groq or Anthropic — transparent via _llm).
      3. Increment iteration_count (used by edges to detect tool-call loops).
      4. [Phase 4] Inject retrieved_chunks as context before calling.
      5. [Phase 8] Record latency and token usage to Langfuse + Prometheus.

    The AIMessage returned by the LLM is appended to state["messages"] via
    the operator.add reducer — we don't manage the list ourselves.
    """
    settings = get_settings()
    messages = state.get("messages", [])

    # Prepend system prompt if this is the first LLM call in the turn.
    # [Phase 7] episodic_memories will also be injected here as extra context.
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # [Phase 4] RAG: if retrieved_chunks exist, inject them as context here.
    # Skipped for now — retrieve_node isn't wired yet.

    logger.info(
        "llm_node: calling %s/%s iteration=%d",
        settings.llm_provider,
        settings.llm_model,
        state.get("iteration_count", 0),
    )

    response = await _llm.ainvoke(messages)

    return {
        "messages": [response],                         # appended via operator.add
        "iteration_count": state.get("iteration_count", 0) + 1,
        "intermediate_steps": state.get("intermediate_steps", []) + ["Done."],
    }


# ── exit_node ─────────────────────────────────────────────────────────────────

async def exit_node(state: dict) -> dict:  # type: ignore[type-arg]
    """
    Last node in every turn. Responsibilities:
      1. Log the completed turn.
      2. [Phase 3] Persist updated messages to Redis short-term memory.
      3. [Phase 8] Close the Langfuse trace span + emit Prometheus metrics.

    Returns an empty dict — no state changes needed at this stage.
    """
    logger.info(
        "exit_node: session=%s completed. messages=%d error=%s",
        state.get("session_id"),
        len(state.get("messages", [])),
        state.get("error"),
    )
    return {}


# ── error_node ────────────────────────────────────────────────────────────────

async def error_node(state: dict) -> dict:  # type: ignore[type-arg]
    """
    Handles any exception that escapes a node.
    Always succeeds (never raises) — routes cleanly to exit_node.

    The error field is read by the SSE layer to emit an error event
    instead of a token stream.
    """
    error_msg = state.get("error", "An unexpected error occurred.")
    logger.error("error_node: session=%s error=%s", state.get("session_id"), error_msg)
    return {
        "error": error_msg,
        "intermediate_steps": state.get("intermediate_steps", []) + ["Error occurred."],
    }
