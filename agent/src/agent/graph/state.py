"""
AgentState — the single data structure that flows through every node in the graph.

How LangGraph state works:
  - Each node receives the FULL state and returns a PARTIAL dict (only changed fields).
  - LangGraph merges the partial update back into state before the next node runs.
  - Exception: fields with a reducer (like `messages`) are merged via that reducer
    instead of overwritten. `operator.add` means messages are always appended,
    never replaced — so the full conversation history accumulates automatically.
"""

from __future__ import annotations

import operator
from typing import Annotated

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # ── Conversation ──────────────────────────────────────────────────────────
    # Annotated with operator.add → nodes append to this list, never overwrite.
    # LangChain message types: HumanMessage, AIMessage, ToolMessage, SystemMessage.
    messages: Annotated[list[BaseMessage], operator.add]

    # ── Session / tenant ──────────────────────────────────────────────────────
    session_id: str
    tenant_id: str
    turn_id: str        # unique ID for this specific request (one turn = one POST /chat)

    # ── Short-term memory (loaded from Redis at session start) ────────────────
    # The last N messages from previous turns in this session.
    # Injected as the initial `messages` value by entry_node.
    short_term_history: list[dict]  # type: ignore[type-arg]

    # ── Long-term memory (retrieved from Qdrant at session start) ─────────────
    # Top-3 summaries of past sessions semantically similar to the current query.
    # Injected as a SystemMessage prefix by recall_memory_node.
    episodic_memories: list[str]

    # ── RAG ───────────────────────────────────────────────────────────────────
    # Set by the LLM node when it decides retrieval is needed.
    retrieval_query: str | None

    # Populated by retrieve_node after Qdrant hybrid search + Cohere rerank.
    retrieved_chunks: list[dict]  # type: ignore[type-arg]

    # ── Tool use ──────────────────────────────────────────────────────────────
    # Counts how many tool-call → LLM loops have happened this turn.
    # When this hits max_agent_iterations (from config), the graph forces
    # a final answer instead of calling another tool.
    iteration_count: int

    # ── Guardrails ────────────────────────────────────────────────────────────
    inbound_safe: bool          # set by guardrail_in_node
    inbound_violation: str | None   # reason string if inbound_safe=False
    outbound_safe: bool         # set by guardrail_out_node

    # ── Streaming ─────────────────────────────────────────────────────────────
    # Human-readable status messages emitted while the agent is thinking.
    # e.g. ["Loading memory...", "Searching docs...", "Running SQL query..."]
    # Each entry is put onto the SSE queue as a {"type":"status"} event
    # so the user sees progress before the first token arrives.
    intermediate_steps: list[str]

    # ── Observability ─────────────────────────────────────────────────────────
    trace_id: str       # Langfuse trace ID — same for all turns in a session

    # ── Control flow ──────────────────────────────────────────────────────────
    # Set by error_node. The exit_node checks this to decide whether to emit
    # a success or error SSE event.
    error: str | None
