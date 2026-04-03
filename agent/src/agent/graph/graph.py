"""
Assembles the LangGraph StateGraph from nodes + edges and returns a
compiled, runnable graph.

The compiled graph is cached at module level — it's built once per process
and reused for every request, same pattern as the LLM client in nodes.py.

Phase 1 graph (linear, no branching yet):

    [START] → entry_node → llm_node → exit_node → [END]
                                ↓ (on any unhandled exception)
                           error_node → exit_node → [END]

Later phases insert nodes between these:
    Phase 3: entry_node gains Redis memory load
    Phase 5: route_from_llm can branch to tool_node
    Phase 6: guardrail_in_node (before llm) + guardrail_out_node (before exit)
    Phase 7: recall_memory_node (after entry) + save_memory_node (before exit)
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agent.graph.edges import route_from_llm
from agent.graph.nodes import entry_node, error_node, exit_node, llm_node
from agent.graph.state import AgentState


def _build_graph() -> StateGraph:
    """
    Constructs and compiles the agent graph.

    Fixed edges  → always go to that node (no branching)
    Conditional edges → call a routing function, go where it says
    """
    graph = StateGraph(AgentState)

    # ── Register nodes ────────────────────────────────────────────────────────
    graph.add_node("entry_node", entry_node)
    graph.add_node("llm_node", llm_node)
    graph.add_node("exit_node", exit_node)
    graph.add_node("error_node", error_node)

    # [Phase 5] graph.add_node("tool_node", tool_node)
    # [Phase 6] graph.add_node("guardrail_in_node", guardrail_in_node)
    # [Phase 6] graph.add_node("guardrail_out_node", guardrail_out_node)
    # [Phase 7] graph.add_node("recall_memory_node", recall_memory_node)
    # [Phase 7] graph.add_node("save_memory_node", save_memory_node)

    # ── Fixed edges (always go to this next node) ─────────────────────────────
    graph.add_edge(START, "entry_node")
    graph.add_edge("entry_node", "llm_node")

    # [Phase 6] replace the above with:
    # graph.add_edge("entry_node", "recall_memory_node")
    # graph.add_edge("recall_memory_node", "guardrail_in_node")
    # graph.add_conditional_edges("guardrail_in_node", route_from_guardrail_in)

    # ── Conditional edges (routing function decides next node) ────────────────
    # After llm_node: check if the LLM wants to call a tool or is done
    graph.add_conditional_edges(
        "llm_node",
        route_from_llm,
        # Explicit map of possible return values → node names.
        # LangGraph validates that every string the routing fn can return
        # is listed here — catches wiring mistakes at compile time.
        {"exit_node": "exit_node"},

        # [Phase 5] expand to: {"exit_node": "exit_node", "tool_node": "tool_node"}
    )

    graph.add_edge("error_node", "exit_node")
    graph.add_edge("exit_node", END)

    return graph


@lru_cache(maxsize=1)
def get_graph():  # type: ignore[return]
    """
    Returns the compiled graph, built once and cached.

    Usage:
        from agent.graph.graph import get_graph
        graph = get_graph()
        result = await graph.ainvoke(initial_state)
    """
    return _build_graph().compile()
