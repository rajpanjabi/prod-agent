"""
Shared Pydantic models used across agent, worker, ingestion, and evals services.

All inter-service data shapes are defined here to avoid duplication and drift.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enums ──────────────────────────────────────────────────────────────────────


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class SessionStatus(str, Enum):
    ACTIVE = "active"
    ENDED = "ended"


class ChunkStrategy(str, Enum):
    """Document chunking strategy used at ingestion time."""
    FIXED = "fixed"          # fixed token size, good for dense/code docs
    SEMANTIC = "semantic"    # split on sentence boundaries + coherence threshold
    HIERARCHICAL = "hierarchical"  # parent section + child paragraph, best for structured docs


# ── Message ────────────────────────────────────────────────────────────────────


class Message(BaseModel):
    """A single turn in a conversation."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole
    content: str

    # Populated when role=tool: links back to the tool call that triggered this result
    tool_call_id: str | None = None
    tool_name: str | None = None

    # Metadata for observability — not shown to user
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: int | None = None       # how long this message took to produce
    token_count: int | None = None      # token count if known


# ── Session ────────────────────────────────────────────────────────────────────


class Session(BaseModel):
    """
    A conversation session between one user and the agent.

    Sessions are the unit of short-term memory. The full message history
    for a session lives in Redis under key session:{id}:history.
    When a session ends, it's summarised and stored as an episodic memory
    in Qdrant for long-term recall.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str                          # which tenant/user this belongs to
    status: SessionStatus = SessionStatus.ACTIVE
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: datetime | None = None
    message_count: int = 0

    # Populated after session ends: LLM-generated summary stored in Qdrant
    summary: str | None = None


# ── Document Chunk ─────────────────────────────────────────────────────────────


class Chunk(BaseModel):
    """
    A piece of a source document stored in Qdrant.

    At retrieval time, the agent gets back a list of Chunks (after reranking).
    These are injected into the LLM prompt as grounding context.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str                    # which source document this came from
    tenant_id: str
    content: str                        # the actual text
    strategy: ChunkStrategy             # how it was chunked

    # For hierarchical chunks: the child is embedded, but parent text is returned
    # to give the LLM more context. parent_id is None for fixed/semantic chunks.
    parent_id: str | None = None
    parent_content: str | None = None

    # Source metadata — shown to user as citations
    source_url: str | None = None
    source_title: str | None = None
    page_number: int | None = None

    # Populated at retrieval time
    relevance_score: float | None = None   # reranker score (0-1, higher = more relevant)

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ── Episodic Memory ────────────────────────────────────────────────────────────


class MemoryEntry(BaseModel):
    """
    A summarised past session stored in Qdrant for long-term recall.

    Created async (via Celery) after a session ends. On each new session start,
    the top-3 most semantically relevant MemoryEntries are retrieved and injected
    into the agent's system prompt so it 'remembers' relevant past interactions.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str                     # the session this summary came from
    tenant_id: str
    summary: str                        # ~200 token LLM-generated summary
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Populated at retrieval time
    relevance_score: float | None = None


# ── API wire types ─────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    """Inbound payload for POST /chat/stream."""

    message: str = Field(..., min_length=1, max_length=32_000)
    session_id: str | None = None       # if None, a new session is created
    metadata: dict[str, Any] = Field(default_factory=dict)  # arbitrary client metadata


class ChatResponse(BaseModel):
    """
    Used for the non-streaming sync endpoint (testing / health checks).
    The SSE endpoint streams raw text events instead of this model.
    """

    session_id: str
    message: Message
    retrieved_chunks: list[Chunk] = Field(default_factory=list)


class SSEEvent(BaseModel):
    """Shape of each event in the SSE stream."""

    type: str   # "token" | "status" | "done" | "error"
    data: str
