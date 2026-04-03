"""
Application configuration loaded from environment variables.

All services read config exclusively from this module — never call os.environ
directly elsewhere in the codebase. This gives us:
  - Type safety (pydantic validates every value at startup)
  - A single place to see all knobs
  - Easy provider swapping (LLM_PROVIDER=groq vs anthropic)
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # GROQ_API_KEY and groq_api_key both work
        extra="ignore",         # ignore unknown env vars instead of erroring
    )

    # ── App ───────────────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    secret_key: str = "change-me-in-production"

    # ── LLM provider ──────────────────────────────────────────────────────────
    # Switch between groq (free/dev) and anthropic (prod) with one env var.
    # The LLM node reads this and instantiates the right LangChain chat model.
    llm_provider: Literal["groq", "anthropic"] = "groq"
    llm_model: str = "llama-3.3-70b-versatile"  # overridden per-provider in .env

    groq_api_key: str = ""          # required when llm_provider=groq
    anthropic_api_key: str = ""     # required when llm_provider=anthropic

    # ── Embeddings ────────────────────────────────────────────────────────────
    voyage_api_key: str = ""        # used in Phase 4 (RAG)

    # ── Reranker ─────────────────────────────────────────────────────────────
    cohere_api_key: str = ""        # used in Phase 4 (RAG)

    # ── Vector DB ─────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""        # empty = no auth (local dev)

    # ── Redis ─────────────────────────────────────────────────────────────────
    # Redis is used for two things:
    #   1. Short-term conversation history (session:{id}:history)
    #   2. Celery task broker (Phase 9)
    redis_url: str = "redis://localhost:6379/0"

    # ── Postgres ──────────────────────────────────────────────────────────────
    postgres_url: str = "postgresql+asyncpg://agent:agent@localhost:5432/agent"

    # ── Observability ─────────────────────────────────────────────────────────
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # ── Rate limiting ─────────────────────────────────────────────────────────
    rate_limit_per_minute: int = 100

    # ── Agent behaviour ───────────────────────────────────────────────────────
    # Max tool-call iterations per agent run. Guards against infinite loops.
    # After this many iterations, the graph forces a final answer.
    max_agent_iterations: int = 8

    # Short-term memory: max messages to load from Redis per session.
    # Older messages beyond this window are dropped from context (but still in Redis).
    max_context_messages: int = 50

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def validate_llm_config(self) -> None:
        """
        Called at startup. Raises early if the required API key for the
        configured LLM provider is missing, rather than failing on first request.
        """
        if self.llm_provider == "groq" and not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is required when LLM_PROVIDER=groq. "
                "Get a free key at console.groq.com"
            )
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic."
            )


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.

    lru_cache means this is only instantiated once per process —
    the .env file is read exactly once at startup, not on every request.

    Usage:
        from agent.config import get_settings
        settings = get_settings()
    """
    settings = Settings()
    settings.validate_llm_config()
    return settings
