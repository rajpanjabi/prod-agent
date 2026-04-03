# prod-agent — Project Context for Claude

## What this is

A production-grade agentic AI platform built from scratch, iteratively.
Each phase ships a runnable milestone. We build one file at a time with explanations.

---

## Tech Stack (locked — don't suggest alternatives)

| Concern | Choice | Reason |
|---|---|---|
| Agent orchestration | LangGraph | Stateful graph, native streaming, first-class tool use |
| LLM (dev) | Groq — `llama-3.3-70b-versatile` | Free tier, 200+ tok/s, drop-in swap |
| LLM (prod) | Claude `claude-sonnet-4-6` | Swap via `LLM_PROVIDER=anthropic` — zero code change |
| Vector DB | Qdrant | Purpose-built, self-hosted, native hybrid search (dense+sparse) |
| Embeddings | Voyage-3 (1024d) | Higher MTEB retrieval scores, smaller dims than OpenAI |
| Reranker | Cohere Rerank API | Managed, no inference server ops |
| Guardrails | LlamaGuard + custom intent classifier | Streaming-compatible; Nemo Guardrails rejected (Colang DSL) |
| Async queue | Celery + Redis | Python-native; KEDA scales on queue depth not CPU |
| Autoscaling | KEDA | CPU is wrong signal when pods idle-wait on LLM |
| Observability | Langfuse (self-hosted) | PII traces stay in our infra |
| Secrets (prod) | External Secrets Operator + AWS Secrets Manager | Audit trail, rotation, zero secrets in Git |
| API | FastAPI + sse-starlette | Async, SSE streaming support |
| Package manager | uv (workspaces) | Fast, monorepo-aware |

---

## Monorepo Structure

```
prod-agent/
├── agent/          # FastAPI service — LangGraph agent, SSE streaming
├── worker/         # Celery async worker — long-running agent runs, episodic memory consolidation
├── ingestion/      # Document ingestion pipeline — load → chunk → embed → upsert to Qdrant
├── evals/          # Eval harness — LLM-as-judge, golden dataset, deploy gate
├── shared/         # Shared Pydantic models — imported by all services
├── infra/
│   ├── docker/     # docker-compose.yml (local dev full stack)
│   ├── helm/       # Helm chart for K8s (local kind → prod EKS)
│   └── terraform/  # EKS, RDS, ECR, IAM
├── monitoring/
│   ├── grafana/    # Dashboard JSON files
│   └── prometheus/ # Alert rules
└── .github/workflows/
    ├── ci.yml          # lint → unit tests → integration tests (every PR)
    ├── eval.yml        # full golden eval with 5% regression gate (merge to main)
    ├── build-push.yml  # Docker build + Trivy CVE scan + ECR push
    └── deploy.yml      # helm staging → canary 10% → full rollout
```

Each service has its own `pyproject.toml` (isolated deps) and uses `src/` layout
to prevent accidental local imports during tests.

---

## LangGraph Agent Graph

### Node execution order (Phase 1 — current)
```
entry_node → llm_node → exit_node
                ↓ (on exception)
            error_node → exit_node
```

### Full graph (all phases)
```
entry_node → recall_memory_node → guardrail_in_node
                                        ↓ safe          ↓ unsafe
                                    llm_node          error_node
                                        ↓ tool_calls       ↓ no tool_calls
                                    tool_node         guardrail_out_node
                                        ↓ retrieve             ↓ safe   ↓ unsafe
                                    retrieve_node      save_memory_node  error_node
                                        ↓                      ↓
                                    llm_node (loop)        exit_node
```

### Key state design decisions
- `messages: Annotated[list[BaseMessage], operator.add]` — append-only reducer. Nodes never overwrite message history, they only append.
- `iteration_count` guards infinite tool loops. Max = `settings.max_agent_iterations` (default 8). When hit, edges force final answer.
- `intermediate_steps: list[str]` — human-readable progress strings ("Searching docs...", "Running SQL...") streamed as SSE `status` events before first token.
- `trace_id` is set once per session (not per turn) so all turns in a session link in Langfuse under one trace.

---

## Memory Architecture

### Short-term (in-session, cross-pod safe)
- Redis key: `session:{session_id}:history`
- `LPUSH` on each turn, `LRANGE 0 49` on session start (last 50 messages)
- TTL: 24h (`EXPIRE 86400`)
- Any pod can serve any session — no sticky sessions needed

### Long-term (cross-session episodic)
- After session ends: Celery task summarises session (~200 tokens via LLM) → Voyage-3 embed → upsert to Qdrant `episodic_memory` collection
- On session start (`recall_memory_node`): Qdrant vector search with `tenant_id` filter → top-3 past episodes injected as SystemMessage prefix
- Implemented in Phase 7

---

## RAG Pipeline (Phase 4)

```
Ingest: doc → chunk → Voyage-3 embed → Qdrant upsert (dense + sparse vectors)
Query:  user query → Voyage-3 embed + BM25 sparse → Qdrant hybrid search (RRF fusion, top-20)
                  → Cohere Rerank (top-20 → top-5) → inject into LLM prompt
```

### Chunking strategy selection
| Strategy | When | Config |
|---|---|---|
| Fixed | Dense/code/logs | 512 tokens, 50-token overlap |
| Semantic | Articles, support docs | spacy sentence boundaries + cosine threshold 0.3 |
| Hierarchical | Manuals, legal docs | Parent=section (2048t), child=paragraph (256t). Embed child, return parent. |

Auto-detect on ingest: headings → hierarchical, web/articles → semantic, code/logs → fixed.

---

## SSE Streaming Architecture

```
POST /chat/stream
  → create asyncio.Queue(maxsize=100)   ← backpressure buffer
  → launch background coroutine: graph.astream_events() → queue.put(token)
  → return EventSourceResponse reading from queue

Event types:
  {"type": "status", "data": "Searching docs..."}   ← intermediate steps
  {"type": "token",  "data": "<token>"}              ← LLM tokens
  {"type": "done",   "data": "[DONE]"}               ← sentinel
  {"type": "error",  "data": "..."}                  ← errors (HTTP 200, can't change status mid-stream)

Keepalive: ": keepalive\n\n" every 25s (prevents proxy timeouts)
Disconnect: request.is_disconnected() → cancel_event → graph coroutine cancelled
```

---

## Observability

### Prometheus metrics (all in `agent/src/agent/observability/metrics.py`)
```
LLM_LATENCY, TTFT_HISTOGRAM, LLM_TOKENS_IN, LLM_TOKENS_OUT,
LLM_COST_USD, LLM_ERRORS, TOOL_CALL_COUNT, TOOL_ERROR_RATE,
RETRIEVAL_RELEVANCE, GUARDRAIL_BLOCKS, EVAL_SCORE
```

### Langfuse tracing pattern
Every node wrapped in a span — same `trace_id` across all turns in a session.

### Eval pipeline
- `evals/src/evals/datasets/golden.jsonl` — 100+ Q&A cases with rubrics
- LLM-as-judge (claude-haiku-4-5 for cost): scores `faithfulness`, `answer_relevance`, `hallucination`, `rubric_pass`
- Deploy gate: CI fails if any metric regresses >5% vs `evals/reports/baseline.json`

---

## Kubernetes

### Local dev
`docker-compose.yml` runs: agent, worker, redis, qdrant, postgres, langfuse

### Production (EKS)
- `agent` Deployment: KEDA ScaledObject on HTTP RPS (min=3, max=10)
- `worker` Deployment: KEDA ScaledObject on Redis queue depth (min=2, max=20, 1 worker per 5 tasks)
- `qdrant` StatefulSet: PVC 100Gi gp3
- `redis` StatefulSet
- RDS Postgres (managed)
- Langfuse, Prometheus, Grafana, AlertManager Deployments
- MCP services: `mcp-web-search`, `mcp-sql`, `mcp-code-exec` (code-exec has NO egress — sandboxed)
- Network policies: strict — agent can only reach redis, qdrant, langfuse, mcp-*, external APIs

### Alerting
```
PagerDuty (critical): LLM error rate >2%, Pod OOMKilled
Slack (warning):      p95 latency >15s, daily cost projection >$500, eval score regression
```

---

## Build Phases & Current Status

| Phase | What | Status |
|---|---|---|
| **1** | Minimal graph (entry→llm→exit), sync POST /chat, docker-compose | 🔄 In progress |
| **2** | SSE streaming, asyncio.Queue, convert endpoint | ⏳ Pending |
| **3** | Redis short-term memory, cross-pod session continuity | ⏳ Pending |
| **4** | RAG (chunker, Voyage-3, Qdrant, Cohere rerank), ingestion CLI | ⏳ Pending |
| **5** | MCP tools (web_search, sql_query, code_execution), tool_node loop | ⏳ Pending |
| **6** | Guardrails (LlamaGuard inbound + outbound validator) | ⏳ Pending |
| **7** | Long-term episodic memory (Qdrant + Celery consolidation) | ⏳ Pending |
| **8** | Langfuse tracing, Prometheus metrics, Grafana dashboards | ⏳ Pending |
| **9** | Celery worker, /chat/async endpoint, KEDA autoscaling | ⏳ Pending |
| **10** | Eval harness, LLM-as-judge, golden dataset, CI deploy gate | ⏳ Pending |
| **11** | Helm chart, Terraform (EKS), full CI/CD pipeline | ⏳ Pending |

### Phase 1 — files completed so far
- `pyproject.toml` — uv workspace root, ruff + mypy + pytest config
- `.env.example` — all env vars documented
- `.gitignore` — secrets, venv, terraform state excluded
- `shared/src/shared/models.py` — Message, Session, Chunk, MemoryEntry, ChatRequest, SSEEvent
- `agent/pyproject.toml` — all agent deps
- `agent/src/agent/config.py` — pydantic-settings, LLM provider switching, startup validation
- `agent/src/agent/graph/state.py` — AgentState TypedDict
- `agent/src/agent/graph/nodes.py` — entry_node, llm_node, exit_node, error_node

### Phase 1 — files remaining
- `agent/src/agent/graph/edges.py`
- `agent/src/agent/graph/graph.py`
- `agent/src/agent/main.py`
- `agent/src/agent/api/routes/chat.py`
- `agent/src/agent/api/routes/health.py`
- `agent/Dockerfile`
- `infra/docker/docker-compose.yml`
- `agent/tests/unit/test_graph.py`

---

## Coding Conventions

- All config via `get_settings()` — never `os.environ` directly
- All nodes: `async def node_name(state: dict) -> dict` — return only changed fields
- `[Phase N]` comments mark where future phases slot in — don't remove them
- `temperature=0` on all LLM calls — deterministic for evals
- `error_node` never raises — errors communicated via `state["error"]` field
- Commit after each logical unit (not after every file)
- Never push to remote — user does that explicitly
- Ask before installing new dependencies
