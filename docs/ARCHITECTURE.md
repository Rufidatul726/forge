# Forge architecture

## Repository boundaries

Forge is a small monorepo with independently managed Python and JavaScript applications:

- `backend/` owns the FastAPI HTTP API, Typer CLI, shared Python configuration, and Python tests.
- `frontend/` owns the React browser application and its Node dependencies.
- `docs/` owns project-level architecture, setup, and implementation status.

The backend is a Python package under `backend/src/forge`. The frontend never imports Python code; it communicates with the backend over the versioned HTTP API. The CLI remains a separate entry point and is not coupled to the frontend.

## Runtime shape

```text
Browser
  └── React + TypeScript + Vite (frontend/)
        └── HTTP / JSON, /api/v1
              └── FastAPI (backend/src/forge/api/)
                    ├── Routes
                    └── Settings (backend/.env.local)

Terminal
  └── Typer CLI (backend/src/forge/cli.py)
        └── Shared Python package (backend/src/forge/)
```

The API owns browser-facing contracts and CORS. Provider/model execution, repository context, tools, safety policy, and sessions belong in backend modules; they must not be reimplemented in the frontend.

## Model provider boundary

`backend/src/forge/providers/protocol.py` defines the async `ModelProvider` interface. Provider-neutral chat messages, generation options, and structured tool calling models live in `providers/models.py`; adapters map those models to provider-specific protocols and raise typed errors with safe public messages.

The provider-neutral models for structured tool calling are:
- `ToolDefinition`: Describes a tool with its name, description, and strict JSON Schema parameter specifications.
- `ToolCall`: Represents a structured tool invocation requested by the model with an identifier, tool name, and parsed arguments.
- `ToolResult`: Represents the result of a tool execution sent back to the model, including execution status and text content.
- `AssistantMessage`: An assistant message containing optional text content and/or structured `ToolCall` instances.
- `ProviderResponse`: Standardized provider response holding model name, assistant message, structured tool calls, completion status, and text content (with `GenerationResult` subclass for backward compatibility).

The provider adapters are `OllamaProvider`, `GeminiProvider`, and `OpenRouterProvider`:

- Ollama reads the server-only `OLLAMA_HOST` setting and uses `/api/tags` to list installed models and `/api/chat` for generation and native structured tool calling via the `tools` array.
- For implementation planning, Ollama receives the provider-neutral plan JSON Schema through its `format` field; other providers retain post-generation plan validation.
- Gemini uses the server-only `GEMINI_API_KEY` with the Gemini REST API (`generateContent` with `functionDeclarations` and `functionCall`/`functionResponse` mapping). The adapter omits `additionalProperties` from Gemini declarations and carries thought signatures through tool turns; dispatcher validation still enforces the original strict schemas.
- OpenRouter uses the server-only `OPENROUTER_API_KEY` with its OpenAI-compatible REST API (`chat/completions` with native tool definitions and `tool_calls`).
- All adapters implement `list_models()`, `generate()`, and `stream_generate()` yielding `GenerationChunk` objects.
- Cloud requests have a 30-second timeout; Ollama uses the bounded, configurable `OLLAMA_TIMEOUT_SECONDS` setting (30 seconds by default, maximum 300). Generation is capped at 8,192 tokens and response bodies are limited to 2 MiB.
- Network, timeout, HTTP, malformed response, and oversized response failures map to typed provider errors without returning upstream response bodies.
- Cancellation is not swallowed.
- `forge models` exercises model discovery for configured providers. `POST /api/v1/generate` exposes bounded generation behind a bearer API key; `POST /api/v1/agent/tasks` and `POST /api/v1/agent/tasks/stream` expose bounded agent tasks with session persistence.

Provider API keys must remain server-side and must not be included in logs or frontend responses.

## Read-only workspace context and tool architecture

`backend/src/forge/context/workspace.py` provides bounded workspace file discovery, UTF-8 reads, text search, optional `FORGE.md` instruction loading, and guarded file writes. Operations accept workspace-relative paths and patterns, reject traversal and absolute paths, resolve symlinks before access, and exclude common generated directories and credential-bearing files. Reads and scans have byte, result, and candidate limits. Binary and oversized files are skipped in searches and reported in the result metadata.

### Tool registry, strict schemas, and dispatcher

Tools are managed through `ToolRegistry` (`backend/src/forge/agent/registry.py`) and executed through `ToolDispatcher` (`backend/src/forge/agent/dispatcher.py`):
- `read_file`: Reads UTF-8 contents of a relative workspace file. Strict schema `ReadFileArgs` forbids extra fields.
- `search_text`: Performs bounded text searches across readable files. Strict schema `SearchTextArgs` forbids extra fields.
- `search_symbols`: Performs symbol searches (classes, functions, methods, interfaces, types) across code files. Strict schema `SearchSymbolsArgs` forbids extra fields.
- `list_files`: Lists workspace files matching glob patterns. Strict schema `ListFilesArgs` forbids extra fields.
- `write_file`: Preview-first workspace file modification requiring explicit confirmation. Integrates with `CheckpointManager` to snapshot pre-change states. Strict schema `WriteFileArgs` forbids extra fields.
- `run_command`: Execution of allowlisted development executables without a shell. Strict schema `RunCommandArgs` forbids extra fields.

Every tool argument payload is validated against strict Pydantic schemas with `model_config = ConfigDict(extra="forbid")`. Unknown tools, malformed arguments, and unexpected fields are rejected immediately with structured error results and do not break the agent execution loop.

### Execution policies and configuration

Execution policies are governed by `ExecutionPolicyConfig` (`backend/src/forge/agent/policy.py`):
- `plan`: Read-only. File modifications and command executions are strictly prohibited and rejected before prompting for approval.
- `normal`: Read operations are automatic; file writes and commands require interactive user approval.
- `autonomous`: Only explicitly permitted actions are executed without interactive confirmation. Disabled by default.

Policy configuration is resolved hierarchically through `load_execution_policy_config`:
1. Global configuration: `~/.forge/config.json`.
2. Project configuration: `<workspace>/.forge/config.json`.
3. CLI overrides: `--policy <plan|normal|autonomous>`, `--plan` (forces `plan` mode), and `--allow-tool <tool>` (explicit per-tool autonomous permissions).

In `plan` mode, file modifications and commands are unconditionally blocked before approval callbacks, guaranteeing strict read-only safety regardless of configuration.

### Checkpoints and rollback architecture

`CheckpointManager` (`backend/src/forge/context/checkpoint.py`) tracks file states before and after task executions:
- **Task ID format validation**: Task IDs are strictly validated (`^[A-Za-z0-9_-]+$`, max 128 chars) to prevent directory traversal or checkpoint filename manipulation.
- **Path and root security**: Restored paths are validated against the canonical workspace root; absolute paths, directory traversal sequences, symlinks, and files excluded by workspace security rules (`.env`, secrets, `.git`, ignored directories) are strictly rejected.
- **Signed checkpoints**: Checkpoint files are versioned (`version: 2`) and carry an HMAC-SHA256 (`payload_hmac`) over the canonical sorted JSON payload. The key is per user and lives outside every workspace, at `~/.forge/checkpoint.key` (override with `FORGE_CHECKPOINT_KEY_FILE`); it is created on first write with owner-only permissions. Rollback and listing ignore any checkpoint that is unsigned, signed with another key, or altered, so a checkpoint shipped inside a cloned repository's `.forge` folder is never applied. Checkpoints written before signing (version 1) are therefore not rolled back. If the key cannot be read or created, new checkpoints cannot be saved and the write is refused.
- **Pre-change state recording**: Before any file is modified or created in a task, its original pre-change content and SHA-256 hash are recorded. Subsequent edits within the same task preserve the original baseline. Unchanged files and rejected writes never record checkpoint snapshots.
- **Post-change verification**: Post-change hashes are recorded from the actual resulting file on disk upon successful write.
- **Conflict detection and safe rollback**: During rollback (`forge rollback` or `mgr.rollback(task_id)`), current file content is compared against the recorded post-change hash. If external changes occurred after the task, or if an existed file was deleted, rollback flags a conflict and skips the file to ensure unrelated user edits are never overwritten. Tampered snapshot data (such as checksum mismatches or corrupted payloads) is flagged as a conflict. Unmodified task changes are safely reverted (deleting files created in the task and restoring modified files atomically).

### Live coding evaluation recovery

The M5 live evaluator in `forge.agent.coding_benchmark` uses a separate run
checkpoint under `.forge/evaluations/`; it is not a workspace rollback
checkpoint. An OS-held lock excludes concurrent owners of a run. The evaluator
writes a checksummed JSON manifest by atomic replacement, captures the agent's
final snapshot before independent verification, and records verification
outcomes separately. A saved snapshot with incomplete verification is retried
without another provider call. Provider failures stop the run and their attempt
records are retained when the task is retried. The Docker verifier pins its
inspected image digest before using it and runs trusted fixture checks in
restricted containers. An uncatchable process kill can leave the manifest marked
`running` and can leave Docker resources for inspection; the lock is released by
the OS. Checkpoint-derived partial reports are informational and cannot be fed
to the comparison command. See [M5 evaluation](M5_EVALUATION.md) for the current
compatibility and validation limits.

### Repository intelligence and context engineering (Forge M3)

The repository intelligence system (`backend/src/forge/intelligence/`) provides bounded, incremental, persistent repository understanding and task-specific context retrieval:

1. **Repository scanner & inventory (`scanner.py`)**:
   - Walks the workspace directory hierarchy honoring `.gitignore`, workspace exclusions, and sensitive files (`.env`, credentials, secrets, `.git`, `.forge`, `node_modules`).
   - Rejects directory traversal and symlink escapes without following symlinks.
   - Computes streaming content SHA-256 hashes and file metadata bounded by `max_files` (default: 5,000) and `max_file_bytes` (default: 1 MiB).
   - Detects project manifests (`pyproject.toml`, `requirements.txt`, `package.json`, `tsconfig.json`) and parses frameworks (FastAPI, React, Vite, pytest, etc.).
   - Extracts Git metadata (branch, commit SHA, dirty status, modified files) when available, **without starting git**. A workspace's `.git/config` can name programs that git runs during read commands (`core.fsmonitor`, clean filters), and the scanner is reached by read-only paths, including the HTTP agent routes. So HEAD, refs and the index are read in-process, and modified files are found by comparing each index entry with its working-tree file (size and mtime, then blob hash; CRLF-only differences are ignored when `core.autocrlf` is `true` or `input`). Objects are never read, so staged-only changes are not reported, and filtered files such as git-lfs may show as modified. Comparison is bounded (20,000 entries, 8 MiB per file, 128 MiB hashed in total).
   - `forge diff` must run git, so it runs it through `forge.execution.git`: git is resolved only from absolute `PATH` entries outside the workspace, with `-c core.fsmonitor=false`, an empty program for every filter driver defined outside the user's global and system configuration, `--no-ext-diff --no-textconv`, `--no-pager` and `GIT_NO_LAZY_FETCH=1` (git 2.44 and later). Commands the user approves through `forge run` or `run_command` still run git with the repository's configuration; that is the subject of M6 execution isolation (`docs/M6_EXECUTION_ISOLATION_DESIGN.md`).
   - Generates deterministic repository maps with hierarchical directory trees and project summaries.

2. **Language symbol analysis (`parsers/`)**:
   - AST-based parsing for Python using standard library `ast`.
   - Structural and token parsing for JavaScript, TypeScript, TSX, and JSX.
   - Extracts functions, classes, methods, constants, line numbers, docstrings, and signatures.
   - Tracks parent-child symbol relationships (methods belonging to classes, nested functions).
   - Extracts imports and resolves references: resolves calls and instantiations to local declarations or imported module symbols, clearly distinguishing resolved references from unresolved/textual matches.
   - Resilient against syntax errors and malformed files without aborting indexing runs.

3. **Dependency and architecture intelligence (`architecture.py`)**:
   - Detects backend and frontend project boundaries from manifests and directory conventions.
   - Detects statically declared API routes (FastAPI `@app.get`, `@router.post`, Express `app.get`).
   - Detects database models (SQLAlchemy, Django) and migration directories (`alembic/`, `migrations/`).
   - Identifies test suites (pytest, vitest/jest) and config files.
   - Maps module coupling via static imports with explicit confidence levels.

4. **Persistent SQLite index (`store.py`, `indexer.py`)**:
   - Versioned SQLite database at `<workspace>/.forge/index.sqlite3` with schema migration tracking.
   - Tables: `repositories`, `files`, `symbols`, `imports`, `references_index`, `dependencies`, `index_runs`.
   - Incremental indexing: compares file content hashes and modification times to re-index only added or modified files, cleans up deleted files, and tracks renames.
   - Transactional safety: runs in SQLite WAL mode. Indexing runs are atomic; unhandled failures roll back changes and mark runs as failed. Each run holds a lease while it lasts: SQLite's write lock on `.forge/index-runs/<run id>.lock`, which the operating system releases when the owning process exits. A store that opens (the API opens one per request) marks a `running` run as `interrupted` only when nobody holds its lease, so a run in progress in another thread or process keeps its status, and a run whose process died is recovered. Runs recorded by a Forge without leases count as abandoned. The store switches the file to WAL once, retrying while another connection holds the write lock: SQLite refuses that switch at once instead of waiting out `busy_timeout`. Only damage triggers a fresh re-initialization: a failed `PRAGMA integrity_check`, or SQLite reporting the file as corrupt or not a database. Lock contention and other errors propagate and leave the index files in place, since deleting them under connections that other threads still hold can crash the process.

5. **Explainable context retrieval engine (`retrieval.py`)**:
   - Task-oriented keyword and symbol extraction from user prompts.
   - Multi-factor explainable relevance ranking: exact/substring symbol matches (+30-50), keyword path matches (+15), Git modifications boost (+40), associated test file matches (+25), and cross-file symbol references (+10).
   - Deduplicates context items and attaches explicit relevance scores and reasons.

6. **Token-budget-aware context builder (`context.py`)**:
   - Enforces a configurable token budget ceiling with conservative estimation fallback (`chars // 4`).
   - Fixed priority order: Project instructions (up to 25%), Repository map summary (up to 15%), Scored source files, Associated test files.
   - Hard budget enforcement: strictly truncates or excludes lower-priority items when approaching the token limit without silent overflow.
   - Generates a context manifest recording included items (path, tokens, score, reasons) and excluded items.

7. **Agent integration & CLI commands**:
   - Agent loop automatically retrieves task-relevant context before making decisions.
   - CLI commands: `forge index`, `forge index --status`, `forge index --force`, `forge map`, `forge symbols <query>`, `forge references <symbol>`, `forge explain <path>`, and `forge context <task>`.


`Workspace.discover_context` discovers root and nested `FORGE.md` and `AGENTS.md` instruction files throughout the repository hierarchy, sorting them so root guidelines take precedence. Context selection allocates explicit token budgets across instructions (~30%), repository file trees (~25%), and requested context files (~45%), fairly partitioning excerpts and strictly enforcing the overall token ceiling. `.gitignore` patterns and sensitive credential/key patterns are respected across all searches, listings, and reads.

The CLI agent loop is opt-in through `forge -p "..." --agent`. It caps provider/tool cycles at 8 steps, issues native structured tool definitions to the provider, dispatches structured tool calls, and returns tool results to the provider in subsequent turns.
When `--plan --agent` is invoked, the `plan` execution policy is enforced, guaranteeing that no file writes or command executions can occur.
The autonomous tool loop is not exposed through HTTP agent routes, so API callers remain strictly read-only. Tool outcomes persisted to sessions contain only the tool name and success status, not file content or command output. A `run_command` outcome also records where the command ran or would have: its status, the backend (`host` or `docker`), its isolation (`none` or `container`), the sandbox image ID, and a run ID. `CommandRunner` gives each proposal that run ID and stamps it, with the isolation and image ID, on every result; the Docker backend names and labels the container with it. A denied command records its backend but no run ID; an unavailable sandbox records the selected backend only. The arguments and output stay out of the record. `forge sessions show` lists the recorded commands.

The CLI exposes these capabilities as `forge files`, `forge read`, `forge search`, and `forge write`. Writes are proposed as a unified diff and require an explicit confirmation callback; the operation rechecks the previous content hash after approval, writes through a temporary file followed by atomic replacement, and returns/logs hashes and byte counts without file contents. Write targets and their parent directories must not be symlinks or Windows directory junctions, and the parents must already exist. Listing, search and the repository scanner do not descend into either kind of link.

`POST /api/v1/agent/tasks` reuses the same `Workspace` service for a stateless, read-only task. Its root comes only from server-side `AGENT_WORKSPACE_ROOT`; callers may request up to 10 workspace-relative context files, while the service also provides a bounded file list and optional `FORGE.md`. The route never invokes workspace writes or command execution.

## Session persistence

`backend/src/forge/sessions/store.py` owns a versioned SQLite store at `<workspace>/.forge/sessions.sqlite3`. It persists session metadata, ordered conversation turns, and non-text generation outcome metadata. SQLite foreign keys cascade session deletion to its turns and outcomes. The API and CLI both instantiate this service against an explicit workspace root; no session data is stored in browser state. A task request with a saved session ID restores prior turns, then appends the new turns, assistant reply, and generation metadata after successful completion. The API and CLI save each exchange with `SessionStore.append_exchange`. It checks ownership and writes the turns, every outcome record (generation, tool, research, recovery and plan outcomes) and the session timestamp in one transaction, after validating and encoding the outcomes. If any part fails, nothing from that exchange is stored.

Schema setup runs once per process, not per request. The API creates or migrates the database at startup for `AGENT_WORKSPACE_ROOT`, and a workspace that cannot hold it fails startup. The CLI and any database not yet prepared are set up on first use. After that, constructing a `SessionStore` is a file check and opens no connection. Migration runs in a single `BEGIN IMMEDIATE` transaction that rechecks the schema version under SQLite's write lock, so several processes sharing a workspace can start together: one migrates and the rest find nothing to do, and a failed migration leaves the previous schema intact. The database uses WAL journaling so reads proceed while one request writes, and every connection waits up to 30 seconds for a lock instead of failing at once. Setup switches to WAL before the schema transaction and retries the switch for up to 30 seconds, because SQLite refuses a journal-mode change at once, without calling the busy handler, while another connection holds the write lock. SQLite allows one writer at a time, so a workspace shared by many workers still serialises its writes. WAL also needs a local filesystem, not a network share.

`backend/src/forge/execution/commands.py` implements `forge run`. It allows only `git`, `npm`, `node`, `python`, `python3`, `pytest`, `ruff`, and `uv`; rejects executable paths and shell interpreters; resolves command names only from absolute `PATH` directories, never from the current folder, relative `PATH` entries such as `.`, or the workspace itself; invokes processes without a shell; requires a per-command approval callback; and limits arguments, execution time, and captured output. The CLI shows the resolved executable, full argument vector, workspace-relative cwd, and timeout before prompting with a default of no. The process receives only a small environment allowlist plus `PYTHONIOENCODING` and `UV_OFFLINE`; audit records omit arguments and process output. On Windows every command runs in a kill-on-close Job Object that forbids breakaway: it is started suspended, placed in the job, then resumed, and the command is refused if the job cannot be created or assigned. The command ends when its own process exits; any process it left behind (including detached ones) is ended with the job, as it is on timeout, cancellation, or when Forge itself dies. On Linux and macOS the command leads its own process group, and the group is ended the same way: SIGKILL once the command's own process exits, and SIGTERM then SIGKILL on timeout or cancellation. A process that leaves the group with `setsid` (or a double fork) is not contained there, and nor is anything when Forge itself is killed; that needs the M6.2 sandbox. Such a process cannot hold the runner: output is read for at most 5 seconds after the command ends, then the pipes are closed. Workspace cwd restrictions and explicit approval are not a security sandbox: approved programs still run with the current user's OS permissions. Command execution is currently CLI-only and is not exposed through the HTTP API.

`CommandRunner` delegates execution to a backend after its checks. `HostBackend` (the default) is the behaviour above. `execution/docker_sandbox.py` adds `DockerSandboxBackend`, which runs each approved command in its own container: no network, a read-only root filesystem, all capabilities dropped, `no-new-privileges`, a non-root user, CPU, memory, process and file limits, the workspace mounted read-write with `.git` read-only, `.forge` replaced by an empty tmpfs and credential files masked, nothing else from the host mounted, and an environment built by Forge. Its preflight runs before approval and refuses, never falls back to the host, when Docker, the image or the workspace layout is not suitable. The image is `deploy/sandbox/Dockerfile`. `execution/selection.py` chooses the backend: `execution.backend` in `~/.forge/config.json`, then the project's `.forge/config.json`, which may select `docker` but never `host` or the image, then `--sandbox host|docker` on `forge run` and `forge -p --agent`. The default is `host`; an unknown name is an error, not the host. `cli.confirm_command` shows what the proposal's backend reports it enforces (the image ID, network and limits) or the not-sandboxed notice. The agent preflights the sandbox before calling the model. In the agent, a refusal is the `run_command` status `sandbox_unavailable`. An out-of-memory kill keeps `nonzero_exit`, because the command ran, and the tool output says `oom_killed=true`. See `docs/M6_EXECUTION_ISOLATION_DESIGN.md` §7, M6.2.

## Current API contract

### `GET /api/v1/health`

Returns `{"status":"ok","service":"forge-api"}` when the API process responds.

### `GET /api/v1/ready`

Returns readiness only when authentication is configured for the active `AUTH_MODE`
(`FORGE_API_KEY` for `api_key` mode, or `OIDC_ISSUER` and `OIDC_AUDIENCE` for `oidc` mode)
and `AGENT_WORKSPACE_ROOT` resolves to an existing directory. Otherwise it returns
503 with the common error envelope.

### `GET /api/v1/providers`

Returns the configured default model and whether supported provider settings are present:

```json
{
  "default_model": "ollama",
  "providers": [
    {"name": "ollama", "kind": "local", "configured": true},
    {"name": "gemini", "kind": "cloud", "configured": false},
    {"name": "openrouter", "kind": "cloud", "configured": false}
  ]
}
```

The Ollama `configured` value indicates that an endpoint is configured; it does not prove a model is installed or that the endpoint is reachable. These initial routes do not execute agent tasks.

### `POST /api/v1/generate`

Requires `Authorization: Bearer <FORGE_API_KEY>`. The configured key must be at least 32 characters, and production settings require it. The request uses the provider-neutral `GenerationRequest` schema (`model`, 1-64 messages, and `max_tokens` from 1 to 8,192); individual message content is capped at 64,000 characters. The route dispatches to the configured `DEFAULT_MODEL` provider (`ollama`, `gemini`, or `openrouter`). Success returns a `GenerationResult` with the model, assistant content, and completion flag. Authentication failures, unsupported providers, provider failures, and timeouts use the common error envelope with 401, 501, 502/503, or 504 status codes. The endpoint does not read or modify workspaces and does not execute commands.

### `POST /api/v1/agent/tasks`

Requires `Authorization: Bearer <FORGE_API_KEY>` and a server-configured `AGENT_WORKSPACE_ROOT`. The request accepts a model, 1-32 provider-neutral chat messages, an output limit, and up to 10 workspace-relative context paths. The service builds bounded, read-only context from the configured workspace and sends it to the selected provider. It returns the generation result, configured workspace root, context paths, and `read_only: true`. It does not accept arbitrary filesystem roots, write files, execute commands, persist sessions, or stream output.

When `session_id` is supplied, the route restores the saved conversation before generation and records the new turns, assistant reply, and generation metadata after success. It remains read-only with respect to project files.

### `POST /api/v1/agent/tasks/stream`

Requires `Authorization: Bearer <FORGE_API_KEY>` and a server-configured `AGENT_WORKSPACE_ROOT`. Accepts the same request body as `POST /api/v1/agent/tasks`. Returns a `text/event-stream` Server-Sent Events stream.

Stream events follow this protocol:
- Intermediate token events: `data: {"content": "text chunk", "done": false, "model": "..."}\n\n`
- Terminal completion event: `data: {"content": "", "done": true, "model": "...", "session_id": "..."}\n\n`
- Error events: `event: error\ndata: {"error": {"code": "...", "message": "..."}}\n\n`

When `session_id` is provided, user turns, completed assistant text, and generation outcome are committed to SQLite session storage upon stream completion.

**Session locking order.** Both agent routes serialise requests on one session with an in-process `asyncio.Lock` keyed by workspace, owner and session ID; requests on different sessions do not share a lock. Before the stream opens, the streaming route only confirms that the caller owns the session (a missing or foreign session is a `404`) and reads no history. Inside the stream, the route then, in this order: acquires the session lock; reads the history window; builds the task from that history plus the new messages; prepares repository and research context from that exact task; streams the answer from it; and saves the exchange. The lock is released when the stream finishes, fails, is cancelled, or the client disconnects. A request that was waiting on the lock therefore selects context from history that already includes the exchange it waited for. The lock is per process; with several workers the exchange is still saved in one transaction, but ordering between workers is not guaranteed.

### Deployment topology

Forge is structured for single-tenant or isolated team environments:
- **Standalone local container**: Docker Compose or single container running both backend and frontend, with the target workspace mounted into `/workspace` and `AGENT_WORKSPACE_ROOT=/workspace`.
- **Single-tenant container service**: Backend container running behind a TLS reverse proxy (Caddy/Nginx) enforcing HTTPS, with volume-mounted storage for `.forge/sessions.sqlite3`.
- **Backend image**: runs as uid/gid `10001`, so a mounted workspace must be writable by that user for `.forge/` state. It starts uvicorn from the synced virtual environment and reports health through `GET /api/v1/health` (Docker `HEALTHCHECK`). Snapshot verification runs its own containers as `65534` with the health check disabled.
- **Frontend image**: nginx sends a Content-Security-Policy allowing only same-origin scripts, styles and images plus API calls to `FORGE_API_ORIGIN` (default `http://127.0.0.1:8000`; set it to the origin of `VITE_API_BASE_URL`), and forbids framing. Base images in both Dockerfiles and `compose.yaml` are pinned by digest.
- **Secret management**: Secrets (`FORGE_API_KEY`, provider API keys) must be injected via runtime environment variables or container secret managers (e.g., Docker secrets, Kubernetes secrets), never committed in `.env.local` or built into container images.
- **Rate limiting at edge**: For multi-instance deployments, process-local rate limiting should be complemented by a shared edge rate limiter (e.g. Cloudflare, Nginx `limit_req`, or Redis-backed API gateway).

### Session endpoints

`POST /api/v1/sessions`, `GET /api/v1/sessions`, `GET /api/v1/sessions/{session_id}`, and `DELETE /api/v1/sessions/{session_id}` require the generation bearer key and configured agent workspace root. They create, list, retrieve, and delete sessions in the workspace-local SQLite store. Session IDs are opaque UUID values; deletion targets one exact ID and cascades only its associated turns and outcomes.

### Metrics endpoint

`GET /api/v1/metrics` requires `METRICS_TOKEN` or normal API authentication and exposes Prometheus-compatible text metrics (`text/plain; version=0.0.4; charset=utf-8`) for scraping across multi-instance clusters. It reports `forge_instance_info` (with instance ID, environment, and version), `forge_http_requests_total` partitioned by method, canonical route, status code, and instance ID, `forge_http_request_duration_seconds` latency histograms and counts, `forge_http_requests_in_flight` active request gauges, and `forge_rate_limited_requests_total` counters. Dynamic session and research identifiers are replaced with route templates; unrecognised paths are collected under `/unmatched`. This bounds metric cardinality, prevents opaque IDs from leaking into telemetry, and means a scanner cannot grow the in-memory metric registry with arbitrary URL paths.

## Error and request tracing contract

All responses include a server-propagated or server-generated `X-Request-ID`. In multi-instance distributed environments, the server also returns `X-Instance-ID` identifying the serving replica, preserves and echoes caller-provided `X-Correlation-ID` headers, and participates in W3C Trace Context (`traceparent` header propagation with per-hop child span IDs). The request and trace identifiers are present in request-completion logs and in the JSON body for errors. Validation errors include field locations, error messages, and types, but never echo submitted values. Unexpected errors return a generic message; logs record the exception type without exception text. Structured JSON logging (`LOG_FORMAT=json`) formats all log records as single-line JSON with timestamps, logger names, instance IDs, trace IDs, and performance metrics for centralized log aggregation.

Errors use this shape:

```json
{
  "error": {"code": "validation_error", "message": "Request validation failed."},
  "request_id": "...",
  "details": [
    {"location": "path.item_id", "message": "Input should be a valid integer", "type": "int_parsing"}
  ]
}
```

`details` is omitted when it does not apply. The OpenAPI document references the shared error schema for route error responses.

## Web research and evidence-grounded coding (Forge M4 & M4.1)

The research subsystem (`backend/src/forge/research/`) provides provider-neutral web research, documentation retrieval, deterministic ranking, content caching, and citation-backed evidence grounding without introducing external agent frameworks or mandatory paid APIs. Forge M4.1 hardens the reliability, boundary defenses, and security guarantees across this subsystem:

### 1. Bounded HTTP retrieval and network security model (`fetcher.py`)

`SafeDocumentFetcher` enforces strict boundaries against Server-Side Request Forgery (SSRF), DNS rebinding, resource exhaustion, and denial-of-service:
- **Protocol restrictions**: Allows HTTP and HTTPS only. Rejects `file:`, `gopher:`, `ftp:`, `data:`, `ws:`, and `javascript:` schemes. Embedded credentials in URLs are rejected. URL whitespace and control characters are blocked.
- **SSRF defense & IP filtering**: Rejects `localhost`, local naming suffixes (`.local`, `.internal`, `.lan`, `.home.arpa`, `.corp`, `.intra`, `.private`, `.test`, `.invalid`), cloud metadata hostnames (`metadata.google.internal`, `instance-data`), and all private, loopback, link-local, multicast, and reserved IP ranges for both IPv4 and IPv6 (including IPv4-mapped IPv6 addresses, NAT64 prefixes, and documentation ranges). Explicitly blocks cloud metadata IPs: AWS/GCP/OpenStack `169.254.169.254`, Azure WireServer `168.63.129.16`, and Alibaba `100.100.100.200`. Detects and normalizes non-standard numeric IP representations (integers, octal, hex, abbreviated IPv4).
- **DNS pinning and TLS**: `SafeHTTPTransport` implements the public HTTPX async transport interface over a public httpcore connection pool. `SafeNetworkBackend` validates every DNS answer and passes a numeric address to TCP connect. Each hop gets a fresh connection. The request origin retains the original hostname for HTTP `Host`, TLS SNI, and certificate verification. DNS runs off the event loop within the connect budget. The production client disables environment proxies and has no fallback transport.
- **Test injection**: Pass an in-memory transport with `test_transport=`. Full client injection requires `allow_unsafe_test_client=True` and is restricted to test fixtures. Those seams validate destination addresses but cannot guarantee what socket an injected transport opens.
- **Redirect security**: Disables automatic redirect following in `httpx`. The fetcher loops through redirects manually (up to a configurable maximum of 5), re-validating the target URL scheme, hostname, and resolved IP on every redirect hop. Detects self-referential redirect loops. Sensitive headers (`Authorization`, `Proxy-Authorization`, `Cookie`, `Set-Cookie`, `X-Api-Key`, `X-Auth-Token`) are stripped when redirects transition across origins. Referrer headers enforce `no-referrer-when-downgrade` and origin-only cross-domain policies.
- **Bounded streaming response limits**: Streams response bodies via `response.aiter_bytes()` instead of buffering full responses. Tracks delivered bytes in real time and immediately aborts the connection if the response exceeds `max_response_bytes` (default 2 MiB). Rejects unsupported content types before reading bodies. Inspects `Content-Length` headers as an early rejection optimization without trusting them as the only check. Decompresses streams safely chunk-by-chunk, enforcing size limits on actual uncompressed application bytes to defeat compression bombs. Wraps all streams in `try ... finally: await response.aclose()` to guarantee socket cleanup on success, failure, timeout, or cancellation.
- **Limitations**: DNS pinning mitigates rebinding between resolution and socket connect, but cannot prevent attacks where a public DNS server legitimately points to external resources under the attacker's control that proxy to third parties, nor can it bypass corporate split-horizon DNS environments without custom resolver configuration.

### 2. Content extraction and normalization (`extraction.py`)

Extracts clean technical documentation while stripping page boilerplate:
- **Boilerplate exclusion**: Removes navigation headers (`<nav>`, `.navbar`, `.menu`), footers (`<footer>`), sidebars, cookie consent banners (`.cookie`, `.consent`, `.banner`), advertisements (`<aside>`, `.ad`), scripts, styles, SVG, and forms.
- **Structure preservation**: Preserves document titles, heading hierarchy (`h1`–`h6`), code blocks (`<pre><code>` with exact whitespace and indentation preserved), markdown tables, lists, and documentation links.
- **Multi-format support**: HTML parsing (`HTMLDocumentationParser`), Markdown extraction, structured JSON documentation extraction, and normalized plain text.
- **Content hashing**: Computes SHA-256 hashes of extracted text for content-based deduplication and cache validation.

### 3. Search provider abstraction (`providers/`)

Provider-neutral web search interface (`SearchProvider` protocol):
- **Brave Search adapter (`brave.py`)**: Official stable REST API supporting query submission, result limits, freshness/recency filters, domain restrictions via `site:<domain>`, and error normalization (rate limits, timeouts, authentication errors).
- **Tavily adapter (`tavily.py`)**: Developer REST API adapter using Bearer authentication, query limits, restrictive domain filtering, and `day`/`week`/`month`/`year` time ranges.
- **SearXNG adapter (`searxng.py`)**: Self-hosted or public SearXNG instance integration via `SEARXNG_URL`.
- **Mock adapter (`mock.py`)**: Deterministic search adapter for automated test suites without live network dependencies.
- **Graceful degradation (`factory.py`)**: When no search provider is configured, `UnconfiguredSearchProvider` returns an actionable message explaining how to configure credentials, while direct URL fetching (`fetch_url`) remains fully functional.

### 4. Persistence and document cache (`storage.py`, `cache.py`)

- **Persistent cache**: Stores retrieved documentation in `.forge/research.sqlite3` with configurable TTL expiration (default 7 days), maximum document count limits (default 500), and maximum total cache size limits (default 50 MB) using deterministic FIFO/oldest-first eviction. Failed, errored, or empty fetches are never cached. Sensitive parameters and credentials in URLs are stripped before storage.
- **Transactional report storage**: Versioned schema migration (`schema_migrations`) managing atomic persistence of research queries (`research_queries`), sources (`research_sources`), join links (`research_query_sources`), evidence excerpts (`evidence_excerpts`), citations (`citations`), and research reports (`research_reports`). Write operations are enclosed in explicit transactions; failures roll back completely without partial or orphaned data.
- **Retrieval outcomes (M4.2.1)**: Every source has a stable pre-ranking ID. Failed sources persist a safe failure category and optional upstream HTTP status without response bodies, host-resolution details, or credentials. Retrieval continues after an individual failure, reports are `partial` when usable documents remain, and CLI warnings identify the displayed source ID and domain.
- **Database integrity and recovery**: Forge serializes research database connections and recovery across cooperating processes using a separate SQLite lock file. After connections close, recovery rechecks corruption under that lock using the database header and `PRAGMA integrity_check`. It quarantines the database and present WAL/SHM sidecars with a shared unique suffix, then creates both schemas transactionally. Lock and I/O errors propagate. If a rename fails, Forge attempts to restore earlier moves and retains the files for inspection. The lock does not cover older Forge versions or external SQLite clients. Stop those clients before recovery. The file moves are not crash-atomic, and quarantine retains the original data for inspection without restoring corrupted records. The M3 repository index is separate.
- **Credential hygiene**: Sensitive authentication query parameters (`api_key`, `token`, `secret`, `password`, `auth`) and embedded URL credentials are automatically stripped prior to writing to cache or database.

### 5. Ranking, deduplication, and evidence grounding (`ranking.py`, `citations.py`)

- **Deterministic ranking**: Explainable multi-signal scoring uses title, heading, and content keyword matches, domain preference, documentation heuristics, explicit version mentions, and search rank. Documentation heuristics do not prove a source is official; a version mention does not establish compatibility.
- **Version relevance (M4.2.3)**: For an explicit numeric version in the query or `version` field, deterministic heuristics assess titles, versioned URL paths, headings, and feature-local text, then distinguish version-specific, feature-relevant, general-background, mismatched, and unknown evidence. A page-wide version mention cannot establish feature-specific behavior; conflicting feature-context versions are `unknown`. Named scoring signals prioritize matching versions and reduce scores for background and relevant mismatches. Relevance is stored on the query-source link with migration defaults for older reports; stable IDs and citation provenance are unchanged. Lexical overlap and version mentions are heuristics, not semantic claim verification. Unversioned queries receive no version-quality scoring signal.
- **Retrieval-aware evidence (M4.2.4)**: Query-source links persist an `evidence_basis` of `content_verified` or `metadata_only`. Failed retrievals retain search metadata, but cannot become version-specific or receive content, heading, or version-match signals. Retrieved sources sort before metadata-only sources, with deterministic score ordering within each tier. Citation validation rejects failed and metadata-only sources. Schema migration v4 derives the basis of older sources from retrieval status; historical assessments are not reclassified. The basis indicates retrieval provenance, not verification of a claim.
- **End-to-end evidence boundary (M4.2.5)**: `content_verified` is usable as document evidence only with a successful retrieval, non-empty extracted text, and content hash. This shared predicate gates ranking's content signals, excerpt/citation generation and validation, agent prompt/context formatting, and report persistence/reload. Metadata-only sources preserve search metadata and safe retrieval failure diagnostics, but their text, excerpts, and citations are removed at durable and prompt boundaries. Historical invalid rows are downgraded on read rather than upgraded from their stored label. Search metadata and retrieval provenance remain distinct from semantic claim verification.
- **Deduplication**: Prunes duplicate sources using canonical URLs, normalized URL queries (stripping tracking parameters like `utm_*` and credentials), and SHA-256 content hashes.
- **Verifiable citations & exact offsets**: Associates claims with stable identifiers (`src_1`, `src_2` / `[S1]`, `[S2]`). Excerpts are traceable to exact character offsets (`start_offset:end_offset`) within the source text, maintained accurately even when excerpts are bounded or truncated. Citations are verified against retrieved sources; offset mismatches and nonexistent excerpts are rejected.
- **Structured findings**: Source-backed statements are unverified for claim support. Citation provenance only checks source text and offsets. Deprecation wording is flagged for review; it does not establish a conflict or compatibility.
- **Prompt-injection defense & structural boundaries**: Treats all retrieved web content as untrusted passive data. `escape_untrusted_content` applies structural escaping: escapes `<` and `>`, defangs fake closing delimiter tags (`</untrusted_evidence>`), chat template role markers (`<system>`, `<developer>`, `<|im_start|>`, `[INST]`, `<<SYS>>`), and spoofed tool calls (`<forge_tool_call>`). Sanitizes all metadata attributes (titles, URLs, headings).
- **Limitations**: Prompt-injection defenses reduce risk through structural containment and delimiter escaping; they do not make an LLM immune to indirect prompt injection or adversarial content.

### 6. Agent integration and CLI

- **Tool registry integration**: `web_search`, `fetch_url`, `search_documentation`, and `inspect_research` are registered with strict Pydantic argument schemas and marked `read_only=True`. They operate seamlessly across `plan`, `normal`, and `autonomous` execution policies without requiring write/command approvals.
- **CLI interface**: `forge research <query>`, `forge research fetch <url>`, `forge research show <id>`, `forge research sources <id>`, and `forge research cache (--status | --clear)`.
- **Offline quality evaluation (M4.3.2)**: `research/benchmarks/m43.json` supplies versioned, network-free discovery/retrieval fixtures. `forge research evaluate` invokes the existing deterministic ranking and version classifier, keeps failed retrieval separate from discovery relevance, and emits separate ranking, retrieval-status, content-evidence eligibility, version, and citation-boundary metrics. Its per-case JSON diagnostics expose label-derived expected order, actual ranks, first-relevant rank, retrieval/version mismatches, evidence-boundary violations, and duplicate counts without document contents. Saved evaluations compare only when dataset version, configuration/K, and metric definitions match. This checks fixtures and boundaries, not live-provider recall, web availability, authority, or semantic claim support.
- **Live evaluation (M4.3.3)**: The opt-in evaluator uses the same provider-neutral search service and safe fetch boundary, then emits observable retrieval records separately from optional model-assisted opinions. It never turns search snippets or metadata-only sources into evidence. Reference discovery and independent reference retrieval are separate fields. JSON includes compatibility metadata and metrics with denominators; compatible metadata does not make live web/model runs deterministic.
- **Evidence qualification**: Provenance verification proves a citation’s source identity, URL, exact excerpt, and offsets. It is stored independently from claim support and must not be interpreted as semantic fact verification.

## Configuration and trust boundaries

- Backend settings are loaded from `backend/.env.local` and normal process environment variables. Environment variables take precedence.
- Frontend settings are loaded by Vite from `frontend/.env.local`.
- `VITE_*` values are included in browser code and are public. Provider secrets belong only in the backend.
- `OLLAMA_HOST` is validated as an HTTP(S) origin; embedded credentials, paths, and query parameters are rejected.
- `CORS_ORIGINS` is a comma-separated allowlist. Production requires explicit HTTPS origins and rejects wildcard and localhost origins.
- `FORGE_API_KEY` is a server-only bearer key for model generation; production requires a key of at least 32 characters when `AUTH_MODE=api_key`.
- `AUTH_MODE` selects authentication: `api_key` (default), `oidc`, or `api_key_or_oidc`.
- When `AUTH_MODE` is `oidc` or `api_key_or_oidc`, `OIDC_ISSUER` and `OIDC_AUDIENCE` are required HTTP(S) URLs (enforced HTTPS in production). Optional `OIDC_JWKS_URL` overrides well-known discovery. `OIDC_REQUIRED_SCOPE` and `OIDC_REQUIRED_ROLE` enforce token scope and role claims (returning 403 Forbidden when absent).
- `AGENT_WORKSPACE_ROOT` is a server-only, explicit root for the read-only agent task endpoint; callers cannot override it.
- Session data is retained at `AGENT_WORKSPACE_ROOT/.forge/sessions.sqlite3`, which workspace tools exclude from readable context.
- `ENVIRONMENT` selects `development`, `test`, or `production`; `LOG_LEVEL` selects the backend log level.
- `INSTANCE_ID` configures the unique node identifier (1-64 alphanumeric, hyphens, underscores, dots) for distributed clusters, auto-generated if omitted.
- `LOG_FORMAT` selects `text` (default) or `json` for machine-parseable structured logging.
- `METRICS_ENABLED` enables or disables Prometheus metrics scraping at `/api/v1/metrics`.
- `RATE_LIMIT_REQUESTS` and `RATE_LIMIT_WINDOW_SECONDS` configure a process-local sliding-window limit for authenticated generation, task, and session routes. It uses the direct client address unless that address is listed in `TRUSTED_PROXIES`; then the client is the right-most `X-Forwarded-For` entry that is not itself a trusted proxy. Clients idle for a full window are forgotten. With the default `RATE_LIMIT_BACKEND=memory` limits are per process. With `RATE_LIMIT_BACKEND=redis`, every worker and instance that uses the same `RATE_LIMIT_REDIS_URL` and `RATE_LIMIT_REDIS_KEY_PREFIX` shares one quota per client. The window is applied in one atomic Lua script that uses Redis server time, so instance clock skew does not matter. Each client key expires one window after its last allowed request. If Redis cannot be reached within one second, protected requests are refused with `503 rate_limit_unavailable` (fail closed) and a warning is logged. The Docker image installs no extras; to use Redis there, build a derived image that runs `uv sync --locked --no-dev --extra redis` in `/app/backend`.
- `MAX_CONCURRENT_GENERATIONS` and `MAX_CONCURRENT_STREAMS` cap, per process, how many generate and agent task requests, and how many agent SSE streams among them, run at once. A request over a cap is refused immediately with `503 server_busy` and `Retry-After: 1`. Its slot is held for the whole response, including a streamed body, and is released when the response ends, fails, or the client disconnects. The caps sit inside CORS and the rate limiter, so refusals keep CORS and request-ID headers and rate-limited requests never take a slot. They bound one worker's load; total load is these values times the number of workers.
- The API allows GET and POST plus the Authorization header and does not enable credentialed CORS.
- The UI displays backend connection failures; it does not treat an unavailable API as a successful response.
- Workspace writes and CLI commands require explicit approval; neither capability is exposed through the HTTP API. The agent task route is read-only, and generation is separately protected by the API key.

### M4.4 research-aware coding workflow

`AgentService` now prepares repository context first, then conditionally appends a separately bounded external-evidence section. `agent.research.prepare_research_context` is the integration seam: it uses the existing `ResearchService`, its persisted reports, secure fetcher, ranking, citation validator, and prompt armoring. It never creates a second client, cache, or agent loop.

The initial research decision uses keyword and package/version heuristics. It can misclassify a task; the autonomous agent can also invoke research tools later. Exact normalized persisted queries with compatible constraints and an unexpired TTL may be reused. Only `has_verified_content` sources and provenance-validated excerpts that fit the budgets are rendered; search snippets, metadata-only sources, and failed/403/timeout/extraction-failed sources are excluded. Evidence is untrusted passive data and provenance does not make a semantic claim true.

Repository context receives its priority-ordered allocation before research; a fixed suffix allocation prevents documentation from consuming the whole prompt. `AGENT_RESEARCH_MAX_CALLS`, `AGENT_RESEARCH_MAX_SOURCES_PER_CALL`, `AGENT_RESEARCH_MAX_CHARS_PER_SOURCE`, and `AGENT_RESEARCH_CONTEXT_MAX_TOKENS` bound task research. Research remains read-only and does not alter dispatcher policy, workspace approval, checkpoints, rollback, or API write capabilities.

Task research and model-invoked searches share a cumulative context allowance. Citation labels include both report and citation IDs, and only exact validated excerpts that fit are supplied. The final response checks for missing or unknown citation labels when research evidence is available, with an exception for short clarification questions. This checks provenance, not whether a cited excerpt entails a claim; human review remains necessary. A cited plan or an explicit acknowledgement of missing evidence is required before a research-informed write request, which then follows the configured execution policy. Direct URL and report-inspection tools are unavailable inside this bounded task path; the standalone research CLI retains them. The HTTP streaming route uses its existing prebuilt repository context and does not run this research preparation.

The initial agent search extracts a bounded technical query and uses an official documentation domain for recognized packages. The domain filter is a preference for the first call, not proof of version compatibility; a later unrestricted tool search remains possible within the quota. Exact normalized task queries with the same package, version, domains and recency are deduplicated. Uncited answers receive at most one no-tools repair attempt; short clarification questions may pass without citations. A final no-tools summary remains available after the step limit. Citation-label validation cannot establish semantic claim support.

## Extension conventions

- Keep route definitions in `backend/src/forge/api/routes/`; register them in `api/main.py`.
- Keep API request and response schemas explicit and version routes under `/api/v1`.
- Put domain behavior in backend services rather than route functions or React components.
- Add backend tests for new API/service behavior and frontend tests for user-facing state transitions as those capabilities are introduced.
- Update this document when process boundaries or API contracts change.
