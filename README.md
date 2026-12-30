# Forge

**Your code. Your models. Your agent.**

Forge is an early-stage, model-agnostic coding agent project with a Python backend, a separate React web frontend, and a terminal CLI. The dashboard reports API/provider status, and the frontend provides a read-only chat workflow with real-time SSE streaming backed by persistent sessions.

## Project layout

```text
forge/
├── backend/                 # Python API, CLI, shared application code, tests
│   ├── src/forge/
│   │   ├── api/              # FastAPI application and HTTP routes
│   │   ├── providers/        # Provider interface and model adapters
│   │   ├── context/          # Workspace discovery, search, and guarded writes
│   │   ├── execution/        # Explicitly approved development commands
│   │   ├── intelligence/     # Repository scanning, AST parsing, symbol indexing
│   │   ├── research/         # Web research, safe URL retrieval, doc extraction, citations
│   │   ├── cli.py            # Typer terminal interface
│   │   └── config.py         # Environment-backed settings
│   ├── tests/
│   └── pyproject.toml
├── frontend/                # React + TypeScript + Vite web application
│   ├── src/
│   └── package.json
├── docs/                    # Architecture, development, and implementation status
├── .gitignore
└── README.md
```

See [Architecture](docs/ARCHITECTURE.md), [Development](docs/DEVELOPMENT.md), and [Implementation status and steps](docs/IMPLEMENTATION.md) for design and project status.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- Node.js 20.19+ and npm
- Git
- Ollama for local inference, or Gemini/OpenRouter credentials for cloud inference

## Set up the environment

From the repository root, copy each example file to its local counterpart:

```powershell
Copy-Item backend\.env.example backend\.env.local
Copy-Item frontend\.env.example frontend\.env.local
```

The `.env.local` files are intentionally ignored by Git. Add provider API keys to `backend/.env.local`; never put secrets in frontend variables. Only variables prefixed with `VITE_` are intended for the browser.

### Start the backend

In one terminal:

```powershell
uv sync --project backend --extra dev
uv run --project backend uvicorn forge.api.main:app --reload
```

The API listens on `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

### Start the frontend

In a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173`.

For local chat and session routes, set `VITE_FORGE_API_KEY` or enter the
`FORGE_API_KEY` value in the frontend Settings view. Vite variables are public
browser configuration, so never use this approach for a shared or production
deployment.

After configuration, select **Start a task** (or **Sessions**) to open the
workspace. Create a **New chat**, choose a suggested task or enter your own
question, and select **Task options** only when you need to override the model,
include workspace-relative context files, or stream the response. The web
workflow is read-only: it cannot modify files or execute commands.

### Use the CLI

From the repository root:

```powershell
uv run --project backend forge --help
uv run --project backend forge init .
uv run --project backend forge models
uv run --project backend forge files .
uv run --project backend forge read README.md
uv run --project backend forge search "TODO"
uv run --project backend forge symbols "User"
uv run --project backend forge write src/example.py --content "print('hello')"
uv run --project backend forge run --workspace . -- python --version
uv run --project backend forge diff .
uv run --project backend forge checkpoints
uv run --project backend forge rollback
uv run --project backend forge index
uv run --project backend forge index --status
uv run --project backend forge map
uv run --project backend forge references User
uv run --project backend forge explain src/example.py
uv run --project backend forge context "Add validation to user registration"
uv run --project backend forge plan "Add validation to user registration"
uv run --project backend forge evaluate-planning
```

`forge models` checks configured providers and lists available models. Set `OLLAMA_HOST` in `backend/.env.local` if Ollama is not using its default local address.

`forge index` performs bounded, incremental repository indexing into a versioned SQLite database at `<workspace>/.forge/index.sqlite3`. It parses Python ASTs and TypeScript/JavaScript/JSX/TSX symbols, tracks imports, and resolves references without running code. Pass `--status` to view statistics and breakdown, or `--force` for a clean rebuild.

`forge map` generates a deterministic repository map with directory hierarchies, detected ecosystems (Python, Node), frameworks, and architectural boundaries.

`forge symbols <query>` searches functions, classes, methods, interfaces, and types using the persistent index (falling back to workspace regex search when unindexed).

`forge references <symbol>` inspects references across the codebase, distinguishing resolved symbol definitions from textual/unresolved references.

`forge explain <path>` inspects a file, summarizing its symbols, imports, incoming calls, and related test suites.

`forge context <task>` runs task-oriented context retrieval with explainable relevance scoring, keyword matching, test correlation, Git change boosting, and hard token-budget enforcement with manifest reporting.

`forge plan <task>` creates a concise, provider-neutral implementation plan from bounded repository context. Forge validates its JSON structure and rejects proposed repository paths that were not supplied in that context; it permits one no-tools correction for malformed output. The result is advisory only: it neither modifies files nor authorizes a later write or command.

Every plan first states whether Forge has enough information to make the change. The planner lists any detail it would have to guess (`missing_information`) and records a `decision`: `proceed`, with steps, or `clarify`, with one `clarification_question` and no steps. A clarification is shown as a question; it is never offered for approval and cannot start a write or command. Answer it in a follow-up task (for example with `--continue`) to plan again.

When supported configuration and relevant files are available in context, planning also shows repository-derived test suggestions. Suggestions have not been run and still require command approval.

`forge evaluate-planning` runs versioned offline plan-parser fixtures and reports acceptance and rejection counts. It checks parser boundaries, not the quality of a live model's plans.

`forge evaluate-planning --live` measures live planning only (M5.5). For each `m5-coding-3` task it builds the fixture in a temporary directory, asks the configured provider (Ollama or Gemini) for a plan through the unchanged planner, and validates and scores the plan. It never executes a plan: no writes, no commands, no Docker. Arms: `structured` (as today) and, for Gemini only, `unconstrained`, which withholds the response schema. Runs are bounded (`--max-requests`), deterministic (`--seed`), resumable (`--resume`), and record provider failures separately from planning failures. For example: `uv run --project backend forge evaluate-planning --live --model gemini --run-id m55-gemini --arm unconstrained --arm structured --rounds 7 --max-requests 40 --output .forge/m55/gemini.json --human-output .forge/m55/gemini.md`. `forge compare-planning-reports` compares one arm across two runs. See [M5.5 planning evaluation](docs/M5.5_PLANNING_EVALUATION.md).

`forge evaluate-coding` runs versioned M5 synthetic coding-task reference fixtures. It materializes isolated repositories and measures resulting files plus offline acceptance/regression commands. Its reference solutions validate runner determinism; they are not a Forge or provider quality score.

To evaluate the actual planned agent, opt in explicitly: `uv run --project backend forge evaluate-coding --live --model ollama --configuration-id local-qwen --verify-container --output .forge/m5-live.json --human-output .forge/m5-live.txt`. Build `forge-backend:latest` first. Live runs checkpoint atomically under `.forge/evaluations/<run-id>.json`; resume a stopped run with `--live --resume <run-id>` and the same execution settings. Docker independently runs each captured final snapshot in fresh read-only containers; the JSON keeps agent-recorded and independent evidence separate. Missing or cleanup-compromised verification cannot pass. `forge compare-coding-reports` checks report compatibility; `--common-completed` recalculates metrics from per-task outcomes over only the tasks completed (and, for `--verify-container` runs, independently verified) in every supplied report, with explicit denominators; reports without per-task outcomes and checkpoint-derived `.partial-report.json` files are rejected. Resumed reports record each resume and any attempt abandoned by an interruption. See [M5 evaluation](docs/M5_EVALUATION.md) for recovery, comparison limitations, and current status.

M5 reference validation is distinct from a real planned-agent evaluation. Reference fixtures accept only dataset-defined commands, reject absolute/traversal/symlink-escaping candidate paths, truncate reported output, use timeouts, and clean their temporary repositories. Verification coverage is started required commands / defined required commands; attempted, started, and completed counts are reported separately. Planning precision and recall use proposed and expected path counts; tool-budget usage reports actual calls / configured budget without capping. Live execution, durable checkpoints, and resume are implemented; a live run remains provider- and environment-dependent evidence, not a CI result. Missing measurements are reported as `null`, not as passing.

To prepare and review a plan before running the agent, use `forge --agent --planned -p "your task"`. Approving the plan enables planned write sequencing; each write and command still requires its own approval. The displayed step outcomes track file operations, not test results or proof of task completion.

### Planned implementation examples

Use a small repository-local task when the requested behavior can be established from the checked-out files. Forge prepares a bounded plan from repository context; it does not fetch external documentation for this kind of task.

```powershell
uv run --project backend forge --agent --planned -p "Add a focused test for the existing email validation helper and run its existing pytest file."
```

For a multi-file change, describe the behavior and affected boundary rather than prescribing unchecked paths. Review the displayed plan, then approve each proposed write and its exact verification command separately.

```powershell
uv run --project backend forge --agent --planned -p "Add a settings field for the retry delay, use it in the API client, update the related tests, and run the repository-derived focused checks."
```

If a separately approved verification command fails, Forge records its actual exit result, bounded output, and any conservative failure hint. It does not assign blame to the change automatically. You can approve one append-only plan revision and a focused re-check; command-attempt limits still apply. Forge does not re-run a failed command while the files are unchanged: after a failure the next step must be an approved corrective write or a plan revision. When the approved plan has no pending write left and no revision can be proposed, Forge stops and reports the failure instead of retrying. A timeout, denied command, or nonzero exit remains visible as such in the planned-run report.

If the agent proposes a correction, it can request one append-only revision to that plan. You review the revision separately, then review any proposed write or command as usual. A failed check and its rerun remain separate command results.

When the same separately approved command runs before and after a recorded write, a planned-run report can compare their outcomes. This is an observation, not proof of what caused a failure: the environment and other state may also have changed.

`forge files`, `forge read`, and `forge search` provide bounded access to the selected workspace. `forge write` shows a diff and requires explicit confirmation before atomically creating or replacing a file. It refuses sensitive paths, symlinks, parent traversal, and paths outside the workspace. Pass `--session <32-character-id>` to record approved, hash-only workspace change metadata in an existing session. Do not pass secrets as command-line content because shells may retain command history.

`forge checkpoints` and `forge rollback` track file modifications per task and provide safe rollbacks. Checkpoint payloads are versioned with canonical SHA-256 integrity checksums to detect accidental corruption or tampering, and rollback inspects current file hashes against post-change states to never overwrite unrelated changes made by the user.

`forge run` allows only `git`, `npm`, `node`, `python`, `python3`, `pytest`, `ruff`, and `uv`. It displays the resolved executable, exact arguments, working directory, and timeout, then requires confirmation (default: no) for each invocation. It does not invoke a shell; execution has a timeout and bounded output, and only a small environment-variable allowlist is inherited. This is an approval gate, not an OS sandbox: an approved program runs as the current user and can access resources permitted to that account.

**Sandboxed commands (opt-in).** With Docker, `forge run --sandbox docker -- pytest -q` runs the approved command in a container instead: no network, a read-only system, a non-root user, CPU, memory and process limits, and only the workspace mounted, with `.git` read-only and `.forge` and credential files hidden. Build the image once with `docker build -t forge-sandbox:latest deploy/sandbox`. The same flag works with `forge -p "..." --agent --sandbox docker`. To make it the default, put `{"execution": {"backend": "docker"}}` in `~/.forge/config.json`; a project's `.forge/config.json` may also select `docker`, but cannot switch back to the host or choose the image. The approval prompt shows which backend will run the command: the image ID, `network: none` and the limits, or "Not sandboxed". If Docker or the image is not available the command is refused; Forge never falls back to the host on its own. A sandboxed command can still change files in the workspace, and those changes are not checkpointed. The default is still the host.

Ollama, Gemini, and OpenRouter support bounded text generation, native structured tool calling (including streaming structured tool calls), and real-time streaming through the backend provider interface and authenticated API. Set `DEFAULT_MODEL` to `ollama`, `gemini`, or `openrouter` to select the generation provider. `POST /api/v1/agent/tasks/stream` streams responses via Server-Sent Events, and the web UI supports real-time streaming responses with typing indicators. `forge -p ...` runs a bounded, read-only repository task and persists it to a local session.

For CLI prompts, `--model` selects a provider. `GEMINI_MODEL` and `OPENROUTER_MODEL` select their concrete model IDs; `OLLAMA_MODEL` optionally pins an Ollama model. When it is unset, Forge asks Ollama for installed models and uses the first returned ID, rather than assuming a particular local installation. The Gemini and OpenRouter defaults are `gemini-3.1-flash-lite` and `recursive/flint-v1.1:free`. The OpenRouter default is explicitly zero-priced, but free routes can still be rate-limited or unavailable. A successful `forge models` result confirms model discovery, not that a particular model can generate or use tools for the configured account.

Add `--agent` to enable a bounded CLI tool loop with native structured tool calling:

- **Normal mode** (default): reads (`read_file`, `search_text`, `search_symbols`, `list_files`) are automatic; file writes (`write_file`) and allowlisted command execution (`run_command`) require separate interactive approval for each action.
- **Plan mode** (`--plan --agent` or `--policy plan`): read-only; attempts to modify files or execute commands are strictly blocked by policy without prompting for approval.
- **Autonomous mode** (`--policy autonomous`): allows only explicitly permitted actions to execute without interactive approval (`--allow-tool <tool>`). Autonomous permissions are disabled by default and can be configured through global (`~/.forge/config.json`) and project (`.forge/config.json`) settings.

All tool calls are dispatched through `ToolRegistry` and strictly validated against parameter schemas (unexpected fields are forbidden). HTTP agent endpoints remain strictly read-only. Repository context selection allocates token budgets across nested `FORGE.md`/`AGENTS.md` instructions, file inventories, and requested context files while honoring `.gitignore` and sensitive file exclusions.

For an external documentation question, run a read-only plan with research diagnostics:

```powershell
uv run --project backend forge --agent --plan --research-details -p "Explain how FastAPI 0.115 dependency injection relates to this repository; identify relevant files and cite the documentation."
```

Add `--acceptance-record .forge/live-acceptance.json` to write a repeatable JSON record for manual review. It captures the task/provider/model, report IDs and queries, inspection trace, cache/retrieval provenance, citations, final answer, and explicit pending claim/path checks. It records observations; it does not mark claims or paths as human-verified.

Research uses the configured search provider and may consume provider quota. The initial search decision and version classifications are heuristic; a source citation verifies excerpt provenance, not a claim's truth or compatibility. In normal agent mode, proposed writes show a diff and require approval; explicit autonomous permissions follow the autonomous policy described above. See [Development](docs/DEVELOPMENT.md) for limits, diagnostics, and security boundaries.

### Web research and evidence-grounded coding (Forge M4)

Forge provides a provider-neutral research subsystem for technical documentation retrieval, secure bounded fetching, explainable ranking, and evidence grounding:

`SEARCH_PROVIDER=auto` selects configured providers in this deterministic order: Brave, Tavily, then SearXNG. Set it explicitly to prevent fallback. Brave and SearXNG apply domain restrictions through search syntax; Tavily uses its `include_domains` restriction. Recency accepts `day`, `week`, `month`, or `year` where the provider supports it (the SearXNG adapter sends only its documented `day`, `month`, and `year` values, which an instance may still disable).

Citation provenance means Forge confirmed an excerpt and offsets against retrieved source text. It does not establish that a claim is factually correct; source-backed statements remain claim-unverified unless a separate verifier supplies that evidence.

For version-constrained queries, source results show source type and a version relevance label alongside retrieval status: `version_specific`, `feature_relevant`, `general_background`, `version_mismatch`, or `unknown`. Forge uses deterministic title, versioned URL, heading, and feature-local text heuristics; unrelated version mentions and conflicting feature-context evidence do not receive a version-specific label. Successful retrieval and a version match do not prove that a source supports a particular claim or establishes compatibility.

The CLI also labels sources `content verified` when document text was retrieved, or `metadata only` when retrieval or extraction failed. Metadata-only results retain their search title, URL and relevance assessment, but cannot supply excerpts or citations and are ranked after retrieved documents. Their scores describe metadata relevance and should be compared within that tier. A report is `partial` when some documents succeed and others fail. Earlier stored reports remain readable; their original labels and scores are not recomputed.

### Deploy SearXNG as a separate service

The standalone service definition is in [deploy/searxng](deploy/searxng). It
runs SearXNG in Docker separately from Forge. Copy its
`.env.example` file to `.env`, replace `SEARXNG_SECRET`, configure the service
base URL, and run `docker compose up -d` in that directory. For a separate
HTTPS deployment, set the Forge backend service to:

```text
SEARCH_PROVIDER=searxng
SEARXNG_URL=https://search.example.com
```

The service enables SearXNG's JSON response format, which Forge requires. Keep
it behind a TLS reverse proxy and private to Forge when possible.

```powershell
# Search technical topics across the web or specific documentation domains
uv run --project backend forge research "FastAPI dependency injection best practices"
uv run --project backend forge research "Pydantic v2 migration" --domain docs.pydantic.dev
uv run --project backend forge research "FastAPI dependency injection in version 0.115"
uv run --project backend forge research "React Router loaders" --limit 5

# Safely retrieve and extract structured content from a documentation page
uv run --project backend forge research fetch https://fastapi.tiangolo.com/tutorial/security/

# Inspect stored research reports, evidence excerpts, and citations
uv run --project backend forge research show <research-id>
uv run --project backend forge research sources <research-id>

# Manage the persistent document cache
uv run --project backend forge research cache --status
uv run --project backend forge research cache --clear

# Configuration check only; --live makes one quota-consuming request
uv run --project backend forge research doctor
uv run --project backend forge research doctor --live
uv run --project backend forge research evaluate --output backend/research-benchmark-baseline-m43.json
```

- **Security & SSRF defense**: `SafeDocumentFetcher` enforces strict network boundaries: HTTP/HTTPS only, rejects private/loopback/link-local/multicast/reserved IPv4 & IPv6 destinations, eliminates DNS rebinding by pinning pre-validated IPs, limits redirects, validates content types, and bounds response streams (2 MiB limit).
- **Retrieval diagnostics**: Failed sources retain a safe category and, when available, the original HTTP status. The CLI distinguishes access forbidden (403), page missing (404), rate limiting (429), remote server failures (5xx), timeouts, connection failures, unsupported types, size limits, and extraction failures. Forge never treats search snippets as a substitute for inaccessible page content.
- **Prompt-injection isolation**: External retrieved content is treated as untrusted data. External instructions cannot alter execution policies, system rules, or authorize writes/commands. Citations are strictly validated against verified source text.
- **Agent tools**: `web_search`, `fetch_url`, `search_documentation`, and `inspect_research` are available in `ToolRegistry` as read-only tools across normal, plan, and autonomous policies.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Check whether the API is responding |
| `GET` | `/api/v1/ready` | Check API key and workspace readiness |
| `GET` | `/api/v1/providers` | Read the default model and provider configuration status |
| `POST` | `/api/v1/research` | Submit a research query and generate an evidence-grounded report |
| `GET` | `/api/v1/research/{id}` | Inspect a previously generated research report by ID |
| `GET` | `/api/v1/research/{id}/sources` | Retrieve ranked sources and citations for a research report |
| `POST` | `/api/v1/generate` | Generate a bounded response using the configured provider |
| `POST` | `/api/v1/agent/tasks` | Run a read-only repository task in the configured workspace |
| `POST` | `/api/v1/agent/tasks/stream` | Stream a read-only repository task via Server-Sent Events |
| `POST` | `/api/v1/sessions` | Create a persistent workspace session |
| `GET` | `/api/v1/sessions` | List persistent workspace sessions |
| `GET` | `/api/v1/sessions/{session_id}` | Read a saved session, turns, and outcomes |
| `DELETE` | `/api/v1/sessions/{session_id}` | Delete one saved session |

Generation requires `Authorization: Bearer <FORGE_API_KEY>`. Set `FORGE_API_KEY` to a random value of at least 32 characters in `backend/.env.local`; production settings require it. The endpoint accepts at most 64 messages (up to 64,000 characters each) and limits generated output to 8,192 tokens. It does not expose workspace access or command execution.

For deployment behind an identity provider, set `AUTH_MODE=oidc` and
configure `OIDC_ISSUER` and `OIDC_AUDIENCE`. Forge verifies access tokens
against the issuer discovery document or `OIDC_JWKS_URL`, and optionally
requires `OIDC_REQUIRED_SCOPE` or `OIDC_REQUIRED_ROLE`. `api_key_or_oidc`
keeps the existing API-key mode available while also accepting OIDC tokens.

Example request body:

```json
{
  "model": "qwen2.5-coder:7b",
  "messages": [{"role": "user", "content": "Explain this code"}],
  "max_tokens": 1024
}
```

These are initial integration endpoints, not the agent execution API.

### Read-only agent tasks

`POST /api/v1/agent/tasks` requires the same bearer API key as generation and an explicit server-side `AGENT_WORKSPACE_ROOT`. The client cannot select the workspace root. It accepts a model, up to 32 chat messages, and up to 10 workspace-relative `context_paths`; Forge includes the bounded file list, optional `FORGE.md`, and requested readable files in the model context. It cannot write files, execute commands, create sessions, or stream responses.

```json
{
  "model": "qwen2.5-coder:7b",
  "messages": [{"role": "user", "content": "Explain main.py"}],
  "context_paths": ["main.py"]
}
```

### Persistent sessions

Sessions are stored in SQLite at `<AGENT_WORKSPACE_ROOT>/.forge/sessions.sqlite3`; that directory is excluded from workspace reads. Session routes require the same bearer key and use the configured workspace root. Create a session, provide its 32-character ID as `session_id` in later agent task requests, and Forge restores prior turns before the new message. Task responses and generation metadata are appended after a successful request. The CLI exposes the same store through `forge sessions create`, `list`, `show`, and `delete`; deletion requires confirmation.

Every API response includes an `X-Request-ID` header. Errors use a consistent JSON contract:

```json
{
  "error": {"code": "not_found", "message": "Resource not found."},
  "request_id": "..."
}
```

Validation errors may include sanitized field locations and messages. Unexpected errors return a generic message; logs include the request ID, method, path, status, duration, and exception type without echoing exception text.

## Backend configuration

`backend/.env.local` accepts `ENVIRONMENT` (`development`, `test`, or `production`), provider settings, `DEFAULT_MODEL`, `OLLAMA_MODEL`, `GEMINI_MODEL`, `OPENROUTER_MODEL`, `CORS_ORIGINS`, `INSTANCE_ID`, `LOG_FORMAT` (`text` or `json`), `METRICS_ENABLED`, and `LOG_LEVEL` (`DEBUG`, `INFO`, `WARNING`, or `ERROR`). `DEFAULT_MODEL` selects the provider; the provider-specific model settings select its model ID. Environment variables override the local file.

`FORGE_API_KEY` must be at least 32 characters when set. Generate one with `uv run --project backend python -c "import secrets; print(secrets.token_urlsafe(32))"` and keep it server-side. For production, set `ENVIRONMENT=production`, configure `FORGE_API_KEY`, and explicitly configure HTTPS origins in `CORS_ORIGINS`. The backend rejects wildcard, malformed, and localhost production origins. The development defaults are intended only for local use.

## Validation

```powershell
# Backend tests
uv run --project backend --extra dev pytest backend\tests

# Backend package build
uv build --project backend

# Frontend production build
Set-Location frontend
npm run build
npm run lint
```

Additional setup and troubleshooting notes are in [Development](docs/DEVELOPMENT.md).

## Security and configuration

- Keep credentials in `backend/.env.local` or in the process environment.
- Do not use secrets in `VITE_*` variables; frontend build-time variables are public.
- The API's development CORS allowlist is configured with `CORS_ORIGINS`.
- Command execution requires explicit per-command approval and is not exposed through the API. User authentication and model-generated tool safety are still required before remote agent workflows are exposed; the generation API key is not user identity. See [Implementation status and steps](docs/IMPLEMENTATION.md).
- Web research (Forge M4.1.1) validates and pins DNS results at connection time, retains the original hostname for TLS verification, validates redirect hops, and bounds response streaming. Source metadata and excerpts are enclosed as untrusted data. A public server can still relay requests, and an LLM can still be influenced by the meaning of retrieved text. See [Architecture](docs/ARCHITECTURE.md) for transport and SQLite recovery details.

## Deployment and support

Production releases should use explicit HTTPS CORS origins, a secret-managed
`FORGE_API_KEY` of at least 32 characters, and a mounted persistent workspace
directory. `GET /api/v1/health` is suitable for liveness,
`GET /api/v1/ready` reports whether the workspace and API key are configured,
and `GET /api/v1/metrics` exposes Prometheus operational metrics across instances.

The repository includes backend and frontend container images. Build them from
the repository root:

```powershell
docker build -f backend/Dockerfile -t forge-backend .
docker build -f frontend/Dockerfile -t forge-frontend .
```

Use secrets and TLS through the deployment platform rather than Docker build
arguments or `VITE_*` variables. The API key is shared bearer tooling, not user
identity or authorization. Add a real identity and authorization system before
exposing workspace or execution capabilities to multiple users.

### Local Ollama with Docker

Start a local Ollama server and download the small coding model used by Forge:

```powershell
docker compose up -d
docker compose logs -f ollama-model
```

The default model is `qwen2.5-coder:3b` (about 1.9 GB). Ollama remains
available only on `127.0.0.1:11434`, and downloaded models persist in the
`ollama-data` Docker volume. The existing local backend configuration already
uses that address. Set `DEFAULT_MODEL=ollama` and use
`qwen2.5-coder:3b` as the model name in API requests or frontend task options.

To use another model, set `OLLAMA_MODEL` before starting Compose, for example:

```powershell
$env:OLLAMA_MODEL = "qwen2.5-coder:3b"
docker compose up -d
```

Confirm the model is ready with `docker compose exec ollama ollama list`. Stop
the service with `docker compose down`; this retains downloaded models. Use
`docker compose down --volumes` only when you intend to delete them.

Report suspected vulnerabilities privately through the repository's security
policy. Operational support is provided on a best-effort basis in the issue
tracker; do not include provider keys or workspace contents in reports.

## License

MIT; see [LICENSE](LICENSE).
