# Development guide

## Prerequisites

- Python 3.12+
- uv
- Node.js 20.19+ and npm
- Git

## Local configuration

From the repository root:

```powershell
Copy-Item backend\.env.example backend\.env.local
Copy-Item frontend\.env.example frontend\.env.local
```

`backend/.env.local` is for server-only settings and provider credentials. `frontend/.env.local` contains browser-visible Vite settings only. Both local files are ignored by Git.

Backend environment variables:

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `development` | Runtime environment: `development`, `test`, or `production` |
| `FORGE_API_KEY` | empty | Bearer key for `POST /api/v1/generate`; at least 32 characters when set and required in production |
| `GEMINI_API_KEY` | empty | Gemini credential for the Gemini REST adapter |
| `OPENROUTER_API_KEY` | empty | OpenRouter credential for the OpenRouter REST adapter |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `OLLAMA_TIMEOUT_SECONDS` | `30` | Bounded Ollama request timeout in seconds (greater than 0 and at most 300) |
| `OLLAMA_MODEL` | empty | Optional Ollama model ID; CLI prompts and plans otherwise use the first installed model returned by Ollama |
| `DEFAULT_MODEL` | `ollama` | Generation provider: `ollama`, `gemini`, or `openrouter` |
| `AGENT_WORKSPACE_ROOT` | empty | Required server-side workspace root for read-only `POST /api/v1/agent/tasks` |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated allowed browser origins |
| `LOG_LEVEL` | `INFO` | Backend log level: `DEBUG`, `INFO`, `WARNING`, or `ERROR` |
| `INSTANCE_ID` | auto-generated | Unique node identifier for distributed clusters |
| `LOG_FORMAT` | `text` | Log format: `text` or `json` for structured log aggregators |
| `METRICS_ENABLED` | `true` | Whether Prometheus metrics scraping is enabled at `GET /api/v1/metrics` |
| `METRICS_TOKEN` | empty | Bearer token (at least 32 characters) that may read `/api/v1/metrics` and nothing else; without it the endpoint needs normal API authentication |
| `FORGE_CHECKPOINT_KEY_FILE` | `~/.forge/checkpoint.key` | Per-user key that signs rollback checkpoints; keep it outside any workspace. In containers whose user has no home directory, point it at a writable path |
| `RATE_LIMIT_REQUESTS` | `60` | Maximum requests from one direct client in each rate-limit window for authenticated generation, task, and session routes |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Positive length of the rate-limit window in seconds |
| `RATE_LIMIT_BACKEND` | `memory` | `memory` counts per process; `redis` shares one quota across every worker and instance using the same Redis URL and key prefix. Requires the `redis` extra (`uv sync --extra redis`) |
| `RATE_LIMIT_REDIS_URL` | empty | `redis://` or `rediss://` URL, required when `RATE_LIMIT_BACKEND=redis`. Treated as a secret: it may contain a password |
| `RATE_LIMIT_REDIS_KEY_PREFIX` | `forge:ratelimit:` | Key namespace; deployments sharing one Redis need distinct prefixes |
| `MAX_CONCURRENT_GENERATIONS` | `16` | Per-process cap on generate and agent task requests running at once (1-1000); extra requests get `503 server_busy` |
| `MAX_CONCURRENT_STREAMS` | `8` | Per-process cap on open agent SSE streams, counted within `MAX_CONCURRENT_GENERATIONS` |
| `TRUSTED_PROXIES` | empty | Comma-separated IPs or CIDR ranges of reverse proxies whose `X-Forwarded-For` header identifies the client for rate limiting; empty uses the direct address |
| `BRAVE_SEARCH_API_KEY` | empty | API key for the official Brave Search REST adapter (free tier 2,000 queries/month) |
| `TAVILY_API_KEY` | empty | API key for the Tavily Search API adapter (free tier 1,000 queries/month) |
| `SEARXNG_URL` | empty | Base URL of a separately deployed, self-hosted SearXNG instance (no API key required) |
| `SEARCH_PROVIDER` | `auto` | Search provider choice: `auto`, `brave`, `tavily`, `searxng`, or `mock` |
| `RESEARCH_CACHE_TTL_DAYS` | `7` | Cache expiration time in days for retrieved documentation |
| `RESEARCH_MAX_CACHE_DOCUMENTS` | `500` | Maximum number of documents retained in `.forge/research.sqlite3` |
| `RESEARCH_MAX_CACHE_BYTES` | `52428800` | Maximum byte capacity (default 50 MiB) for the research cache before eviction |
| `RESEARCH_SEARCH_TIMEOUT_SECONDS` | `10` | Bound for a provider search request (greater than 0 and at most 60) |
| `RESEARCH_TOTAL_TIMEOUT_SECONDS` | `60` | Overall limit on one research request, search and all fetches (greater than 0 and at most 600); sources still loading are recorded as timed out |
| `RESEARCH_MAX_CONCURRENT_FETCHES` | `4` | Documents fetched at once during research (1 to 10) |

Frontend environment variables:

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000/api/v1` | Versioned backend API base URL |
| `VITE_FORGE_API_KEY` | empty | Optional local-development API key; visible to the browser |

Generate an API key with `uv run --project backend python -c "import secrets; print(secrets.token_urlsafe(32))"`. Store it in `backend/.env.local`; do not commit it or put it in a `VITE_*` setting. The generation API requires this key in an `Authorization: Bearer ...` header and returns `503` until configured. Production mode requires both `FORGE_API_KEY` and `CORS_ORIGINS` with one or more HTTPS origins. Wildcards and localhost origins are rejected. Keep the local development settings for local use only.

The built-in rate limiter is a process-local sliding window keyed by the direct client address; it intentionally does not trust `X-Forwarded-For`. When deploying multiple API instances or putting Forge behind a reverse proxy, enforce an equivalent shared limit at the edge and configure the proxy/client-address chain there. Keep `backend/.env.local` out of images and source control; inject provider credentials and `FORGE_API_KEY` through the deployment platform’s secret store, rotate them on exposure, and grant only the runtime identity access to them.

`OLLAMA_HOST` must be an HTTP(S) origin with no embedded credentials, URL path, or query string. Set `DEFAULT_MODEL` to `ollama`, `gemini`, or `openrouter` to select the generation provider. To inspect configured providers and their available models:

```powershell
uv run --project backend forge models
```

Cloud provider adapters use a 30-second timeout. Ollama uses `OLLAMA_TIMEOUT_SECONDS` (30 seconds by default; raise it for a slower local model), while retaining a 300-second maximum. All adapters limit response bodies to 2 MiB and cap each generation request at 8,192 tokens. Authenticated generation is available at `POST /api/v1/generate`.

To enable read-only API task workflows, set `AGENT_WORKSPACE_ROOT` to the repository directory on the server. The API supports both synchronous tasks (`POST /api/v1/agent/tasks`) and real-time Server-Sent Events streaming (`POST /api/v1/agent/tasks/stream`). In the frontend, configure a local API key before opening the workspace, use a suggested task or your own question to begin, and open **Task options** only when you need a model override, up to 10 safe workspace-relative context paths, or streaming responses with live typing indicators. Tasks cannot write files or execute commands.

Sessions use SQLite at `<AGENT_WORKSPACE_ROOT>/.forge/sessions.sqlite3`; no additional database service or environment variable is required. Use `forge sessions create --workspace .`, `forge sessions list --workspace .`, `forge sessions show <id> --workspace .`, and `forge sessions delete <id> --workspace .` to manage the same sessions used by the API. The delete command asks for confirmation. `forge sessions show` also lists each agent command's status and where it ran, for example `passed: docker (container, image sha256:…), run 3f2a…` or `passed: host (not sandboxed), run …`; sessions saved before M6.3 say `backend not recorded`.

## Run locally

Run the backend in one terminal from the repository root:

```powershell
uv sync --project backend --extra dev
uv run --project backend uvicorn forge.api.main:app --reload
```

Run the frontend in another terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

The API is available at `http://127.0.0.1:8000`; its Swagger UI is at `http://127.0.0.1:8000/docs`. Vite prints the web URL after startup.

Run the CLI from the repository root:

```powershell
uv run --project backend forge --help
uv run --project backend forge files .
uv run --project backend forge read README.md
uv run --project backend forge search "TODO"
uv run --project backend forge symbols "Calculator"
uv run --project backend forge write src/example.py --content "print('hello')"
uv run --project backend forge run --workspace . -- python --version
uv run --project backend forge diff .
uv run --project backend forge checkpoints
uv run --project backend forge rollback
```

Workspace file operations reject absolute paths, parent traversal, escaped symlinks, sensitive files, and common generated directories. Reads and writes are capped at 1 MiB per file; searches also cap candidate files and result lines. `forge write` previews a diff and asks for confirmation before replacing or creating one file. It snapshots pre-change file states via `CheckpointManager` so tasks can be safely rolled back using `forge rollback`. Rollback detects conflicts when files were modified after the task and will never overwrite unrelated user edits.

`forge symbols` scans code files across the repository extracting functions, classes, methods, and interfaces without external language servers. It leverages the persistent SQLite index when present, falling back to workspace regex scanning.

`forge index` builds an incremental, persistent SQLite index in `<workspace>/.forge/index.sqlite3`.
- `forge index`: Runs incremental indexing, computing content SHA-256 hashes and updating only modified or added files.
- `forge index --status`: Reports indexed file counts, total symbols, language breakdown, and last indexing run stats.
- `forge index --force`: Triggers a clean rebuild from scratch.

`forge map` prints a deterministic repository map with directory hierarchy, summaries, and detected project boundaries.

`forge references <symbol>` lists references to a symbol across the repository, distinguishing resolved symbol targets from unresolved/textual references.

`forge research` provides web research, documentation retrieval, and evidence grounding:
- `forge research "query"`: Submits a query to the configured search provider, retrieves and extracts documentation pages, deterministically ranks them, and displays source-backed excerpts and citations. Provenance validation does not verify a claim semantically.
- `forge research "query" --domain <domain>`: Restricts search to specified documentation domain(s).
- `forge research "query" --version <version> --package <package>`: Supplies explicit version and package context for relevance assessment. A version can also be written as `version 0.115` or `v2` in the query.
- `forge research fetch <url>`: Safely fetches and parses a documentation URL using bounded HTTP retrieval with SSRF and DNS rebinding protections.
- `forge research show <id>`: Displays full details of a persisted research report.
- `forge research sources <id>`: Lists ranked sources and explainable scoring signals for a research report.
- `forge research cache --status`: Reports persistent document cache metrics, document counts, and capacity.
- `forge research cache --clear`: Prunes all cached documentation entries.
- `forge research doctor`: Checks provider configuration without network traffic or credential output. `forge research doctor --live` makes one bounded search against the selected provider and can consume provider quota; it never falls back after a failure.
- `forge research evaluate`: Runs the version-controlled M4.3.2 benchmark entirely offline. Use `--case <id>` for a subset, `--output results.json` for stable machine-readable output, and `--baseline results.json` to print compatible metric deltas. It never calls Tavily, SearXNG, or any live URL.

The M4.3.2 fixture benchmark has 40 framework, API, version, troubleshooting, duplicate, metadata-only, failed, mixed-retrieval, no-relevant, empty-result, and adversarial-ranking cases. It measures discovery relevance separately from retrieval outcomes; ranking precision uses `min(K, returned)` so missing slots are not silently treated as errors, and nDCG uses graded labels. Ranking metrics are macro averages across eligible cases, while evidence eligibility is micro-averaged across returned sources. JSON diagnostics include label-derived expected ordering, actual ranks, first relevant rank, grade distributions, retrieval/version mismatches, evidence-boundary violations, and duplicate counts. Retrieval failures remain discovery candidates but never document evidence. See `docs/M4.3.2_BENCHMARK_REVIEW.md` for the audit and limitations.

Regenerate the canonical baseline (without a self-comparison field) from PowerShell:

```powershell
uv run --locked --project backend forge research evaluate --output backend/research-benchmark-baseline-m43.json
```

To compare a candidate run, pass the saved baseline explicitly: `uv run --locked --project backend forge research evaluate --baseline backend/research-benchmark-baseline-m43.json`. Comparisons reject mismatched dataset versions, configuration/K, and metric definitions. The fixed fixtures do not measure live-provider recall, fresh web availability, or semantic correctness of generated claims; citation provenance is not semantic claim verification.

For live observation-only evaluation run `uv run --locked --project backend forge research evaluate-live --output live-observation.json`. It sends three public queries to the configured search provider and fetches returned pages and reference URLs through the safe fetcher, but does not initialize a model provider. `--no-judge` remains a compatible spelling for that mode. Model-assisted answer generation and judgment are opt-in: `--judge --judge-provider ollama --judge-model qwen2.5-coder:7b` (or another configured provider). This can use provider network access, quota, and paid API credits. Answer generation can occur even if the reference is unavailable; correctness judging requires non-empty reference text. Use `--human-review previous.json` to apply completed human reviews; original model assessments are retained separately.

An optional local JSON case file can be supplied with `--cases-file cases.json`. It is a strict array (or `{"cases": [...]}`) of objects with `id`, `query`, and `reference_url`; `expected_domain`, `source_category`, `package`, and `version` are optional. Case IDs must be unique, URLs must be absolute HTTP(S) URLs without credentials, and files are limited to 50 cases / 256 KiB. Results include schema and case-set hashes, start/completion timestamps, provider/model configuration, requested/completed counts, per-stage diagnostics, and denominator-bearing metrics. Compare runs only when their schema, case set, provider/model, mode, and configuration match.

The report compares normalized original and canonical URLs, including tracking-parameter removal and the fetched reference's redirect/canonical destination. `reference_found` means a retained search result URL matched; `reference_retrieval_success` means the reference independently yielded non-empty extracted text; `source_retrieval_status` describes each retained result; and `evidence_eligible` means it may be used as document evidence. A reference fetch failure is not itself a search miss. Known-target hit rate is not general recall. Evidence and reference text are bounded; cache timestamps can predate the run, and a timestamp alone does not establish freshness. Missing references, invalid judge output, or invalid supporting quotations produce an inconclusive answer. Authority and freshness stay unjudged unless the model assesses them. Exact quotation checks do not establish semantic support: model judgments remain fallible. Live sources and model output are nondeterministic. Avoid committing reviews with sensitive answers or notes.

M4.3.3 live JSON records three separate search-stage counts: provider raw results (before the query limit), selected results (within the query limit, before retrieval/deduplication), and ranked/deduplicated report sources (after URL/content-hash deduplication). A count that the research service did not record remains JSON `null`; the evaluator never reconstructs raw or selected counts from the final source list. Each `*_per_successful_search` metric reports a numerator, denominator, and value, but its denominator contains only successful searches with that specific recorded count. With no recorded observations, numerator and denominator are zero and value is `null`. Retrieval and evidence metrics use report sources only. Case `expected_domain` is measured against normalized source hosts using exact-host-or-subdomain matching (never a suffix match); `source_category` is measured against normalized `ResearchSource.source_type`. Missing metadata is unavailable, not a mismatch. `package` and `version` only provide query context; they are not verified version evidence. Judge source IDs, metadata-only evidence, duplicate source judgments, and source/reference quotes are validated; a malformed or invalid judgment is inconclusive. Run comparison requires schema, case set, provider/mode/judge fields, configuration and metric definitions; it indicates measurement compatibility, never deterministic reproducibility.

Use `--fresh` to bypass cached documents and refetch each page; successfully extracted documents update the cache. This is useful after extraction changes or when checking current page availability.

With `SEARCH_PROVIDER=auto`, provider priority is Brave, Tavily, then SearXNG. Use an explicit provider selection to avoid automatic selection. Brave and SearXNG encode domain restrictions in the query syntax; Tavily sends a restrictive domain allowlist. The SearXNG adapter sends its documented `day`, `month`, and `year` recency values; JSON output and recency filtering can still be disabled by the individual instance.

An empty search is reported separately from failed retrieval. If some documents fail, the report is partial; if all fail or yield no extractable text, it fails. Each failed source retains its stable `src_N` identifier, domain, safe category, and (for HTTP responses) original status. Categories are access forbidden (403), page not found (404), rate limited (429), remote server failure (5xx), timeout, connection failure, unsupported content type, size limit exceeded, and extraction failure. Documents are fetched sequentially through the secure fetcher. Search snippets are untrusted, incomplete discovery material—not document evidence—and are never used as a replacement when direct retrieval is blocked. Ranking is heuristic: an apparent documentation domain or a version mention does not prove authority or compatibility, and no semantic claim verification is performed.

### Standalone SearXNG service

The repository contains an isolated SearXNG deployment in
`deploy/searxng`. It runs SearXNG in Docker outside the Forge API service,
enables the JSON format Forge uses, and stores search cache data in a Docker
volume. The bundled private configuration disables SearXNG's IP limiter. Copy
`deploy/searxng/.env.example` to its ignored `.env`, set a
unique `SEARXNG_SECRET`, and run `docker compose up -d` from that directory.
For a separately hosted production service, terminate TLS at a reverse proxy,
keep SearXNG private where possible, then set the backend service's
`SEARXNG_URL` to the HTTPS origin and `SEARCH_PROVIDER=searxng`.

An empty search is reported separately from failed retrieval. If some documents fail, the report is partial; if all fail or yield no extractable text, it fails. Documents are fetched sequentially through the secure fetcher. Search snippets are not document evidence. Ranking is heuristic: an apparent documentation domain or a version mention does not prove authority or compatibility, and no semantic claim verification is performed.

Sources record the requested version, any single version detected in a `v`-prefixed URL path segment, title, or retrieved text, and the evidence used. The existing version status is `match`, `mismatch`, `unknown`, or `unversioned`; a separate unpinned flag records `latest`, `stable`, or `current` URL paths. The query and `sources` CLI tables also display `version_relevance`: `version_specific` for a matching explicit version, `version_mismatch` for a different version, `feature_relevant` for feature and framework overlap, `general_background` for feature overlap alone, or `unknown` when evidence is insufficient. This lexical assessment can misinterpret unrelated version mentions and does not verify claims or compatibility. Multiple detected versions are ambiguous, and a less-specific version cannot establish a more-specific requested release. Existing reports load with relevance `unknown` when the field was not recorded.

`forge explain <path>` explains a file by listing its defined symbols, imports, incoming caller references, and associated test files.

`forge context "<task>"` tests task-oriented context retrieval, outputting an explainable manifest of included/excluded files and token usage.

### Repository intelligence specifications & limitations

- **Supported languages**:
  - Python (`.py`, `.pyi`): Full AST parsing extracting functions, classes, methods, docstrings, signatures, constants, imports, and reference calls.
  - TypeScript & JavaScript (`.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`): Structural and lexical parsing extracting classes, methods, functions, interfaces, type aliases, constants, ES6/CommonJS imports, and references.
- **Unsupported analysis cases**:
  - Dynamic runtime metaprogramming, `eval`, `getattr`, `importlib`, and monkey-patching cannot be fully resolved statically and are marked as unresolved/textual matches.
  - Cross-file type inference without compilation artifacts.
- **Indexing limits**:
  - Maximum 5,000 files per workspace scan (`max_files`).
  - Maximum 1 MiB per file (`max_file_bytes`). Larger files have bounded hash computation and are omitted from AST parsing.
  - Excluded directories (`node_modules`, `.git`, `.forge`, `.venv`, cache dirs) and sensitive files (`.env`, secrets, private keys) are never indexed.
- **Retrieval limitations**:
  - Token budget enforcement is strictly applied with conservative token estimation (`~4 chars/token`). Lower-priority files are truncated or excluded when the budget ceiling is reached.

`forge -p "..." --agent` enables the autonomous coding agent loop:
- In `normal` mode (default), read operations execute automatically while writes and allowlisted commands require interactive user confirmation.
- In `plan` mode (`--plan --agent` or `--policy plan`), read-only actions are permitted and mutations or commands are strictly blocked by policy.
- In `autonomous` mode (`--policy autonomous`), actions in `--allow-tool` or configured in `~/.forge/config.json` / `.forge/config.json` run without prompting. Autonomous permissions are disabled by default.

`forge run` permits only `git`, `npm`, `node`, `python`, `python3`, `pytest`, `ruff`, and `uv`. Pass `--` before the command to separate Forge options from the command arguments. Forge previews the resolved executable and full argument vector, states that the command is not sandboxed, then asks for per-command approval with a default of no. The process runs without a shell, is limited to 300 seconds and 1 MiB of captured output per stream by default, and receives only an environment-variable allowlist. Every process a command starts is ended when the command's own process exits, times out or is cancelled, so a command that starts a background server will see it stopped. On Windows this uses a Job Object and also covers detached processes and Forge itself being killed. On Linux and macOS it uses the command's process group, which a process can leave with `setsid`; such processes are not contained until the M6.2 sandbox. These controls are not an OS sandbox; approved programs run as your current user and may access resources available to that account. The command runner is not available through the API.

**Sandboxed commands (opt-in).** With Docker, `forge run --sandbox docker -- pytest -q` runs the approved command in a container instead: no network, a read-only system, a non-root user, CPU, memory and process limits, and only the workspace mounted, with `.git` read-only and `.forge` and credential files hidden. Build the image once with `docker build -t forge-sandbox:latest deploy/sandbox`. The same flag works with `forge -p "..." --agent --sandbox docker`. To make it the default, put `{"execution": {"backend": "docker"}}` in `~/.forge/config.json`; a project's `.forge/config.json` may also select `docker`, but cannot switch back to the host or choose the image. The approval prompt shows which backend will run the command: the image ID, `network: none` and the limits, or "Not sandboxed". If Docker or the image is not available the command is refused; Forge never falls back to the host on its own. A sandboxed command can still change files in the workspace, and those changes are not checkpointed. The default is still the host.

The global config also takes `"sandbox": {"image": "<local image>", "image_id": "sha256:<64 hex>"}` under `execution` to choose another image or pin the exact one; preflight refuses an image whose ID differs from the pin. An unknown backend name anywhere is an error rather than the host, so a mistyped `docker` cannot run commands unsandboxed. Tests never read your real `~/.forge/config.json` execution settings (`backend/tests/conftest.py`).

## Tests and builds

### Docker sandbox acceptance suite (M6.2)

The sandbox backend's isolation claims rest on `backend/tests/test_docker_sandbox.py`. Without Docker only its unit tests run; the acceptance tests skip. To run them (Docker Desktop on Windows, or Docker Engine on Linux):

```bash
docker build -t forge-sandbox:latest deploy/sandbox
cd backend
FORGE_SANDBOX_TEST=1 uv run pytest tests/test_docker_sandbox.py -v -rs
```

PowerShell: `$env:FORGE_SANDBOX_TEST = "1"` before `uv run pytest ...`. Each test plants canaries (a file outside the workspace, secrets in it, a host environment variable, a host TCP listener) and fails if any is seen. On Windows the planted-symlink test skips unless the account can create symlinks (Developer Mode). `docker ps -a --filter label=forge.exec=1` lists any container a run left behind; there should be none.

### M4.5 implementation planning

`AgentService.prepare_implementation_plan()` uses the existing bounded repository-context and optional research preparation paths, but does not dispatch tools or grant execution permission. It accepts one strict JSON plan, validates referenced paths against the supplied context manifest, and allows one no-tools correction. A returned plan remains advisory until later execution work preserves the existing policy and approval boundaries.

When a finding fails exact-excerpt validation, the repair request can suggest bounded similar source lines that were already included in the planning context. The repaired plan must still pass the same exact-file evidence checks; suggestions do not establish semantic correctness or guarantee a valid plan.

For Ollama planning requests, Forge supplies the strict plan JSON Schema and reserves at least 2,048 output tokens so required sections are not truncated by the interactive answer budget. When repository-derived verification candidates exist, the planner selects a `candidate-N` identifier; Forge resolves it to the candidate's exact argv and working directory before validation or execution. A model cannot use a candidate identifier to provide different command arguments. Providers without constrained-output support retain the same post-generation parser and validation gates.

Planner steps may reference top-level acceptance criteria by `criterion-N` identifiers. Forge checks each identifier and command-to-step ownership before resolving it to the exact criterion text. The Ollama output schema constrains finding descriptions to a neutral label; paths, symbols, and exact evidence excerpts still undergo repository validation. These checks establish provenance and binding, not whether the plan satisfies the user's intent; review the plan before approval.

Planning includes the user task as bounded JSON data, rejects path-shaped references absent from the context manifest, checks structured symbol references against definitions in their associated files, and validates research citation labels against supplied evidence. Python and JS/TS symbol extraction uses the existing language parsers when available, with a conservative fallback for unsupported text. Explicit free-text `function`, `class`, `method`, and `symbol` claims in repository findings are checked against the separately validated structured symbol field. These checks are deterministic provenance support, not semantic entailment judgments; unconstrained natural-language claims remain outside scope.

Planning suggests `pytest -- <test-file>` for observed Python test files when an ancestor `pyproject.toml` declares pytest in project dependencies or contains a pytest configuration table, and `npm run test` when a supplied package manifest and npm lockfile exist and the manifest defines that script. These candidates are bounded, advisory, and may be unavailable in the current environment; their relevance and success are not verified. Other package managers, dependency declaration formats, and test associations are not inferred. The existing command policy and per-command approval remain in force.

Before validation, Forge may correct two non-executable plan annotations: it drops a step symbol found only in a different observed file, and it assigns unowned acceptance criteria to the sole write step of a single-write plan. It never adds a path, write, or command. Each correction is returned in `PlanPreparationResult.normalizations`, shown at plan review, and stored in planned-run evidence and M5 attempt records (`plan_normalizations`). It is never applied silently.

`run_autonomous(..., approved_plan=plan)` revalidates the plan against current context. A `write_file` call must target a dependency-ready step; the established write approval, policy, and checkpoint flows still run. Step state changes only after the tool result is available.

The optional `forge --agent --planned -p "..."` workflow prepares and displays a plan, asks for explicit plan approval, and persists step outcomes in the session. It supports normal policy only; plan approval does not authorize individual writes or commands. A completed step records successful planned file operations, not semantic completion or verification.

Planned runs display a deterministic completion report derived from tool results rather than the model's final prose. It lists modified and unchanged files, step states, command outcomes, and planned checks whose execution has not been matched to the plan. A zero exit is reported as a command result, not proof that tests passed. Session summaries omit command arguments and working directories.

The report also matches the original repository-derived suggestions against command attempts by exact argument vector and working-directory text. It records the latest attempt's status and whether that attempt followed the last successful changed write; denied or failed attempts never become passes. A pass before a subsequent write is marked as preceding the write. Free-text plan verification descriptions remain unconfirmed, and a matching zero-exit command does not establish test coverage.

Repository-derived verification commands are also bound to their owning plan step and acceptance criterion. An exact command match records the latest observed command status against that criterion; a different or ambiguous command match does not receive a binding. Binding proves command provenance and result association only—it does not prove that a natural-language acceptance criterion is satisfied.

Planned CLI runs display actual command results, including exit status, timeouts, and output truncation. Denied or invalid commands are identified as not executed. Commands are not automatically classified as tests, and a nonzero exit is not assumed to be caused by the change. Command output is bounded and may be sensitive; review it before sharing.

Command outcome categories distinguish approval denial, policy rejection, invalid requests, startup failure, timeout, zero exit, and nonzero exit. They use execution metadata and typed errors; they do not infer whether a nonzero exit reflects the change, an existing baseline, dependencies, or the environment. Bounded capture reserves space for both stdout and stderr.

Planned reports can include optional failure hints for recognizable import, network, and assertion error patterns, as well as startup failure and timeout metadata. These are lexical observations of untrusted command output, not root-cause classifications: even a missing import might be introduced by a code change. Multiple distinct matching patterns are marked ambiguous. Change-related versus baseline attribution remains `unknown`; denied and successful commands do not receive a failure hint.

If a separately approved command completed before the first successful changed write, a later failure may be compared against that observation when argument vector, working directory, and timeout match exactly. A prior pass followed by a failure, or identical untruncated failure output on both runs, is reported as an observation—not a causal conclusion. Different or truncated failure outputs are inconclusive. Commands may themselves change state, and the environment is not isolated, so these comparisons do not prove a clean baseline or attribute the failure to the change. No baseline is run automatically.

Agent tasks allow at most eight command dispatch attempts in total and at most two attempts for identical argument vectors and working directory, regardless of timeout changes. The limit includes denied and invalid dispatches. When exceeded, remaining calls in the batch are blocked and the agent is asked to summarize without tools. This is an attempt bound, not automatic diagnosis or repair; it does not establish that a previous failure was related to the change. Each permitted command still requires the configured approval.

During normal `--planned` execution the model may propose one append-only revision. Forge validates references against available repository and research evidence, preserves all earlier steps and plan metadata, and asks for explicit approval. The new step does not authorize a write or command: those use the existing approval and checkpoint boundaries. The agent may request a second execution of a failed check after correction, subject to the existing command limit. Verification relevance and failure attribution remain unverified.

Offline plan-reference and workflow-quality measurements live in `forge.agent.evaluation`. Their denominators count expected or proposed references across fixtures, and zero-denominator metrics return `null`. The quality suite covers scripted planner requirements, actual verification selection, approvals, write and command outcomes, failure/recovery behavior, and deterministic reports. These fixtures measure the production boundaries and real tool outcomes with synthetic providers; they are not measured model quality or a representative live-provider benchmark.

`forge evaluate-planning` runs the versioned M4.5 plan-boundary dataset through the production parser without a model or network. Valid acceptance divides accepted valid fixtures by all valid fixtures; invalid rejection divides rejected invalid fixtures by all invalid fixtures. Each fixture is reported separately. This measures schema and structured-reference boundaries only, not planning quality, prompt grounding, provider behavior, or execution quality. Additional mocked execution cases in `test_m45_offline_evaluation.py` exercise approvals, writes, command outcomes, and reports; these are not a representative model-quality benchmark. Generated plans must include all top-level sections, although their lists may be empty when applicable.

`forge evaluate-planning --live` is the M5.5 planning-only evaluation (`forge.agent.planning_evaluation`). It calls `AgentService.prepare_implementation_plan` unchanged for each sample, in a temporary fixture that it hashes before and after, and stops the run if planning changed a file. The labels in `agent/benchmarks/m55_planning_labels.json` (expected decision and lexical requirement labels) are bound to the `m5-coding-3` bytes. Expected and forbidden write paths come from the dataset. The checkpoint is `.forge/evaluations/planning/<run-id>.json`. Definitions, metrics, the claim rule and limitations are in [M5.5 planning evaluation](M5.5_PLANNING_EVALUATION.md). Tests: `tests/test_m55_planning_evaluation.py` (scripted providers and a mocked Gemini endpoint; no network).

`test_m45_repository_quality.py` also measures the real planner with scripted provider responses on synthetic repositories and measures verification suggestions against labeled test files. Requirement recall counts exact fixture-label matches over all expected labels, including rejected plans; selection precision counts relevant suggested tests over all suggested tests. These fixtures intentionally include an irrelevant observed test and missing/rejected results. The tests disable external research; the numbers measure these fixtures and cannot establish general model quality or semantic equivalence.

`test_m45_failure_attribution.py` evaluates before/after comparisons against positive and adversarial cases, including changed arguments, truncated output, denied commands, and timeouts; it also exercises separately approved commands through the agent loop. Each per-case exact-label recall has one expected observation in its denominator. This is deterministic fixture coverage, not proof that real-world failures can be causally attributed.

From the repository root:

```powershell
uv run --project backend --extra dev ruff check backend\src backend\tests
uv run --project backend --extra dev pytest backend\tests
uv build --project backend
```

From `frontend/`:

```powershell
npm run test
npm run lint
npm run build
```

The CI workflow (`.github/workflows/ci.yml`) runs on pushes to `main` and on pull requests. Its jobs:

- **backend** (Ubuntu and Windows): `uv sync --locked` with the `dev` and `redis` extras, then ruff, pytest and `uv build`. `--locked` fails if `uv.lock` is out of date.
- **redis-integration**: the shared rate-limiter tests against a pinned Redis service container. It fails if any of them is skipped.
- **frontend**: `npm ci`, which fails if `package-lock.json` is out of date, then the tests, lint and build.
- **dependency-audit**: `pip-audit` over every locked Python package and extra, and `npm audit --audit-level=high`. It also runs weekly, so advisories against unchanged lockfiles still fail a run.
- **docker-integration**: the M5 container verification suite. It fails if any of those tests is skipped.

The ruff rules live in `backend/pyproject.toml`, and ruff is pinned in the dev extra so CI and local runs agree. To match CI locally, install the same extras with `uv sync --extra dev --extra redis`; the real-Redis tests run when `FORGE_REDIS_TEST_URL` is set.

To make CI a merge gate, a repository admin marks its jobs as required status checks on `main` (Settings → Branches, or a ruleset). Once they are required, changes reach `main` through pull requests rather than direct pushes:

```bash
gh api -X PUT repos/<owner>/forge/branches/main/protection --input - <<'JSON'
{"required_status_checks": {"strict": true, "contexts": [
  "backend (ubuntu-latest)", "backend (windows-latest)", "redis-integration",
  "frontend", "dependency-audit", "docker-integration"]},
 "enforce_admins": false, "required_pull_request_reviews": null, "restrictions": null}
JSON
```

## Operations and metrics

`GET /api/v1/metrics` is intended for a trusted Prometheus scraper and requires
a bearer token: `METRICS_TOKEN` if it is set, or otherwise normal API
authentication (`FORGE_API_KEY` or an OIDC token). Give the scraper
`METRICS_TOKEN` (`authorization.credentials` in Prometheus) rather than the API
key; it grants access to metrics only. Without any configured authentication
the endpoint returns `503`.
Metric paths are deliberately canonicalized: session and research IDs are not
labels, and unmatched URLs are grouped as `/unmatched`. Alert on sustained
`/unmatched` traffic through access logs or edge telemetry rather than relying
on a per-URL metric series.

## Research security and verification (Forge M4.1.1)

Research tests use mock transports and a loopback TLS server without public DNS, public websites, or API keys. The TLS test diverts the final socket route to loopback and asserts the numeric IPv4 or IPv6 destination passed to TCP. HTTP, SNI, and certificate checks run through the real transport. Native IPv6 socket connectivity is outside that fixture's coverage.

Use `SafeDocumentFetcher(test_transport=httpx.MockTransport(handler), dns_resolver=fake_resolver)` for mock tests. Use `allow_unsafe_test_client=True` only when a test needs control of an entire client.

The backend workflow targets Linux and Windows with Python 3.12. macOS is unverified.

```powershell
# Run the complete research test suite
uv run --project backend --extra dev pytest backend\tests -k research

# Run dedicated security and reliability hardening tests
uv run --project backend --extra dev pytest backend\tests\test_research_security_fetcher.py
uv run --project backend --extra dev pytest backend\tests\test_research_connection_security.py
uv run --project backend --extra dev pytest backend\tests\test_research_security_prompt.py
uv run --project backend --extra dev pytest backend\tests\test_research_reliability_citations.py
uv run --project backend --extra dev pytest backend\tests\test_research_persistence_hardening.py
```

### Agent research configuration (M4.4)

The initial agent research decision uses external-documentation cues; a model in the autonomous loop may also request research. A provider is not mandatory for repository-only work. These optional backend environment settings have safe defaults:

- `AGENT_RESEARCH_MAX_CALLS=2`
- `AGENT_RESEARCH_MAX_SOURCES_PER_CALL=5`
- `AGENT_RESEARCH_MAX_CHARS_PER_SOURCE=6000`
- `AGENT_RESEARCH_CONTEXT_MAX_TOKENS=1200`

Use `forge --agent --research-details -p "..."` to inspect task-level research diagnostics. Normal CI remains offline: inject `MockSearchProvider` and a mock fetcher in tests. The limits bound agent orchestration only; secure HTTP timeout, SSRF/DNS pinning, redirect, TLS, response-size, and extraction controls remain enforced by the research subsystem.

Specify the intended dependency, behavior, and target route when requesting a change. Diagnostics distinguish report-qualified source IDs, available citations, and citations actually present in the final answer. Citation matching establishes provenance only; it does not prove the claim or source authority. A source with unknown version relevance cannot establish version compatibility. Search results can include third-party sources; a successful fetch does not mean official documentation was consulted.

`--research-details` includes a bounded title and excerpt, per-source exclusion reasons, query and report IDs, version classifications, quota denials, and whether the agent step limit was reached. The initial documentation query is a heuristic: inspect it when results are irrelevant. Recognized package names use an official-domain filter for that initial query; failed retrieval stays a failure and the agent may use a remaining call to search more broadly. A source-level version classification is not proof that a particular excerpt supports a version-specific claim.

The same flag prints a separate inspection trace: context manifest paths and ordered tool outcomes with observed paths and whether an identical call reused a previous result. Paths indicate supplied or returned metadata, not proof that the model understood the files. Source diagnostics persist `retrieval_origin` (`network`, `cache`, or `unknown`) and the original retrieval timestamp through report reloads. Older reports written before provenance storage retain `unknown`; Forge does not infer it from a timestamp. A network fetch and its timestamp do not establish that a page is current.

Final-answer diagnostics also include `evidence_status`, `version_compatibility_uncertain`, and `repository_inspection_incomplete`. Forge withholds an affirmative requested-version compatibility statement if its eligible evidence is not version-specific, and withholds final repository path recommendations that were not observed in supplied context or successful tool metadata. Repository tools carry observed paths explicitly; Forge does not infer inspection from arbitrary returned prose. Root-level, nested, and Windows-separator references normalize consistently, while a similarly named path is not treated as observed. External HTTP(S) links are not repository-path claims. These deterministic guards do not prove semantic support for a general claim; they preserve repository-only analysis and report external uncertainty instead.

Cache diagnostics include `cache_decision`, `recovery_attempted`, and `recovery_reason`. A recent failed recovery may be reused as an incomplete result without evidence; an unusually short cached extraction can trigger a bounded refresh. `stopped_for_repeated_tools` indicates that the agent requested an identical inspection again and was directed to synthesize. `step_limit_reached` separately indicates exhaustion of the fixed tool-turn limit. Search failures before a recovery report is returned can be retried on a later task.

For a reproducible live smoke test (with Tavily configured), run:

```powershell
$env:SEARCH_PROVIDER = "tavily"
uv run --project backend forge research doctor --live
uv run --project backend forge --model gemini --agent --plan --research-details -p "Use FastAPI 0.115 documentation to review dependency injection in this repository. Inspect backend/src/forge/api/routes/health.py and backend/tests/test_api.py, cite retrieved evidence, explicitly state if version compatibility is unverified, and give concrete pytest verification commands using existing files."
```

For a repeatable manual live-acceptance artifact, add `--acceptance-record .forge/live-acceptance.json`. The JSON includes task/query/provider/model data, report IDs, inspection trace, cache decisions and persisted source provenance, citations, final answer, plus pending human claim and path verification fields. Review and complete those fields outside Forge; the artifact never treats citation provenance or observed paths as semantic verification.

This example requires configured Tavily and Gemini credentials and may use their quotas. For SearXNG, configure `SEARXNG_URL` and set `SEARCH_PROVIDER` to `searxng` instead. Check the query, exact excerpts, citation labels, nonzero context tokens, inspected paths, verification commands, and version-specific claims against the supplied evidence. The result is a live-provider observation, not a CI test: report retrieval, quota, or provider failures honestly rather than treating metadata or search snippets as evidence. Current known limitations and the recorded acceptance result are in [Implementation](IMPLEMENTATION.md).

### Research security limitations and guarantees

- **SSRF and IP filtering:** Blocks loopback, private, link-local, multicast, cloud metadata (AWS, Azure, Alibaba), and non-global IP addresses. DNS pinning prevents DNS rebinding between check and connect. *Limitation:* Does not inspect or block requests passing through external, publicly accessible proxy chains or open redirects on remote legitimate third-party services.
- **Prompt-injection defense:** Applies delimiter armoring, HTML/XML angle bracket escaping, and chat control token defanging to ensure retrieved content remains enclosed passive data. *Limitation:* Prompt-injection boundaries reduce risk and contain structure, but do not provide an absolute mathematical guarantee against indirect semantic injection or LLM manipulation.
- **Evidence verification:** Character offsets are verified against retrieved sources. *Limitation:* Keyword matching establishes relevance, but claim-level semantic correctness is explicitly unverified without a secondary LLM verification step.
- **SQLite recovery:** Preserve `research.sqlite3*.corrupt.*` for inspection. These files can contain sensitive research data. Stop external SQLite clients and older Forge processes before handling them. Keep `research.sqlite3.lock.sqlite3` in place while Forge is running so every process coordinates through the same file.

## Troubleshooting

### M5 coding benchmark boundaries

`forge evaluate-coding` defaults to reference-fixture validation; that mode does not call a model, assess provider quality, or change the selected workspace. `--live` explicitly selects the provider-backed planned-agent workflow. Fixture verification commands are trusted benchmark data, never model output. A captured planned-run attempt must be evaluated from recorded final state; it must not execute a benchmark task in a user's working repository. Reference reports omit command durations and normalize the elapsed value in standard `unittest` summary lines, while preserving output diagnostics and exit status.

Attempt capture requires an active benchmark-owned `isolated_coding_fixture`. Binary files and symlink targets are represented by hashes, without following links. To record boundary observations, pass `fixture_command_observer(fixture)` as `command_state_observer` to `run_autonomous`. These digests cannot detect temporary changes during a command or concurrent mutation, and the fixture is not an OS sandbox; recorded verification therefore remains unverified. Evaluation uses task-scoped command IDs without rerunning commands; IDs are currently assigned by exact argv matching during capture.

`verify_attempt_in_container(record)` separately verifies a complete regular-text snapshot using the task's trusted Python commands. It requires a trusted local `forge-backend:latest` image and Docker; it never pulls an image. It creates a temporary snapshot image and runs each check in a fresh read-only container with networking disabled, a non-root user, dropped capabilities and resource limits. This is independent verification, not the agent's recorded command result. The Docker daemon, base image, host kernel, and benchmark commands are trusted; containers do not prove semantic correctness or prevent code from modifying its own in-memory execution. Image layers temporarily contain snapshot contents; do not use this with secrets. Binary or symlink snapshots cannot be reconstructed from their hashes and are rejected. Docker errors fail closed. Live runs use locked checkpoints and can resume; see [M5 evaluation](M5_EVALUATION.md) for the commands, comparison restrictions, and remaining limitations.

- **Model provider rejects a CLI prompt:** Forge displays the upstream HTTP status when available, without printing the provider response body. HTTP 503 indicates the provider reported a service failure; retry later and check provider availability. A status alone does not identify the cause, and retries may consume quota.

- **Research reports a partial result:** Search and page retrieval are separate. A
  source warning identifies the stable source ID and, when available, its safe
  failure category and HTTP status. Use `forge research sources <research_id>`
  to inspect saved sources and `forge research fetch "<url>"` to retry one page.
  Historical reports retain the diagnostics recorded at the time. On November
  30, 2026, an isolated fetch of the reported Stack Overflow question returned
  HTTP 403; access to that page remains subject to the remote site's policy.
- **Frontend reports API offline:** Start the backend and check `VITE_API_BASE_URL` and `CORS_ORIGINS`. The frontend dev origin must be in the backend CORS list.
- **Provider secrets do not show as configured:** Put them in `backend/.env.local`, restart the backend, and do not prefix backend secrets with `VITE_`.
- **Missing Python dependencies:** Run `uv sync --project backend --extra dev` from the repository root.
- **Missing frontend dependencies:** Run `npm install` from `frontend/`.
