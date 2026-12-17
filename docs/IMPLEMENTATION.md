# Implementation status and steps

This document is the implementation checklist and handoff point for the project. It distinguishes working foundations from planned work; README feature descriptions must not imply that planned behavior is already available.

## Current status

### M5 stage 1

- [x] Add a versioned deterministic coding-task benchmark covering reproducible bugs, small features, API changes, failing tests, behavior-preserving refactors, code-plus-test work, related files, ambiguous requirements, and insufficient repository information.
- [x] Evaluate fixture candidates against materialized repository state and offline acceptance/regression commands, rather than final prose alone. Independent metrics report task success, acceptance/regression pass rates, correct changes, scope, unnecessary modifications, unsupported claims, verification coverage, false completion, recovery, tool budgets, and planning-path precision/recall.
- [x] Feed real planned agent/provider runs into the M5 benchmark (`forge evaluate-coding --live`) and compare outcomes only with matched task/configuration records (`forge compare-coding-reports`). Live runs checkpoint durably and resume; see [M5 evaluation](M5_EVALUATION.md).

The `forge evaluate-coding` reference runner has no provider, network, paid API, or model-download dependency. It validates fixture and scoring determinism; it does not establish Forge's general coding quality. A task is successful only when its resulting expected repository state, scoped changes, acceptance checks, and regression checks all pass. A zero-exit command alone is not task success. Empty metric denominators are `null`; no unrelated metrics are combined into a single score.

### M4.5 completed

- [x] Add provider-neutral implementation-plan models with strict schema and dependency validation.
- [x] Add bounded plan preparation over existing repository context, including rejection of unobserved repository paths and one no-tools repair attempt for malformed provider output.
- [x] Bind explicitly supplied approved plans to `write_file` paths and record pending/completed/failed step state from actual tool results while preserving policy, approval, and checkpoint enforcement.
- [x] Preserve command exit, timeout, and truncation metadata and display actual command outcomes in planned CLI runs; denied commands are not reported as executed.
- [x] Classify command outcomes using typed execution evidence and preserve bounded stdout and stderr; nonzero-exit root cause remains unknown.
- [x] Surface conservative, explicitly uncertain diagnostic hints for recognized failure patterns without assigning change-related or baseline blame.
- [x] Compare separately approved command outcomes before and after a recorded write when arguments, working directory, and timeout match, while retaining explicit causal uncertainty.
- [x] Bound total and identical command dispatch attempts, stop further tool use when exceeded, and report potentially unresolved verification.
- [x] Display a deterministic planned-run report from write and command outcomes, with planned verification explicitly unconfirmed; omit unverified model completion prose in this workflow.
- [x] Match repository-derived verification suggestions to exact command attempts in planned-run reports, retaining latest status and timing relative to the last recorded write.
- [x] Allow one explicitly approved append-only plan revision in normal planned runs; preserve earlier steps and their execution states, and retain individual approval for correction and re-verification.
- [x] Expand the initial offline plan-reference metrics into a representative planning, execution, and verification quality suite.
- [x] Add an offline, versioned parser-boundary benchmark and expose its per-case acceptance and rejection counts via `forge evaluate-planning`.
- [x] Measure scripted planner requirement labels and actual verification selection against synthetic repositories, including incomplete, rejected, irrelevant, and missing cases; this is not a live-model quality score.
- [x] Include user task messages in planning input and reject unobserved path references, file-mismatched structured symbols, and unavailable research citation labels in plans.
- [x] Require each `observed` repository finding to include an exact excerpt from its declared repository path; this is deterministic provenance support, not a semantic entailment judgment.
- [x] Reject explicit free-text `function`/`class`/`method`/`symbol` claims in repository findings when they disagree with the validated structured symbol field; unconstrained natural-language semantic support remains out of scope.
- [x] Suggest bounded verification candidates for observed Python tests when a nearby `pyproject.toml` declares pytest, or an observed npm package declares a test script and lockfile. Candidates are not executed automatically.
- [x] Improve symbol coverage and detect unsupported free-text symbol claims; lexical path and citation checks cannot establish semantic claim support.
- [x] Bind repository-derived verification commands to their owning plan step and acceptance criterion, retain the actual latest command status through re-verification, and expose the binding in deterministic planned-run reports. Focused offline coverage passed: 56 tests (2026-12-12).
- [x] Complete a successful live planned implementation run with both Gemini and Ollama. Gemini completed an isolated planned implementation run on 2026-12-12: its accepted plan used exact `app.py` and `test_app.py` excerpts, it applied both approved writes, and focused pytest passed before and after the change. Ollama completed the same kind of isolated run on 2026-12-15 (record: `.forge/live-acceptance-ollama-2026-12-15.json`): Docker Ollama 0.40.22 on CPU (the container's CUDA discovery found no GPU with host driver 537.70), `qwen2.5-coder:7b`, `OLLAMA_TIMEOUT_SECONDS=300`. The plan validated without repair (83.9s): step-1 writes `app.py`, step-2 writes `test_app.py`, step-3 runs the repository-derived `pytest -- test_app.py`. Both writes were reviewed and approved, the bound check passed (2 tests, exit 0), all three steps completed, and the recovery limit was not reached (execution 67.6s). Earlier Ollama failures (filename-only excerpts, mixed criterion representations, unowned criteria, prose instead of tool calls, multi-call text responses, a 30s provider timeout) were addressed by: a per-request grounded output schema that restricts finding evidence to exact supplied source lines and steps to observed paths, symbols, and candidate IDs, with separate write and check step shapes; rejecting plans whose acceptance criteria are not owned by any step, with a concrete repair template; rendering exact verification argv in the approved plan; parsing whitespace-separated JSON tool calls; bounded reminders of remaining approved work; greedy decoding for Ollama structured output and approved-plan execution; keeping a step pending after a declined write; completing check-only steps when their bound checks pass after their dependencies; and not recording unexecuted, limit-blocked commands as verification results. `qwen2.5-coder:3b` now produces valid plans but still proposed an incorrect implementation (a doubled default `!`) in live attempts, so it is not recorded as passing. Review remains necessary: validation does not establish semantic correctness or requirement coverage.

  - Recheck (2026-12-15): Docker Ollama 0.40.22 on CPU, `qwen2.5-coder:7b`, `OLLAMA_TIMEOUT_SECONDS=300`; the plan validated without repair, both approved writes completed, and `pytest -- test_app.py` passed 2 tests. Record: `.forge/live-acceptance-ollama-2026-12-15-recheck.json`.

### Completed foundation

- [x] Separate Python backend and JavaScript frontend directories.
- [x] Keep the Typer CLI as a backend package entry point.
- [x] Add a FastAPI application with versioned health and provider-status routes.
- [x] Add a React + TypeScript + Vite dashboard that reads API health and provider status.
- [x] Add development CORS configuration and separate backend/frontend environment examples.
- [x] Ignore local environment files so credentials are not committed.
- [x] Add backend CLI/API tests and document setup, boundaries, and commands.
- [x] Define documented response models and consistent validation, HTTP, and server error responses.
- [x] Add request IDs, request-completion logging, and validated runtime/CORS settings.
- [x] Define a provider protocol and provider-neutral generation models.
- [x] Implement the Ollama adapter with bounded requests, timeouts, cancellation, and safe error mapping.
- [x] Implement Gemini and OpenRouter adapters through the shared provider interface.
- [x] Add bounded workspace discovery, text reads/search, and instruction loading.
- [x] Add preview-first file writes with explicit approval, stale-content checks, atomic replacement, and hash-only audit logs.
- [x] Expose workspace operations through `forge files`, `forge read`, `forge search`, and `forge write`.
- [x] Add controlled terminal execution with an executable allowlist, exact-command approval, bounded output, timeout/cancellation cleanup, and redacted audit logs.
- [x] Expose bounded Ollama generation through an API-key-protected API endpoint.
- [x] Add a stateless, authenticated, read-only workspace task endpoint.
- [x] Add real-time SSE streaming for agent tasks (`POST /api/v1/agent/tasks/stream`) with provider-level streaming across Ollama, Gemini, and OpenRouter.
- [x] Expand frontend automated unit and component test coverage for sessions, settings, streaming, and cancellation.
- [x] Improve frontend task onboarding with guided API-key setup, explicit chat creation, suggested starter tasks, and progressively disclosed model/context/streaming controls.
- [x] Replace text-based `<forge_tool_call>` with native structured tool calling (Forge M1).
- [x] Introduce provider-neutral models: ToolDefinition, ToolCall, ToolResult, AssistantMessage, ProviderResponse.
- [x] Extend provider protocol and implement native structured tool calling for Ollama, Gemini, and OpenRouter adapters.
- [x] Add ToolRegistry and ToolDispatcher with strict parameter schema validation (forbidding unexpected fields).
- [x] Add execution policies: plan (read-only, no mutations/commands), normal (approval required for writes and commands), autonomous (explicit permissions).
- [x] Enforce `--plan --agent` restrictions ensuring planning mode cannot mutate files or execute commands.
- [x] Complete provider consistency (Forge M2): Gemini streaming structured tool calling, Ollama and OpenRouter streaming tool calls, and safe malformed payload handling.
- [x] Provider contract test suite across all adapters.
- [x] Hierarchical execution policy configuration (global `~/.forge/config.json`, project `<workspace>/.forge/config.json`, `--allow-tool`, and strict read-only Plan mode).
- [x] Checkpoint recording and safe rollback (`CheckpointManager`, `forge rollback`), with conflict detection protecting user edits from overwrite.
- [x] Nested `FORGE.md` and `AGENTS.md` instruction discovery and token-budget-aware context selection.
- [x] Code symbol search (`search_symbols`, `forge symbols`) and `.gitignore`-aware workspace exploration.
- [x] Reliable end-to-end coding workflow: exploration, code search, change planning, user approval, file modifications, test/lint execution, diff inspection, and verified outcome reporting.
- [x] Repository intelligence scanner and inventory respecting `.gitignore`, exclusions, sensitive files, and symlink security (Forge M3).
- [x] AST-based Python symbol extraction and structural JS/TS/JSX/TSX parsing with parent-child relationships and import extraction.
- [x] Reference resolution distinguishing resolved symbols from textual/unresolved matches.
- [x] Dependency, framework, API route, database model, test suite, and module coupling analysis.
- [x] Persistent versioned SQLite index (`index.sqlite3`) with transactional incremental indexing and crash/interruption recovery.
- [x] Task-oriented context retrieval with explainable relevance scoring across symbols, paths, Git changes, and tests.
- [x] Token-budget-aware context builder with hard budget enforcement, conservative estimation, and context manifest reporting.
- [x] CLI commands: `forge index` (with `--status` and `--force`), `forge map`, `forge references`, `forge explain`, and `forge context`.
- [x] Agent context integration feeding grounded repository intelligence into autonomous and read-only execution loops.
- [x] Hardened checkpoint payloads with versioning and canonical SHA-256 integrity checksum verification.
- [x] Web research subsystem (`backend/src/forge/research/`) with provider-neutral models, queries, results, and reports (Forge M4).
- [x] Bounded HTTP retrieval (`SafeDocumentFetcher`) with SSRF defense (private, loopback, link-local, multicast, and reserved IPv4/IPv6 blocking), IP pinning to prevent DNS rebinding, redirect hop validation, size limits (2 MiB), and content type restrictions.
- [x] Technical content extraction (`HTMLDocumentationParser`, Markdown, JSON, plain text) excluding page chrome/ads/cookie notices and preserving code blocks, headings hierarchy, tables, and links.
- [x] Provider-neutral search abstraction (`SearchProvider`) with Brave Search, Tavily, SearXNG, Mock, and Unconfigured adapters.
- [x] SQLite research persistence (`research.sqlite3`) with schema migrations and transactional report recording.
- [x] Persistent document cache (`ResearchCache`) with TTL expiration, bounded document count, and size eviction.
- [x] Deterministic explainable ranking and deduplication across canonical URLs, normalized query parameters, and SHA-256 content hashes.
- [x] Evidence grounding and verifiable citation validation linking claims to exact excerpt offsets and section headings.
- [x] Research prompt-injection security isolating untrusted external content within `<untrusted_evidence>` boundaries and neutralizing instruction overrides.
- [x] Agent tool integration (`web_search`, `fetch_url`, `search_documentation`, `inspect_research`) registered as read-only tools operating across plan, normal, and autonomous execution policies.
- [x] Typer CLI research commands: `forge research <query>`, `forge research fetch <url>`, `forge research show <id>`, `forge research sources <id>`, and `forge research cache`.
- [x] Authenticated read-only HTTP API endpoints (`POST /api/v1/research`, `GET /api/v1/research/{id}`, `GET /api/v1/research/{id}/sources`).
- [x] Complete automated test suite with 100% mocked external network interactions and green M1-M3 regression suite.
- [x] Research security and reliability hardening (Forge M4.1):
  - [x] Bounded streaming HTTP retrieval with real-time byte count enforcement and early content-type rejection.
  - [x] Stream decompression safety enforcing size limits on actual delivered application bytes against compression bombs.
  - [x] Stream and socket cleanup guaranteed across success, failure, timeout, and cancellation.
  - [x] Comprehensive SSRF protection blocking private, loopback, link-local, multicast, and cloud metadata IPs (AWS, Azure, Alibaba).
  - [x] DNS pinning in SafeHTTPTransport via SafeNetworkBackend, eliminating the TOCTOU DNS rebinding window.
  - [x] Manual redirect validation with hop bounding (max 5), loop cycle detection, cross-origin sensitive header stripping, and Referer downgrade defense.
  - [x] Preservation of full TLS SNI and CA certificate verification; zero-keepalive connection pooling to prevent pooled reuse of unsafe destinations.
  - [x] Robust structural prompt-injection defenses: escaping raw angles and tags, defanging chat role markers (`<|im_start|>`, `[INST]`), tool call spoofing (`<forge_tool_call>`), and metadata sanitization.
  - [x] Traceable evidence excerpts with exact character slice offsets (`start_offset:end_offset`) preserved across truncation.
  - [x] Citation validation with offset verification; unverified keyword matches explicitly marked `is_verified=False`.
  - [x] Surface deprecation wording for manual review; automatic semantic conflict detection is not provided.
  - [x] Persistent cache hardening preventing storage of failed, errored, or empty retrievals.
  - [x] Automatic stripping of API keys and credentials from URLs prior to database and cache storage.
  - [x] Transactional database rollback preventing partial report persistence.
  - [x] Safe SQLite database recovery requiring `PRAGMA integrity_check` verification and protecting M3 repository index data.
- [x] Research networking and persistence follow-up (Forge M4.1.1).
- [x] M4.2 provider contract hardening: provider response validation/deduplication, Tavily Bearer authentication and recency mapping, configurable search timeout, and opt-in `forge research doctor --live` validation.
- [x] Citation provenance is persisted separately from claim-support status; excerpt matching does not mark a factual claim verified.
- [x] M4.2.2 deterministic version relevance labels, ranking signals, per-report persistence, and CLI source visibility. The implementation passed Windows and Ubuntu backend CI in [run 46285364972](https://github.com/Rufidatul726/forge/actions/runs/46285364972).
  - [x] M4.2.3 contextual version evidence classification: title, versioned URL paths, headings, and feature-local text are assessed without allowing unrelated version mentions to establish feature compatibility. Conflicting feature-context versions remain conservative (`unknown`), and existing report fields remain compatible.
  - [x] M4.2.4 distinguishes retrieved content from metadata-only results in ranking, citation validation, persistence, and CLI output. A local Tavily validation of `FastAPI dependency injection in version 0.115` produced partial report `226c513ac43c4a0e`: the blocked `src_4` remained metadata-only and produced no citation. Local backend tests passed (380 passed, 3 skipped); no CI run was recorded for this change.
  - [x] M4.2.5 end-to-end evidence-boundary audit: all document-evidence consumers now use one verified-content predicate (successful retrieval, non-empty extraction, content hash, and `content_verified` basis). Prompt/context assembly rejects metadata-only sources and invalid persisted excerpts; storage strips metadata-only text and evidence children on save and reload. Search metadata remains visible with its retrieval failure category, but is never supplied as document evidence. Regression coverage includes successful, HTTP 403, extraction-failure, mixed/partial, version-constrained, persistence/reload, historical-invalid, citation, and prompt-context paths. Claim support remains unverified: retrieval provenance does not establish that a generated answer is true.
  - [x] Use public HTTPX and httpcore transport interfaces, with explicit test-only injection.
  - [x] Exercise DNS pinning, HTTP Host, SNI, certificate rejection, and redirect validation with deterministic fixtures.
  - [x] Escape and bound source metadata in agent tool output, including misleading citation labels.
  - [x] Coordinate SQLite recovery and WAL/SHM quarantine with active Forge connections.
  - [x] Configure backend CI for Linux and Windows. See [Development](DEVELOPMENT.md) for test commands and platform limits.
  - [x] M4.3.1 deterministic offline research benchmark correction: 30 version-controlled cases with shared distractors, duplicate URL variants, successful/failed/mixed retrievals, graded relevance, metadata-only candidates, and version ambiguity. `forge research evaluate` keeps discovery, ranking, retrieval, evidence eligibility, version classification, and citation-boundary results separate. It does not change production ranking behavior.
  - [x] M4.3.2 adversarial benchmark review: expanded to 40 offline fixtures, added semantic competition and provenance-boundary adversarial cases, and made per-case diagnostics machine-inspectable. Production ranking behavior is unchanged; see `M4.3.2_BENCHMARK_REVIEW.md`.
  - [x] M4.3.3 live-evaluation reliability: observation-only is the safe default and model-assisted assessment requires `--judge`; reports distinguish raw provider results, query-limit selections, and URL/content-hash-deduplicated sources. Unavailable search-stage counts remain JSON `null`, never estimates derived from retained sources. Each count metric uses only successful searches that recorded its corresponding count, with a zero denominator and `null` value when no measurement exists. Expected domains and normalized source categories are observed explicitly, and model quotation/source validation rejects invalid provenance. Completion requires the focused regression suite, full backend suite, frontend test/lint/build, and both Windows and Ubuntu CI to pass; do not treat live comparisons or model assessments as deterministic quality scores.
    - Precision@K uses `min(K, returned results)` as its denominator; Recall@K, MRR, and graded nDCG return `null` when there are no positive relevance labels. Retrieval status is checked against the fixture expectation, while failed but relevant discovery results remain in ranking labels and cannot become document evidence. The canonical baseline contains only the evaluation itself; deltas are emitted only with an explicit `--baseline`.

### Not implemented yet

- [x] Autonomous agent execution loop with user-approved tool mutations.
- [x] Connect the CLI prompt runner to the read-only agent service and persistent sessions.
- [x] Add SQLite session persistence, listing, resume, and safe deletion.
- [x] Persist project change history after approved workspace writes are connected to sessions.
- [x] Frontend chat/session workflow, real-time streaming, and settings management.
- [x] Frontend automated tests and end-to-end component coverage.
- [x] Multi-instance distributed observability.
- [x] Optional OAuth/OIDC access-token authentication and scope/role authorization.

Ollama, Gemini, and OpenRouter adapters support model listing, non-streaming generation, and streaming token generation. `POST /api/v1/generate` exposes bounded generation behind `FORGE_API_KEY`; `POST /api/v1/agent/tasks` and `POST /api/v1/agent/tasks/stream` provide read-only repository task workflows with session persistence. `forge -p` runs the guarded read-only service locally and persists turns. `forge -p "..." --agent` enables a bounded CLI tool loop for reads, approved writes, and approved allowlisted commands; HTTP task endpoints remain read-only.

## Recommended implementation sequence

### 1. Stabilize contracts and runtime

- [x] Define typed API response models and consistent error responses.
- [x] Add health and provider-status tests that isolate environment settings.
- [x] Establish request logging, request IDs, and configuration validation.
- [x] Keep secrets server-side and require explicit production CORS configuration.

**Done:** API success and error schemas are documented in OpenAPI and tested; invalid production CORS configuration fails during settings validation.

### 2. Add model providers

- [x] Introduce a provider protocol and provider-neutral generation models.
- [x] Implement Ollama model discovery and non-streaming generation.
- [x] Add timeouts, cancellation, bounded response handling, and safe error mapping.
- [x] Keep provider credentials out of logs and browser payloads.
- [x] Expose generation through `POST /api/v1/generate` with bearer-key authentication.
- [x] Implement Gemini and OpenRouter adapters.

**Current result:** backend tests exercise Ollama, Gemini, and OpenRouter model discovery and generation through the shared interface using mock transports. The generation endpoint accepts bounded provider-neutral requests, requires `FORGE_API_KEY`, dispatches through the configured default provider, and maps upstream failures to the shared sanitized error contract. A user-facing chat/agent workflow remains follow-up work.

### 3. Build the guarded agent core

- [x] Add workspace context discovery and explicit workspace-root boundaries.
- [x] Implement bounded read/list/search tools.
- [x] Add diff-previewed writes requiring explicit approval, with stale-content detection and auditable results.
- [x] Connect CLI workspace operations to the shared workspace service.
- [x] Add subprocess execution controls, timeouts, cancellation, and audit results.
- [x] Connect authenticated API workflows to shared read-only agent services.

**Current result:** workspace reads/searches are bounded; file writes require an explicit approval callback and are previewed in the CLI. Sensitive paths, symlink write targets, traversal, oversized content, and stale proposals are rejected. `forge run` accepts a narrow executable allowlist and requires default-no confirmation of the resolved executable and exact arguments on every run. Commands are shell-free, workspace-cwd bounded, timeout-limited, output-capped, and inherit only an environment allowlist. The API supports authenticated, read-only tasks against an explicit server-configured root; writes, commands, sessions, streaming, and autonomous tool loops remain unavailable. Command approval is not an OS sandbox.

**Done when:** a bounded task can run against a test workspace, with denied actions remaining non-mutating and all changes inspectable.

### 4. Add sessions and persistence

- [x] Define a versioned SQLite schema under the workspace `.forge` directory.
- [x] Persist conversation turns, generation outcomes, and session metadata.
- [x] Support creating, listing, resuming, and safely deleting sessions through API and CLI.

**Current result:** session state survives process restarts in `<workspace>/.forge/sessions.sqlite3`. API and CLI use the same store; task resume restores saved turns and records successful assistant results. Approved CLI writes can use `forge write --session <id>` to append hash-only `workspace_write` outcomes. Project file mutations remain approval-gated and outside the HTTP API.

### 5. Connect the web workflow

- [x] Add chat/session endpoints after the backend execution contract.
- [x] Implement session selection, prompt submission, progress, cancellation, and error states.
- [x] Keep provider credentials and execution policy on the server.
- [x] Add frontend unit/component tests for success, failure, offline, cancellation, and streaming states.

**Current result:** the React dashboard routes users without an API key to local setup before they open the workspace, then provides explicit chat creation, suggested starter tasks, persistent chat turns, and progressively disclosed model, context-file, and streaming controls. It includes real-time SSE responses with typing indicators, cancellation, loading, offline, and API error states. The backend exposes `POST /api/v1/agent/tasks/stream` alongside the non-streaming task endpoint, with streaming support across Ollama, Gemini, and OpenRouter adapters.

**Done when:** a user can submit a task through the UI, follow execution in real time or non-streaming mode, inspect changes, and see an honest failure state.

### 6. Prepare a production release

- [x] Choose deployment topology (standalone local container or single-tenant container service with volume-mounted workspace).
- [x] Add user authentication/authorization (OAuth/OIDC access token verification, required scopes and roles) before exposing workspace or execution endpoints.
- [x] Configure production CORS and add liveness/readiness probes.
- [x] Add process-local rate limiting and production secret-management guidance.
- [x] Add CI for Python tests/build and frontend tests/lint/build.
- [x] Document container builds and release security boundaries.

**Current result:** authenticated generation, task, streaming task, and session routes support both server API-key and OIDC/OAuth access-token verification (via `AUTH_MODE=api_key`, `oidc`, or `api_key_or_oidc`) with scope and role enforcement, along with process-local sliding-window rate limiting. Production guidance recommends single-tenant containerized deployment with volume-mounted workspace root, deployment-managed secret injection, and a shared edge limiter for multi-instance deployments; distributed operational observability provides instance identity (`X-Instance-ID`), W3C traceparent and correlation header propagation (`X-Correlation-ID`, `X-Request-ID`), structured JSON logging (`LOG_FORMAT=json`), and Prometheus-compatible metrics scraping at `GET /api/v1/metrics`.

**Done when:** a reproducible release pipeline and deployment instructions exist, with security controls enabled by default.

## M4.4: Research-integrated coding workflow

The agent builds repository context before optional external research. For a task referencing FastAPI 0.115 documentation, Forge passes the detected package/version to the existing research service and includes eligible retrieved excerpts in a separate external section. `--research-details` prints report IDs, queries, included/excluded source IDs, citations, reuse status, and budget use; ordinary output remains concise. In normal policy, writes retain the existing preview and approval gate; explicit autonomous permissions follow the existing autonomous policy.

External documentation is optional. If retrieval fails, Forge continues with repository context and records that documentation was unavailable. A source title, snippet, or metadata record is never document evidence. Version mismatch or conflict signals are reported as uncertainty. Default tests use mocked providers and fetchers; the model can still generate unsupported text, so outputs require review.

Research citations are qualified by report ID to prevent collisions across searches. Only displayed, provenance-validated excerpts can be cited; absent or invalid labels cause the final research-grounded answer to be withheld. The implementation does not perform semantic claim verification, and a valid citation must not be interpreted as proof of compatibility or authority. When a task lacks enough detail to choose an implementation, the agent is instructed to request clarification.

The agent now makes one bounded, no-tools attempt to repair an answer with missing or invalid labels, then withholds it if validation still fails. A short clarification question is allowed without a citation. Tool-step and research-call exhaustion are reported separately. These checks do not determine whether a citation actually entails a claim, and model-generated wording still requires review.

### M4.4.1 evidence recovery

Status: complete as of the successful 2026-12-12 live acceptance recorded below.

The initial documentation query removes coding-workflow wording while retaining the package, version, and technical identifiers (for example `Annotated`, `Depends`, and dependency injection). Repository-only documentation edits remain offline. Evidence extraction retains its verified-content gate and exact-offset citation validation; for line-normalized retrieved documents it can recover a bounded exact-text window when blank-line paragraph matching finds no candidate. Search snippets and metadata are still never evidence. Research diagnostics distinguish duplicate-query reuse (no call consumed), quota denial, retrieval failure, unavailable official evidence, and agent step exhaustion. Agent prompts require repository paths, observed patterns, assumptions, exact citation labels for external claims, and concrete verification commands where available.

### M4.4.1.1 cached-evidence recovery and tool-budget efficiency

A cached report is reusable as evidence only when it contributes at least one provenance-validated citation that fits the normal agent evidence budget. A report with no eligible excerpt triggers a recovery pass for the exact query unless a recent matching report already records an attempt; that report can be reused as an incomplete result, with no evidence. `--research-details` exposes the decision through `cache_decision`, `recovery_attempted`, and `recovery_reason`. Recovery continues to use the bounded document cache where appropriate.

The observed `no_valid_excerpt` report contained only `Skip to content` (15 characters) for the official page, an incomplete cached extraction. A fresh secure fetch on 2026-12-09 extracted 12,432 characters and produced exact-offset excerpts. Recovery refreshes at most one verified source shorter than 200 characters and records the attempt in a successfully returned report to avoid another refresh on every invocation within its TTL. If search raises before a report is returned, that attempt is not marked and may recur. The previous extraction failure's precise parser cause has not been reproduced; it may reflect an older parser or response. Metadata and search snippets remain excluded.

The autonomous loop directs the model to use supplied context first and reuses an identical read-only repository inspection result during a task. A repeated-only tool turn triggers a no-tools synthesis rather than continuing the loop; a write or command clears cached inspection results. Writes, commands, and research are never memoized. The fixed tool-step limit remains in place.

Gemini tool declarations omit unsupported `additionalProperties` fields while the dispatcher still strictly validates arguments. Gemini thought signatures are preserved across function-call turns. A version in a feature-introduction or minimum-version sentence is not treated as the version of the whole documentation page; unversioned evidence remains insufficient to establish requested-version compatibility.

Live acceptance (PowerShell; requires an already configured provider):

```powershell
$env:SEARCH_PROVIDER = "tavily"
uv run --project backend forge research doctor --live
uv run --project backend forge --model gemini --agent --plan --research-details -p "Use FastAPI 0.115 documentation to review dependency injection in this repository. Inspect backend/src/forge/api/routes/health.py and backend/tests/test_api.py, cite retrieved evidence, explicitly state if version compatibility is unverified, and give concrete pytest verification commands using existing files."
```

Configure Tavily and Gemini first. To use SearXNG instead, configure `SEARXNG_URL` and set `SEARCH_PROVIDER` to `searxng`. The result must show a fresh or recovered report, a report-qualified citation from `fastapi.tiangolo.com`, nonzero `context_tokens`, inspected paths, and a concrete verification plan. Inspect generated claims and test names against their actual sources. If provider or website retrieval fails, report its actual failure; do not replace it with metadata.

Live observation, 2026-12-09: Gemini Flash-Lite completed a tool-call round trip. Report `0c8689a356a440ab` included official FastAPI evidence with 343 context tokens, a citation in the answer, and no tool-step exhaustion. The answer explicitly noted version uncertainty and named existing health tests, but also asserted an unsupported version-specific recommendation. An earlier answer invented a test path. These runs therefore do not satisfy the full live acceptance criteria; citation provenance and a prompted uncertainty check do not establish semantic support. Windows backend tests passed locally; Windows and Ubuntu CI have not been verified for these changes.

### M4.4.1.2 evidence-grounded answer reliability

The final-answer guard now rejects an affirmative requested-version compatibility statement when the eligible evidence is not `version_specific`, even if the answer has a valid provenance citation and also contains an uncertainty disclaimer. It records `version_compatibility_uncertain`; this is a conservative boundary check, not semantic entailment verification. It also rejects repository paths in a final implementation or verification recommendation unless they were present in the supplied context manifest or a successful tool result, recording `repository_inspection_incomplete`. Repository analysis remains available when external evidence is unavailable.

The Gemini adapter now rejects malformed function-call names or non-object arguments rather than silently converting them to `{}`. The original dispatcher remains the authority for registered-tool lookup, strict argument-schema validation, policy checks, and execution. Non-streaming multiple calls, function-response/thought-signature round trips, streaming structured calls, provider failures, timeout/cancellation, and malformed response paths are covered with mock-transport tests. Streaming SSE framing is parsed by HTTPX line iteration; a live provider run is still required before claiming operational reliability for a specific Gemini model.

Audit findings and regression coverage:

| Finding | Root cause and minimal fix | Regression coverage |
| --- | --- | --- |
| Valid citation accompanied an unsupported FastAPI 0.115 recommendation | Provenance-label validation did not block affirmative compatibility language when only feature-relevant/unversioned evidence existed. Add per-citation relevance metadata and deterministic compatibility guard. | `test_unversioned_evidence_cannot_support_an_affirmative_version_claim` |
| Answer could invent a pytest target | Prompt instruction alone did not constrain final prose to inspected paths. Compare path-like final-answer references against context/tool observations. | `test_unobserved_repository_path_is_not_accepted_as_a_test_target` |
| Malformed Gemini tool arguments became an empty object | Provider parser normalized invalid `args`, obscuring a provider integration failure. Reject malformed calls before the dispatcher; retain dispatcher validation for valid provider payloads. | `test_gemini_rejects_malformed_function_call_arguments` |

Automated result for this change: `uv run --project backend --extra dev pytest backend/tests/test_agent_research_workflow_m44.py backend/tests/test_providers.py` passed (61 tests) on Windows. This is separate from the 2026-12-09 live observation above; no new live network evaluation or Ubuntu CI run was performed in this change. Deterministic validation does not establish whether an otherwise valid excerpt semantically supports a general claim, and a model can still require human review for that boundary.

### M4.4.1.3 final-answer validation hardening and live acceptance

Repository-path provenance is now structured rather than inferred from arbitrary tool prose. Successful `read_file`, `list_files`, `search_text`, `search_symbols`, and approved `write_file` results carry their workspace paths as metadata through the dispatcher and agent outcome. The final guard normalizes slash direction and `./` prefixes, accepts root and nested inspected paths, and does not allow a similarly named path to stand in for an observed absolute path. It removes HTTP(S) URLs before examining final-answer path references, so documentation links and external citations are not misclassified as repository targets. This remains a narrow deterministic guard: it can establish that a path was supplied by repository context or a successful repository tool, not that an answer's reasoning about that file is correct.

Citation labels and exact offsets establish only excerpt provenance. The version guard withholds affirmative requested-version compatibility claims when eligible evidence is unversioned or merely feature-relevant. It cannot prove that a version-specific excerpt semantically entails a generated claim. Repository-only answers remain valid when research fails; the final answer must state the external-evidence limitation rather than discard valid local analysis.

Focused mocked coverage includes root and nested paths, Windows separators, absolute-path non-aliasing, external-link/prose false positives, invented paths, provenance-versus-semantic boundaries, unversioned version claims, research failure, and Gemini non-streaming/streaming error paths. Network tests remain mocked. Live Gemini/Tavily acceptance is recorded separately because it depends on configured providers and nondeterministic external retrieval; do not claim semantic verification from a successful live run.

Live observation, 2026-12-09 (Windows): Tavily `research doctor --live` succeeded with one normalized result. Gemini listed models successfully. Direct bounded Gemini calls using `gemini-3.1-flash-lite` completed a non-streaming function call, two function calls in one response, a function-response follow-up turn, and a streaming function call; one returned thought signature was preserved through the follow-up request. Only call counts, names, signature presence, and content lengths were recorded. The full FastAPI 0.115 agent prompt was rejected by Gemini on that attempt without a sensitive provider payload being logged. A second read-only agent run completed but researched an irrelevant query, recovered partial non-official evidence (report `0ff072388f804f97`), made no repository inspection call, and was correctly withheld by the repository-path guard. Therefore full research-integrated live acceptance is not complete: no successful fresh official FastAPI report, citation-bearing final answer, or independently verified proposed test command was obtained. Malformed provider responses and timeout/error handling remain mock-transport coverage; they were not induced against the live provider.

### M4.4.1.4 live research-to-coding follow-up

Repository path components no longer trigger external research by themselves, and workflow wording is removed from documentation searches. Partial reports also mark requested-version compatibility uncertain when no included source is version-specific. A final answer rejected for paths or version claims receives the existing bounded repair attempt; withheld answers no longer report citations as used.

Live Windows observation, 2026-12-09: the earlier Gemini rejection did not reproduce, so its cause remains unknown. Tavily produced new report `d02c037e0c724408`; eligible official FastAPI excerpts reached Gemini, and the final answer used citation `d02c037e0c724408:08aef7ff` and explicitly qualified FastAPI 0.115 compatibility as unverified. The proposed `backend/tests/test_api.py::test_readiness_endpoint_requires_workspace_and_api_key` exists, and the cited route contains `Depends(get_settings)`. The CLI output does not expose which paths were read versus included in context, so the actual inspection sequence and avoidance of repeated calls were not independently established. This run created a fresh report, but document-level cache reuse was not independently excluded. Exact citation offsets are checked during evidence preparation; citation provenance does not verify semantic entailment. Full live acceptance remains open pending inspection-trace and freshness verification.

## Change checklist

### M4.4 inspection and freshness diagnostics follow-up

`--research-details` now displays context-manifest paths separately from ordered tool outcomes, including observed paths and whether an identical inspection was reused. Research reports persist each source's retrieval origin (network, document cache, or unknown) and retrieval timestamp in SQLite, so reloads preserve live provenance. Rows from before the migration remain `unknown`; Forge never infers provenance from report creation time. `--acceptance-record <path>` writes a repeatable JSON artifact containing task/query/provider/model information, report IDs, inspection trace, cache decisions, citations, final answer, and pending manual claim/path checks. Paths and timestamps do not establish semantic correctness or page currency.

Live Windows observation, 2026-12-11: acceptance records were written for the FastAPI dependency-injection task using OpenRouter (`recursive/flint-v1.1:free`) and Gemini (`gemini-3.1-flash-lite`). The records preserved historical `unknown` provenance alongside new `network` and `cache` observations. Both runs recorded their actual inspection traces. Neither qualifies as a passed full acceptance: the OpenRouter run exhausted its tool budget and withheld unsupported path claims, while Gemini withheld an affirmative answer because the available documentation was not version-specific and no final citations were used. Manual claim and path review remains pending in each artifact.

Follow-up live Windows observation, 2026-12-11: the repair prompt now supplies the exact observed-path allowlist and rejected paths. Gemini produced a citation-bearing answer in `live-acceptance-gemini-fixed-2026-12-11.json`, inspected `backend/src/forge/api/routes/health.py` and `backend/tests/test_api.py`, and explicitly retained FastAPI 0.115 compatibility as unverified. Manual repository verification confirmed `Depends(get_settings)` in the route and the three proposed `test_api.py` pytest node IDs; all three passed. This validates the bounded citation/path workflow and acceptance record, not semantic version compatibility of unversioned documentation.

### M4.4.1.5 live-acceptance completion fix

Status: complete. The 2026-12-11 artifact `live-acceptance-gemini-retry-2026-12-11.json` is explicitly not a pass: it reused report `9e2f4a046d684718`, whose historical source origins are correctly `unknown`; it recorded successful reads of `backend/src/forge/api/routes/health.py` and `backend/tests/test_api.py`, but the answer was withheld after it described a context-only path as inspected. The withheld answer also caused the previous diagnostic to discard valid citation labels, so it cannot satisfy the citation criterion. The localized Spanish, German, Ukrainian, and French FastAPI mirrors in that record were one translated documentation family, not independent corroboration.

The follow-up distinguishes `context_paths`, `inspected_paths`, and `context_only_paths` in final diagnostics and acceptance records. A context-only path remains usable as supplied repository context, but cannot be called tool-inspected. Valid labels remain in `used_citations` even when a separate path or version guard rejects the answer; unrecognized labels are recorded in `rejected_citations` with a non-provenance reason. Citation provenance still does not establish semantic entailment.

When every explicitly requested repository path has successful tool provenance, the autonomous loop reserves the next provider turn for no-tools synthesis (`tool_steps_used`, `tool_steps_budget`, and `synthesis_reserved` explain consumption). It retains the hard step-limit diagnostic for genuinely incomplete work. Identical read-only calls remain memoized. FastAPI translated paths are deduplicated to one official-page family; sources from other domains remain available as independent corroboration.

For a fresh acceptance attempt, use the backward-compatible `--fresh-research` option. It bypasses eligible saved-report reuse and initializes document retrieval with cache refresh; it does not weaken network, TLS, SSRF, extraction, citation, approval, or version-evidence checks:

```powershell
$env:SEARCH_PROVIDER = "tavily"
uv run --project backend forge --model gemini --agent --plan --fresh-research --research-details --acceptance-record .forge/live-acceptance-gemini-m4415-2026-12-11.json -p "Use FastAPI 0.115 documentation to review dependency injection in this repository. Inspect backend/src/forge/api/routes/health.py and backend/tests/test_api.py, cite retrieved evidence, explicitly state if version compatibility is unverified, and give concrete pytest verification commands using existing files."
```

Accept only an artifact that shows an official FastAPI source, non-`unknown` fresh retrieval origin (or accurately labelled cache reuse when freshness was not requested), both requested paths under `inspected_paths`, no context-only inspection claim, nonempty `used_citations`, explicit version uncertainty, concrete existing-file test commands, and either normal synthesis or an explained bounded stop. Do not mark M4.4.1 complete merely because automated tests pass.

Live Windows observation, 2026-12-10: Tavily's live doctor returned one normalized result. The documented Gemini agent prompt was rejected by the model provider before completion, so no inspection trace or citation-bearing answer was obtained and full live acceptance remains open. No provider response body was exposed. Automated tests use mocked network access.

Follow-up on the same date: another attempt returned HTTP 503 from Gemini. The CLI now displays the upstream status when available without exposing the response body, and Gemini streaming retains its HTTP status in the provider error. This establishes the response for that attempt only; the cause of earlier failures remains unknown.

Successful live acceptance, 2026-12-12 (Windows): `live-acceptance-gemini-2026-12-12.json` records a fresh Gemini (`gemini-3.1-flash-lite`) run with report `32fec25af79e40cb`. Both requested repository paths were tool-inspected, two official FastAPI sources were retrieved from the network, and the final answer used three citation labels while explicitly leaving FastAPI 0.115 compatibility unverified. The proposed command, run locally as `uv run --project backend --extra dev pytest backend/tests/test_api.py`, passed: **43 passed in 8.34s** (Python 3.12.0, pytest 9.2.0). This closes M4.4.1's live acceptance; it does not turn the unversioned documentation into proof of FastAPI 0.115 compatibility or make citation provenance alone proof of semantic entailment.

For each implementation step:

### M5 Stage 2 coding evaluation

Status: implemented. The offline `forge evaluate-coding` reference-fixture runner materializes regular files in a temporary repository and validates candidate paths. Dataset-defined commands have a timeout and truncated reported output, a narrow environment, and explicit `passed`, `failed`, `timed_out`, or `start_failed` outcomes. Output is currently buffered before truncation, so memory consumption is not bounded. This remains fixture validation, not a provider score. Live provider-backed evaluation, durable checkpoint/resume, and report comparison are also implemented. See [M5 evaluation](M5_EVALUATION.md) for the live-evaluation gate, report provenance, the recorded provider evidence and its limitations, and the M5.2.1 recovery drill.

`TaskOutcome` evaluates final repository state: missing/incorrect expected files, deleted files, forbidden changes, and unexpected changes remain visible. Empty expected-file sets require the fixture's explicit no-change/clarification rule. Coverage is `executed_required_commands / defined_required_commands`; planning precision is matching planned paths / planned paths and recall is matching planned paths / expected paths. Empty denominators are `null`. Recovery is `not_attempted`, `successful`, `unsuccessful`, or `unknown`; it is successful only if an earlier attempt failed and the final repository passes every required outcome check.

`CodingAttemptRecord` (`m5-attempt-1`) is the provider-neutral serializable boundary for a completed planned run. Capture requires an active `isolated_coding_fixture` created for the same task and workspace. Binary file contents and symlink targets are represented by hashes; links are not followed. Execution commands are bound to task-scoped acceptance/regression IDs when they exactly match the current fixture definitions; unmatched commands are retained without a binding. This bridge still uses argv matching at capture, so richer environments need explicit IDs carried through execution. Evaluation uses IDs without rerunning commands. An opt-in fixture observer records state digests before and after each dispatched command; these do not establish verification because transient or concurrent changes may be missed. Agent-recorded checks do not independently verify the final state. Coverage counts started required commands; attempted, started, and completed counts are separate. Unknown recovery is excluded from the recovery success denominator. The live evaluation CLI is implemented, with the recovery and comparison limitations described in [M5 evaluation](M5_EVALUATION.md).

Independent final-state verification is available through `verify_attempt_in_container`: it creates a temporary image from the captured regular-text snapshot and runs each trusted task command in a fresh read-only, network-disabled, non-root container with CPU, memory, PID, capability and no-new-privileges limits. It records the inspected image digest and makes container/image cleanup errors visible; unavailable or cleanup-compromised verification fails closed. It requires a trusted local image and Docker, rejects base images with declared volumes, and does not alter the original workspace. The daemon, host kernel and base image remain trusted. These independent results do not replace the actual agent command record. Live execution and provider comparison are implemented; their measured results and limitations are in [M5 evaluation](M5_EVALUATION.md).

1. Update this document and [Architecture](ARCHITECTURE.md) if component boundaries or API contracts change.
2. Keep API and service behavior covered by focused automated tests.
3. Keep secrets out of source, logs, browser bundles, and test output.
4. Run backend tests/build and frontend lint/build for affected applications.
5. Update [README](../README.md) and [Development](DEVELOPMENT.md) when setup or user-visible behavior changes.
