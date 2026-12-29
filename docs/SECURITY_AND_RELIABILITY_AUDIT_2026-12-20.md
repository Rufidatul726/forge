# Forge Security and Reliability Audit

Audit date: 2026-12-20  
Scope: Backend API, session and research persistence, workspace access, providers, frontend, containers, configuration, tests, and dependency posture.

## Executive Summary

Forge is a security-conscious early-stage coding-agent project with strong automated coverage and several effective boundary controls. No confirmed critical or high-severity vulnerability was identified in this audit.

The primary production risks are correctness and availability issues around concurrent streaming session work, SQLite lifecycle handling, and rate limiting in multi-process deployments. The authentication, owner isolation, workspace-path protection, SSRF controls, parameterized database access, and frontend output rendering were inspected and appeared sound within the audited paths.

### Verification Completed

| Check | Result |
|---|---|
| Backend test suite | 979 passed, 22 skipped |
| Backend Ruff lint | Passed |
| Frontend test suite | 12 passed |
| Frontend Oxlint | Passed |
| Production frontend dependency audit | No vulnerabilities reported |

The frontend production build was not run because it would create generated artifacts, which was outside the original audit-only scope.

## Architecture Reviewed

- FastAPI backend with bearer API-key and optional OIDC authentication.
- React and Vite frontend using authenticated REST and Server-Sent Events endpoints.
- SQLite-backed session and research stores under the workspace `.forge` directory.
- Workspace scanner and guarded file operations.
- Model providers for Ollama, Gemini, and OpenRouter.
- Bounded web research and document retrieval with SSRF safeguards.
- Dockerfiles for backend and frontend, plus an Ollama compose service.

## Findings

### F-01 Streaming Context Can Be Stale for a Concurrent Session Request

**Severity:** Medium  
**Category:** Correctness and concurrency  
**Confidence:** Confirmed  
**Location:** `backend/src/forge/api/routes/agent.py:213, 224`

The streaming endpoint prepares repository and research context before it acquires the per-session lock. It later acquires the lock and reloads session history, so the provider receives current conversation messages while the generated system context can have been selected from stale history.

**Realistic scenario:** Two requests arrive for the same session. The first introduces a symbol or relevant file and completes. The second was already preparing context, then waits on the session lock. When it proceeds, it sees the first turn conversationally but does not retrieve repository context using that newly available history.

**Impact:** The answer may be grounded in incomplete or irrelevant repository material. This does not bypass authorization, but it weakens answer correctness and the stated context-selection behavior.

**Recommended fix:** Acquire the session lock before loading history and preparing context. Build `PreparedContext` from the exact locked task object supplied to `service.stream`.

**Required regression test:** Submit concurrent streaming requests where the first turn introduces a unique symbol and verify that the second request's system context includes the relevant file.

**Status (2026-12-29):** Resolved. Context is prepared under the session lock (commit `6d3a1a0`), and the streaming route no longer reads session history before the lock; it only checks ownership there. Covered by the F-01 tests in `backend/tests/test_stream_parity_and_session_lock.py`. The locking order is documented in `docs/ARCHITECTURE.md` under the streaming endpoint.

### F-02 Rate Limits Do Not Survive Multiple Workers or Instances

**Severity:** Medium  
**Category:** Security, availability, and cost control  
**Confidence:** Confirmed  
**Location:** `backend/src/forge/api/main.py:49, 113`; `backend/src/forge/api/rate_limit.py:45`

The limiter is process-local. Each worker or application instance maintains independent counters, so a client can obtain the configured quota from each worker or replica.

**Realistic scenario:** A horizontally scaled deployment has four workers. A client sends requests through the load balancer and can consume approximately four times the configured generation and research quota per window.

**Impact:** Provider costs and worker saturation can grow beyond the configured limit. This is not an authentication bypass; it is a deployment-boundary weakness.

**Recommended fix:** Enforce shared rate limits at an API gateway or through a distributed store such as Redis. Add a separate concurrency cap for provider generation and SSE connections.

**Required regression test:** Exercise separate app instances backed by one shared limiter and verify that the aggregate request count is capped.

**Status (2026-12-29):** Resolved for deployments that opt in. `RATE_LIMIT_BACKEND=redis` shares one sliding-window quota across workers and instances, and fails closed when Redis is unreachable. `MAX_CONCURRENT_GENERATIONS` and `MAX_CONCURRENT_STREAMS` add per-process concurrency caps. The default stays `memory`, which is still per process. Covered by `backend/tests/test_shared_rate_limit_and_concurrency.py`; its real-Redis tests run when `FORGE_REDIS_TEST_URL` is set.

### F-03 Session Store Initialization Repeats Schema Writes on Request Paths

**Severity:** Medium  
**Category:** Reliability and database concurrency  
**Confidence:** Confirmed
**Location:** `backend/src/forge/sessions/store.py:68, 163, 200`

Every `SessionStore` construction initializes schema and performs an `IMMEDIATE` migration transaction. API dependencies and session task handling create stores repeatedly. SQLite permits one writer at a time, and the session store uses SQLite's default short connection timeout.

**Realistic scenario:** Concurrent requests for different sessions, or multiple processes sharing the same workspace, each construct stores and contend on schema-write work.

**Impact:** Elevated concurrent traffic can encounter avoidable `database is locked` errors and return server failures.

**Recommended fix:** Perform schema initialization once at controlled application startup under an interprocess lock. Keep request-time construction limited to data operations. If SQLite remains the production store, configure an explicit busy timeout and evaluate WAL mode.

**Required regression test:** Construct and use session stores concurrently from multiple threads or processes, asserting that ordinary session calls do not fail due to locks.

**Status (2026-12-29):** Resolved. The explicit 30-second busy timeout and read-only readiness check came in commit `6d3a1a0`. Now the API initializes the schema at startup, and a store constructed after initialization opens no connection. Migration is one `BEGIN IMMEDIATE` transaction that is safe across processes, and the database uses WAL. Covered by `backend/tests/test_session_store_concurrency.py`, which runs 16 threads and 6 processes against a fresh database and 6 processes migrating a legacy one.

### F-04 Conversation Turns and Generation Outcome Are Not Atomic

**Severity:** Medium  
**Category:** Data integrity  
**Confidence:** Confirmed  
**Location:** `backend/src/forge/api/routes/agent.py:97, 110-111`; `backend/src/forge/sessions/store.py:128, 140`

An exchange first persists user and assistant turns, then persists its generation outcome through a separate store method and transaction.

**Realistic scenario:** The process stops, SQLite is unavailable, or an error occurs after turns commit but before outcome insertion.

**Impact:** The displayed conversation remains usable, but audit and diagnostic records become incomplete or contradictory.

**Recommended fix:** Add a single `append_exchange` method that validates ownership, inserts all turns and the outcome, and updates the timestamp in one transaction.

**Required regression test:** Cause outcome insertion to fail and verify that no turns or timestamp update are committed.

**Status (2026-12-29):** Resolved. The API route moved to `append_exchange` in commit `6d3a1a0`. `append_exchange` now also accepts additional outcomes, and the CLI uses it, so the CLI saves each exchange in one transaction instead of up to seven. Covered by `backend/tests/test_session_exchange_atomicity.py`, where a SQLite trigger makes an outcome insert fail inside the transaction.

### F-05 Continuous Integration Is Not Checked In

**Severity:** Low  
**Category:** Production readiness and QA  
**Confidence:** Confirmed  
**Location:** Repository root; no CI workflow was found

The project has effective local test and lint commands but no repository-managed workflow was present to run them on merges or pull requests.

**Impact:** Passing local quality checks can be skipped, allowing avoidable regressions.

**Recommended fix:** Add CI for backend pytest and Ruff, frontend test/lint/build, lockfile integrity, and dependency advisory checks.

**Required regression test:** Require the CI workflow as a branch-protection status check.

**Status (2026-12-29):** Workflow resolved; branch protection pending a repository admin. `.github/workflows/ci.yml` had been in the repository since commit `7aeefc1` and already ran backend ruff, pytest and build, frontend tests, lint and build, and Docker integration, with lockfile checks through `uv sync --locked` and `npm ci`. Two jobs were added: a weekly-scheduled dependency-audit job (`pip-audit` and `npm audit`) and a Redis integration job. The backend job now installs the `redis` extra, which fixes a CI failure introduced with F-02. `main` has no branch protection yet; `docs/DEVELOPMENT.md` lists the checks to require.

## Security Controls Verified

- Authenticated generation, task, session, and research routes.
- Constant-time API key comparison.
- OIDC validation of signing key, issuer, audience, expiry, scopes, and roles.
- Owner isolation for sessions and research reports.
- Parameterized SQLite queries in reviewed stores.
- Sensitive-path, traversal, and symlink-escape protections for workspace access.
- SSRF-aware URL validation, DNS/IP checks, redirect validation, and bounded response retrieval.
- Strict CORS-origin validation without wildcards.
- React text rendering without dangerous HTML injection.
- Non-root backend container and digest-pinned container images.

## Important Missing Coverage

1. Concurrent streaming requests whose previous turns materially change context retrieval.
2. Multi-process SQLite contention and recovery behavior.
3. Atomic exchange persistence failure handling.
4. Shared rate limiting across workers and replicas.
5. Browser-level end-to-end tests against a live FastAPI server.
6. Frontend production build and TypeScript compilation in CI.

## Production Readiness Assessment

The project is suitable for controlled local or single-process use after configuration. It should not be treated as horizontally scalable production infrastructure until F-02 and F-03 are resolved. F-01 and F-04 should be corrected before relying on persisted sessions as a complete audit trail.

## Prioritized Action Plan

1. Prepare streaming context only after acquiring the session lock.
2. Move SQLite schema setup out of request paths and harden concurrent database access.
3. Persist a complete session exchange in one transaction.
4. Add distributed rate limits and provider/SSE concurrency controls for multi-worker deployment.
5. Add a CI workflow enforcing the checks that already pass locally.
