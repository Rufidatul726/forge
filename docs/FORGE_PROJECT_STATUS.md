# Forge --- Current Project Status

**Last updated:** 2026-12-21\
**Repository:** https://github.com/Rufidatul726/forge\
**Branch:** `main`\
**Local workspace:** `E:\Codes\coding-helper\forge`

## Current milestone

**M5.5 --- Planning-only evaluation: harness complete, experiment in progress**

M5 has a deterministic coding benchmark, live provider-backed evaluation
through the planned-agent workflow, and independent read-only Docker
verification of final snapshots. Matched-budget evaluations of
`qwen2.5-coder:7b` (best 4/9) and `granite4.1:3b-q4_0` (0–2/9) are recorded
with full provenance in `docs/M5_EVALUATION.md`. Coding quality itself remains
modest; improving it is future work.

M5 coding quality and reliability are complete, with the M5.5 planning
evaluation now measuring structured versus unconstrained Gemini planning.
The Gemini experiment remains quota-limited and resumable.

## Latest verified repository state

-   **Commit:** `1e30b7403bc5d604ec137092ff16704d763b88e1` (`1e30b74`)
-   **Local worktree:** modified by the interactive-planner token-budget fix
-   **Backend:** 1030 passed, 22 skipped (`uv run --project backend pytest backend/tests -q`, 2026-12-21; offline)
-   **Backend lint:** affected-file Ruff check passed
-   **Frontend:** 12 tests passed; lint and production build passed

These results verify the user's current local Windows working tree, not
every live third-party integration or a new CI run.

The backend verification above makes no live-provider request. Gemini runs
remain deliberately deferred until provider quota is available.

## Live provider validation

User ran:

``` powershell
$env:SEARCH_PROVIDER = "tavily"
uv run --project backend forge research doctor --live
```

Result: Tavily configured and selected; live test succeeded and returned
1 normalized result.

Brave and SearXNG were not configured. Do not require paid provider
subscriptions. Self-hosted SearXNG is an optional free alternative, not
yet live-verified in this project.

## Active issue: Stack Overflow retrieval

The user ran twice:

``` powershell
uv run --project backend forge research "FastAPI dependency injection in version 0.115"
```

Both runs returned four successful sources and one failed Stack Overflow
retrieval, resulting in `partial` status.

Research IDs: - `b4cdc6eff2ed4ddd` - `a74e00c5b1784dc9`

The CLI displayed a generic `Document retrieval failed.` warning. The
warning's search-result rank may not match the final ranked source ID.

Repository inspection found that `backend/src/forge/research/service.py`
catches all exceptions and replaces them with a generic warning. The
underlying failure has not yet been identified.

### Next diagnostic actions

Run:

``` powershell
uv run --project backend forge research sources a74e00c5b1784dc9
```

Copy the Stack Overflow URL, then run:

``` powershell
uv run --project backend forge research fetch "PASTE_URL_HERE"
```

Use the exact output to identify the failure category. Do not assume
Stack Overflow blocking or a Forge bug until this is checked.

### Potential follow-up: M4.2.1

If the diagnostic confirms that observability is insufficient, make a
small fix: - Preserve safe, specific retrieval error categories. - Keep
secrets, sensitive headers, private addresses, and internal network
details out of user-visible output. - Make warning identifiers
consistent with displayed source IDs/ranks. - Add regression tests. - Do
not weaken SSRF protections or change providers without evidence.

## Milestone summary

  -----------------------------------------------------------------------
  Milestone                           Status
  ----------------------------------- -----------------------------------
  M1 --- Native structured tool       Complete
  calling                             

  M2 --- Reliable coding workflow and Complete
  checkpoints                         

  M3 --- Repository intelligence and  Complete for milestone; known
  context engineering                 limitations documented

  M4.1 / M4.1.1 --- Research security Complete for milestone
  and reliability                     

  M4.2 --- Provider integration and   CI complete; Tavily live test
  research quality                    passed; one retrieval issue remains

  M5 --- End-to-end coding quality     Evaluation gate met; measured
                                       quality modest (docs/M5_EVALUATION.md)
  and reliability

  M6 --- Execution isolation and      Not started
  release readiness                   
  -----------------------------------------------------------------------

## Current next action

The Stack Overflow retrieval investigation above is retained as historical
handoff context. It was superseded by the completed M4.2–M4.4 reliability and
evidence-boundary work recorded in `IMPLEMENTATION.md`; it is not an open
implementation task.

Resume the three incomplete M5.5 Gemini runs only when configured provider
quota is available:

- `m55-gemini31lite`: 59/224 samples answered
- `m55-gemini35lite`: 40/224 samples answered
- `m55-gemini35flash`: 9/224 samples answered

Use the documented `--resume` commands and `--max-requests 40` budget. Do not
mix incomplete rounds into a reported comparison. The current local change
raises `--planned` interactive planning to 8192 output tokens; it has focused
and full backend regression coverage.

M6 (execution isolation and release readiness) has no accepted design or
scope in this repository yet. Define that scope before implementing it; the
current command controls are deliberately documented as policy enforcement,
not an OS security sandbox.

## Engineering constraints

-   Python modular monolith; provider-neutral core.
-   Custom agent loop; no LangChain.
-   SQLite for local persistence.
-   Reuse existing registry, policies, checkpoints, workspace, and
    context systems.
-   Keep normal CI network tests mocked.
-   Do not require paid providers.
-   M5 excludes MCP and subagent orchestration; preserve existing approval and safety boundaries.
-   Do not claim local testing unless performed on the user's machine.
