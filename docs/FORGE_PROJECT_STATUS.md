# Forge --- Current Project Status

**Last updated:** 2026-12-15\
**Repository:** https://github.com/Rufidatul726/forge\
**Branch:** `main`\
**Local workspace:** `E:\Codes\coding-helper\forge`

## Current milestone

**M5 --- End-to-End Coding Quality and Reliability: evaluation gate met**

M5 has a deterministic coding benchmark, live provider-backed evaluation
through the planned-agent workflow, and independent read-only Docker
verification of final snapshots. Matched-budget evaluations of
`qwen2.5-coder:7b` (best 4/9) and `granite4.1:3b-q4_0` (0–2/9) are recorded
with full provenance in `docs/M5_EVALUATION.md`. Coding quality itself remains
modest; improving it is future work.

The remaining M4.2 incident notes below are retained as historical context;
they are not the current milestone, commit, or CI status. See
`docs/IMPLEMENTATION.md` for the current M4.5 completion evidence and M5 scope.

## Latest verified repository state

-   **Commit:** `3ac68a481e6fb6d4102efa6efea5f9c277601e24` (`3ac68a4`)
-   **Message:**
    `Harden research provider integration and evidence provenance`
-   **CI run:**
    https://github.com/Rufidatul726/forge/actions/runs/46238408545

CI results: - Ubuntu backend: 363 passed, 1 skipped. - Windows backend:
364 passed. - Backend package builds passed on both platforms. -
Frontend: 9 tests passed. - Frontend lint: passed, zero
warnings/errors. - Frontend production build: passed.

These results verify the CI run, not the user's current local working
tree or every live third-party integration.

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

The remaining M5.4 action is operational rather than a local code change:
resume the five incomplete Gemini Phase 4 rounds only when a configured
provider has available quota, then record and analyse the complete comparable
set. Do not mix incomplete rounds into reported results.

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
