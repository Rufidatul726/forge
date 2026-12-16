# M5 coding evaluation

## Current status

M5 is **not complete**. Forge has deterministic fixture validation, an actual
provider-backed planned-agent path, and optional independent Docker snapshot
verification. Two actual Ollama configurations have now been evaluated, but
their measured results below include provider timeouts, planning failures, and
low independently verified task success. The reports are evidence, not a
completion claim.

## Gap analysis and implementation plan

Already present: isolated benchmark workspaces, trusted dataset checks,
stable check IDs, complete final-state capture, agent-recorded evidence kept
separate from evaluator evidence, and Windows/Ubuntu/backend/frontend CI.

This stage adds Docker verification provenance (image digest and limits),
observable cleanup failures, fail-closed unavailable verification, full report
provenance, compatibility-gated report comparison, and two preserved live
provider runs. Remaining completion work is to improve/measure provider
reliability under an explicitly approved execution budget and collect hosted
Ubuntu/Windows CI evidence; failed attempts must remain in the report.

## Running

Build the explicitly identified local verification image:

```sh
docker build -f backend/Dockerfile -t forge-backend:latest .
uv run --locked --project backend --extra dev forge evaluate-coding --live --model ollama --configuration-id local-qwen-7b --provider-timeout 120 --verify-container --container-image forge-backend:latest --output m5-qwen.json --human-output m5-qwen.txt
```

Run a second genuinely different configured model with the same `--task`
selection and container image. Compare only like-for-like reports:

```sh
uv run --project backend forge compare-coding-reports m5-qwen.json m5-second-model.json
```

The command exits non-zero when dataset version/checksum, task set,
verification basis, or execution limits differ. It does not discard either
report's provenance. `--provider-timeout` is a bounded per-request Ollama
budget (1–300 seconds) and is recorded under `execution_limits`; use the same
value for every report being compared.

## Security and metric interpretation

The evaluator never runs task checks in the user repository. It copies the
captured complete snapshot into a temporary image, then runs only
dataset-defined Python commands in fresh containers with no network, a
read-only filesystem, non-root UID, no capabilities, no-new-privileges, and
CPU/memory/PID/time limits. The Docker daemon, host kernel, and selected base
image are trusted computing-base assumptions.

Agent command records are behavioral telemetry, not proof of final state.
The independent snapshot result is authoritative when selected. A missing,
unavailable, ambiguous, stale, or cleanup-compromised verification cannot
pass. Rate fields always include literal numerator and denominator; missing
measurements are `null` or explicitly counted as unavailable, never success.

Task success requires expected changes, accepted scope, acceptance checks and
regression checks. The report separately supplies planning, clarification,
tool use, recovery, command/evidence coverage, agent/evaluator agreement,
provider failures, timeouts, and per-task error details.

The Docker-gated integration suite builds `forge-backend:latest` and covers a
correct snapshot, an incorrect read-only mutation attempt, missing required
files, unexpected files, process failure, timeout, binary snapshot rejection,
absent-image handling, digest/limits provenance, and cleanup after success and
failure. CI's `docker-integration` job runs it with
`FORGE_M5_CONTAINER_TEST=1`.

## Actual results and limitations

On 2026-12-16, Forge ran the full identical `m5-coding-1` nine-task set
through the actual planned-agent workflow. Every run used the independent
read-only snapshot verifier and image digest
`sha256:165791e8737f8bbb7aabbb26022f5b7bead66ff8a52a609b4edc4dea4aac5f36`.
Reports within each budget compare as compatible.

- With the original 30-second provider budget (commit `5888b0e`),
  `qwen2.5-coder:7b` scored 2/9 with 7 provider planning timeouts, while
  `granite4.1:3b-q4_0` scored 1/9 with 2 timeouts and 1 invalid plan.
- With the explicit matched 120-second budget (commit `52eddeb`), qwen scored
  3/9 (6/9 acceptance and regression pass rate; 788.4 seconds aggregate
  attempt time). Granite scored 1/9 (5/9 acceptance and regression pass
  rate; 219.0 seconds aggregate attempt time). Both results preserve invalid
  plans, clarification decisions, incomplete work, and failed verification.
- The matched default-budget cloud comparison (commit `7316e19`) found
  `gemini-3.1-flash-lite` at 4/9 independently verified success, with one
  planning failure and several scope/final-state failures. The configured
  OpenRouter route `recursive/flint-v1.1:free` timed out on all nine tasks and
  scored 0/9. The two reports are compatible and share the same verifier image
  digest; neither provider result has been edited to raise its score.

See `m5-live-qwen2.5-coder-7b.json` and
`m5-live-granite4.1-3b-q4-0.json` for the machine-readable attempts, command
evidence, verification details, and failure output; corresponding `.txt`
files are concise human views. The older unversioned `m5-qwen7b` artifact is
not used as current-stage evidence. Local backend/frontend/Docker validation
does not replace hosted CI or improve a model score.

The current matched-budget artifacts are
`m5-live-qwen2.5-coder-7b-timeout120.json` and
`m5-live-granite4.1-3b-q4-0-timeout120.json`, with adjacent human-readable
`.txt` reports. The cloud artifacts are
`m5-live-gemini-3.1-flash-lite.json` and
`m5-live-openrouter-recursive-flint-v1.1-free.json`, also with adjacent
human-readable `.txt` reports.
