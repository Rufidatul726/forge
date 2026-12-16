# M5 coding evaluation

## Current status

M5 is **not complete**. Forge has deterministic fixture validation, an actual
provider-backed planned-agent path, and optional independent Docker snapshot
verification. This checkout contains one recorded Ollama run for
`qwen2.5-coder:7b`; it is evidence for that run only, not a completion claim.
Two distinct available provider configurations have not been independently
evaluated in this environment.

## Gap analysis and implementation plan

Already present: isolated benchmark workspaces, trusted dataset checks,
stable check IDs, complete final-state capture, agent-recorded evidence kept
separate from evaluator evidence, and Windows/Ubuntu/backend/frontend CI.

This stage adds Docker verification provenance (image digest and limits),
observable cleanup failures, fail-closed unavailable verification, full report
provenance, and compatibility-gated report comparison. Remaining operational
work is to build the verification image, run at least two actual configured
models on the same task set and budgets, preserve both reports, and record the
results below without editing failed attempts.

## Running

Build the explicitly identified local verification image:

```sh
docker build -f backend/Dockerfile -t forge-backend:latest .
uv run --locked --project backend --extra dev forge evaluate-coding --live --model ollama --configuration-id local-qwen-7b --verify-container --container-image forge-backend:latest --output m5-qwen.json --human-output m5-qwen.txt
```

Run a second genuinely different configured model with the same `--task`
selection and container image. Compare only like-for-like reports:

```sh
uv run --project backend forge compare-coding-reports m5-qwen.json m5-second-model.json
```

The command exits non-zero when dataset version/checksum, task set,
verification basis, or execution limits differ. It does not discard either
report's provenance.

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

The checked-in `m5-qwen7b.json` / `.txt` record an Ollama
`qwen2.5-coder:7b` run (`local-qwen-7b`) with 4/9 independently verified task
successes. It predates the expanded provenance schema, so it is not a complete
reproducibility artifact for this stage. No second real provider/model result
is claimed here. CI and deterministic fixtures validate implementation paths;
they are not live-provider evaluation.
