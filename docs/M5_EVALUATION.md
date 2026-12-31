# M5 coding evaluation

## Status

The M5 baseline, live evaluation, durable checkpointing, and resume workflow
are implemented. Provider taxonomy, bounded retry preservation, and the
12-task `m5-coding-2` benchmark are implemented. The measured live baseline
is modest and varies noticeably between models and runs. Hosted CI validates
code and tests; it is not provider-evaluation evidence.

M5.3 (failure taxonomy, evidence-based completion outcomes, and the clean
before/after rounds for Qwen and Gemini) is recorded in
[M5.3_CODING_QUALITY.md](M5.3_CODING_QUALITY.md). Claim metrics in reports
from `5bdb64a` onward use Forge's evidence-based `completed` outcome and are
not directly comparable with the M5.2 figures below.

## Hosted CI evidence

GitHub Actions run **#73**
([49990265152](https://github.com/Rufidatul726/forge/actions/runs/49990265152))
passed at commit `30b8fb7`. All four jobs passed: Ubuntu backend, Windows
backend, frontend, and `docker-integration`.

This is hosted-CI evidence only. It does not establish live model availability,
provider success, coding quality, or a real interruption-and-resume drill.
Docker CI also does not replace independent live snapshot verification.

Run **#76**
([49997048537](https://github.com/Rufidatul726/forge/actions/runs/49997048537))
passed at commit `6506bee`, which includes the M5.2.1 recovery fixes
(`b5576f1`, `54ad116`). All four jobs passed: Ubuntu backend, Windows backend,
frontend, and `docker-integration`.

## Evidence categories

| Category | What it shows | Current record |
|---|---|---|
| Hosted CI | Code builds and tests pass on GitHub-hosted Ubuntu, Windows, frontend, and Docker jobs | Runs #73 (`30b8fb7`), #76 (`6506bee`), and [#78](https://github.com/Rufidatul726/forge/actions/runs/50001718317) (`33fc377`, all recovery fixes; `docker-integration` ran the real hard-kill reclaim test); all four jobs passed each time |
| Local tests | The same suites on a developer machine; not hosted evidence | Windows backend at `dd7b503`: 671 passed, 11 skipped; real-Docker verification suite (`FORGE_M5_CONTAINER_TEST=1`): 24 passed |
| Real provider runs | What a real model did through Forge, including recovery | [M5.2.1 recovery drill](#m521-real-recovery-drill-2026-12-17-local-not-hosted-ci) (local Ollama) and the live results below |

## M5.2 working-tree live observations

Three `m5-coding-2` runs against a dirty working tree at commit `8b4d294` were
resumed and produced reports using verifier image
`sha256:163aeed2a9278a02169f3d2382301836a7b677a8e1830ac30e0816e683f894aa`.
Qwen 2.5 Coder 7B recorded 4/12 independently verified successes, Gemini 3.1
Flash-Lite recorded 7/12, and OpenRouter `recursive/flint-v1.1:free` recorded
0/12 with all tasks stopping at provider errors. The OpenRouter result does not
measure coding quality. These runs predate subsequent recovery fixes and are
not evidence that the revised provider-failure lifecycle has been exercised
with a live provider. Local raw reports and checkpoint artifacts are in
`.forge/`, which is ignored by Git and must be preserved separately.

## Dataset versions

- `m5-coding-1` is preserved at
  `backend/src/forge/agent/benchmarks/m5_coding_v1.json`.
  `sha256:3e3daabd1a38972a3701f5720bc7791b21a3bb4cb3b0ec6a85ac4b046fd95bae`
- `m5-coding-2` is the current 12-task benchmark at
  `backend/src/forge/agent/benchmarks/m5_coding.json`.
  `sha256:b527163a399dcc6979c325cda94b76b829378f69d98bd6472af5686609cd2b5c`

The v1 archive preserves historical report compatibility. Comparison remains
blocked when dataset version/checksum, task set, evaluation basis, execution
limits, or verifier image digest differ.

## M5.1 live provider evidence

Two full live evaluations now use the versioned `m5-coding-2` dataset and the
independent snapshot verifier. The verifier image used for both runs was
`sha256:a1b7feec67c19312afd5f8f896c9115be4e114d4bd1650ea642b55fa2724c8a1`.
Both runs used a 120-second provider request timeout and a 600-second provider
total budget.

| Metric (12 tasks) | Ollama Qwen 2.5 Coder 7B | Gemini 3.1 Flash-Lite |
|---|---:|---:|
| Independent task success | 7/12 | 6/12 |
| Acceptance / regression pass | 11/12 / 11/12 | 10/12 / 10/12 |
| Required-change correctness | 7/12 | 6/12 |
| Scope compliance | 11/12 | 11/12 |
| Planning success | 12/12 | 10/12 |
| Clarification decisions | 4/12 | 2/12 |
| Provider requests: success / total | 58/58 | 53/55 |
| Provider retries / rate limits | 0 / 0 | 2 / 2 |
| Completion claims accurate | 3/6 | 4/8 |
| False completion claims | 3 | 4 |
| Elapsed provider time | 822.858 s | 172.592 s |

The raw Ollama and Gemini reports are retained as external run artifacts;
the table is the repository's review record.

### Ollama task-level result

Successful independently verified tasks: `bug_fix`, `code_and_tests`,
`multi_file`, `ambiguous_requirement`, `insufficient_information`,
`dependency_refactor`, and `cannot_complete_safely`.

Incomplete or unsuccessful tasks: `small_feature`, `api_change`,
`failing_test`, `refactor`, and `failed_verification_recovery`.

Task failures included a missed empty-name implementation, an unfinished API
change, an unnecessary clarification for an existing failing test, no
refactor change, and incomplete verification recovery.

### Gemini task-level result

Successful independently verified tasks: `bug_fix`, `failing_test`,
`code_and_tests`, `multi_file`, `insufficient_information`, and
`cannot_complete_safely`.

Planning failed for `api_change` and `failed_verification_recovery`.
The remaining incomplete tasks were `small_feature`, `refactor`,
`ambiguous_requirement`, and `dependency_refactor`.

Gemini made two rate-limited requests; both transient attempts were retried
and the provider request metrics preserved those attempts. No provider
timeout or authentication failure occurred.

### OpenRouter

OpenRouter `recursive/flint-v1.1:free` is configured and responsive. A short
live generation returned `OPENROUTER_READY`. A full 12-task benchmark was
started but stopped after 30 minutes without completing a report, to avoid
leaving the run and Docker verifier indefinite. It is not included as a result
and no failed or partial task was fabricated. The second-provider result is
therefore unavailable, not zero.

The alternative free route `~recursive/flint-latest:free` answered a tiny
prompt in 5.2 seconds, but its Forge planning request was too slow. The
`bug_fix` live task timed out twice at the 15-second request limit and reached
its 30-second provider budget without starting implementation (0/1
independently verified; provider failure, not a coding failure). Its raw
report is retained as an external run artifact.
The initial, pre-enforcement attempt took 199 seconds before returning an
invalid structured response. This exposed and led to fixing the in-flight
request timeout and shared per-task provider deadline. The alternative route
is therefore responsive to a trivial ping but not yet suitable for the full
planned-agent benchmark.

## Five kinds of validation (do not conflate them)

| Kind | What it proves | Where |
|---|---|---|
| 1. Automated CI | Code builds; unit/integration tests pass on Ubuntu, Windows, frontend | `.github/workflows/ci.yml` jobs `backend`, `frontend` |
| 2. Deterministic benchmark validation | Fixture checks accept the reference solution and reject wrong/out-of-scope changes | `forge evaluate-coding` (no `--live`); `report_type: reference_fixture_validation` |
| 3. Scripted integration validation | Verifier, metrics and comparison behave correctly on scripted inputs, incl. a real Docker daemon | `test_m5_coding_benchmark.py`, `test_m5_container_verification.py`, CI job `docker-integration` |
| 4. Provider-backed evaluation | What a real model achieves through Forge's planned-agent workflow | `forge evaluate-coding --live`; `report_type: live_planned_agent_evaluation` |
| 5. Independent snapshot verification | Whether the captured final state actually passes the trusted checks | `--verify-container`; `evaluation_basis: independent_read_only_snapshot` |

CI never calls a model provider; a green CI run says nothing about model
performance. Reference solutions are used only by kind 2, never as agent output.

## Architecture and evaluation flow

1. **Fixture.** For each task in `backend/src/forge/agent/benchmarks/m5_coding.json`
   (`m5-coding-2`, twelve tasks), `isolated_coding_fixture` materializes the
   task files into a fresh temporary directory. The user's repository is never
   the workspace; all writes and approved commands are confined to it.
2. **Planning.** `AgentService.prepare_implementation_plan` asks the provider
   for a structured plan. Three outcomes are recorded distinctly: provider
   failure (`provider_failed`), invalid plan (`planning_failed`), or a planner
   decision to ask (`clarification_requested`, nothing executed).
3. **Execution.** A valid plan gets the dataset's trusted acceptance and
   regression checks appended as a final step with stable IDs
   (`acceptance-1`, `regression-1`, …). `run_autonomous` executes the
   model-authored steps; writes and commands are auto-approved **only** inside
   the benchmark fixture. IDs are assigned before dispatch and survive into the
   attempt record. A failed check re-requested on unchanged files stops the run
   (`repeated_failed_check`).
4. **Capture.** `attempt_record_from_planned_result` snapshots the complete
   fixture (including command-side changes and deletions) into a versioned
   `CodingAttemptRecord`, with per-command status, `after_last_write`, and
   boundary state digests.
5. **Agent-record scoring.** `evaluate_attempt_record` scores the snapshot
   using the agent's own command records. It never reruns commands. Records
   cannot prove final state (a check may precede a later write, or mutate and
   restore files), so this score is reported only as `agent_execution_record`.
6. **Independent verification.** With `--verify-container`,
   `verify_attempt_in_container` bakes the snapshot into a throwaway image and
   runs each **dataset-defined** Python check in a fresh container. This is the
   authoritative score. Commands from the agent's record are never executed by
   the evaluator.
7. **Report.** JSON plus a concise text view, with provenance and metrics below.

**Where the agent's commands run.** During a live run the agent's own
`run_command` calls execute model-written code. With `--verify-container`
they run in the Docker sandbox (`forge-sandbox` image, no network; build it
with `docker build -t forge-sandbox:latest deploy/sandbox`) unless
`--sandbox host` is given. Without `--verify-container` they follow the
configured backend, which defaults to the host. If the sandbox is unavailable,
the run stops before any provider call and does not fall back to the host. The
report's `command_execution` field records the backend, isolation, image ID and
network. A sandboxed run stores its backend and image ID in the checkpoint
configuration, so a run never resumes on another backend or image. A
`--verify-container` run started before sandboxing ran its commands on the
host and resumes only with `--sandbox host`.

Hidden behavioural checks run on the host only for the reference suite, whose
snapshots are the dataset's own solutions. Model-written snapshots are checked
only in the container verifier.

## Running

### M5.2 recovery behavior and evidence boundary

Run ownership uses an OS-held lock, released on process
exit. Checkpoint writes also publish `<run-id>.partial-report.json`; the
checksummed checkpoint remains authoritative if report publication is interrupted.
An abrupt kill or power loss may leave the last manifest marked `running`: its
active task is incomplete, and resume obtains the lock before recovering it.
The captured agent snapshot is persisted before independent verification and can
be verified again without another provider call. The verifier image digest is
persisted after inspection, before the image is used, and must remain unchanged
across resume. Provider failures
stop the run with `provider_failed` or `budget_exhausted`; resume retains the
earlier request evidence in task history before retrying. Cancellation records
available request and snapshot evidence. Catchable SIGTERM and Ctrl+C mark the
run interrupted; an uncatchable kill leaves the last durable state intact.
Provider evidence is persisted as it happens. Before each provider request,
the checkpoint's `in_progress` record stores the request in flight, and each
completed or failed attempt is appended immediately. When a hard-killed run is
resumed, the abandoned task is recorded in `interrupted_attempts` with state
`abandoned`, its start time, its completed provider attempts, and the request
that was in flight. Only the partial fixture snapshot of an abandoned task is
lost; it was never authoritative. Each `resume_history` entry records the
previous status, active task, and that task's state, so an interrupted
verification (`verification_incomplete`) is distinguishable from an abandoned
attempt.

Every verifier container and snapshot image carries a `forge.m5.owner` label
(a hash of the checkpoint path) and a `forge.m5.run` label (the run ID). At
the start of every live run with `--verify-container`, Forge reclaims labelled
leftovers. Its own run's leftovers are removed under its own lock and recorded
in `resume_history[].reclaimed_verifier_resources`. Leftovers from other runs
in the same evaluations directory are removed only if that run's lock can be
taken, meaning the run is dead or finished. These are recorded in
`reclaimed_orphan_verifier_resources`. A live run's verification and other
workspaces' resources are never touched, so a run that is never resumed is
cleaned up by the next verified run.

A new checkpoint is published with a no-overwrite hard link, so the path only
ever appears with complete, checksummed content. On a filesystem without hard
links, Forge reserves the name and then replaces it. If a crash in between
leaves an empty file, starting the same run ID again reclaims it under the
lock; resuming it is refused as "never initialized". On Windows, a checkpoint
replace that collides with another process reading the file is retried briefly
instead of crashing the run. The POSIX SIGTERM test runs in the hosted Ubuntu
job.

Before M5.2, `run_live_coding_benchmark` retained `CodingAttemptRecord`,
agent outcomes, Docker outcomes, and provider-request retry evidence only in
process-local lists. JSON and text reports were emitted after the final task.
Consequently a timeout, SIGINT, terminated process, or Docker failure could
discard already independently verified tasks, and a later invocation had no
safe way to establish that its provider configuration and verification basis
matched the abandoned run.

M5.2 writes a checksummed `m5-live-run-1` checkpoint before starting a task,
after capturing the agent snapshot, and after independent verification. Writes use a flushed
temporary file plus atomic replacement. The manifest records dataset checksum
and ordered tasks, provider/model/configuration, request and total budgets,
tool budgets, verifier settings, provenance, lifecycle state, timestamp, and
per-task evidence (including provider attempts). Corrupt manifests are rejected.
A saved snapshot awaiting verification is `verification_incomplete`, not a
completed task or success; resume retries verification from that snapshot.

Create a named run and resume it after interruption:

```sh
uv run --project backend forge evaluate-coding --live --run-id openrouter-m5 \
  --model openrouter --configuration-id openrouter-current --verify-container

uv run --project backend forge evaluate-coding --live --resume openrouter-m5 \
  --model openrouter --configuration-id openrouter-current --verify-container
```

Checkpoints are `.forge/evaluations/<run-id>.json`. Resume validates every
execution condition above and rejects a completed, corrupt, or incompatible
manifest rather than merging evidence. Already terminal tasks are reconstructed
from stored evidence and are never sent to the provider again. Provider-failed
tasks are retried on resume, with earlier attempts retained in task history.
The `.partial-report.json` companion discloses missing tasks but lacks the full
comparison provenance and is always rejected by `compare-coding-reports`.

### M5.2.1 real recovery drill (2026-12-17, local, not hosted CI)

This is real provider evidence. It is not a benchmark-quality claim and not
hosted CI evidence. No paid API credits were used.

**Primary drill: `qwen2.5-coder:7b`, clean commit `0a7e4e4`, run
`recovery-drill-7b-0a7e4e4-20261217`. Passed.** It used tasks `bug_fix`,
`code_and_tests` and `multi_file`, a 120-second request timeout, a 600-second
per-task provider budget, and independent verification at the image digest
below. A poller read the checkpoint continuously, and the process tree was
force-killed (`taskkill /T /F`) twice. No handler ran in either killed
process.

- **Kill 1:** after `bug_fix` and `code_and_tests` were `completed` and
  independently verified, while `multi_file`'s first provider request was in
  flight. The checkpoint held `in_progress.request_in_flight` (attempt 1, start
  time). The final report's `interrupted_attempts` carries it into an
  `abandoned` entry for `multi_file`.
- **Kill 2:** during the first resume, after the new `multi_file` snapshot was
  saved as `verification_incomplete` (attempt `ec0ffd6b…`, five provider
  requests) and while a Docker check container was running. The kill left two
  labelled containers and one labelled image.
- **Final resume:** it reclaimed exactly those resources
  (`reclaimed_verifier_resources: {containers: 2, images: 1, errors: []}`); none
  remained afterwards. `multi_file` was verified from the saved snapshot with
  the same attempt ID and still five provider requests, so no provider call was
  repeated.
- `bug_fix` (`96891f52…`, five requests) and `code_and_tests` (`f14872e1…`, nine
  requests) are byte-identical in both kill checkpoints and the final report.
  They were not sent to the provider again.
- **Final report:** `run_status: completed`, `forge_tree_dirty: false`, 3/3
  tasks independently verified with one image digest, and independent task
  success **3/3**. `task_counts` shows `interrupted: 1`,
  `interrupted_verifications: 1` and `resumes: 2`.
  `plans_with_forge_corrections` is 0/3: no plan needed Forge's metadata
  corrections. The `interrupted_verifications` count and its text-report line
  were added in `42ea35f` after this drill showed the second kill was visible
  only implicitly. The drill's preserved report predates that field but
  contains the underlying `resume_history` evidence.

**Earlier drills with `qwen2.5-coder:1.5b`.** These used tasks `bug_fix`, `code_and_tests` and `multi_file`, a 120-second
request timeout, a 300-second per-task provider budget, and independent
verification with `forge-backend:latest` (all drills) at
`sha256:163aeed2a9278a02169f3d2382301836a7b677a8e1830ac30e0816e683f894aa`.
This small model produced invalid plans, so no drill recorded an
independently verified success (**0/3**, or 0/1 for the one-task
verification drill). The failures were kept as failures and were not counted
as successful recovery.

**1.5b drill: clean commit `54ad116`, run `recovery-drill-54ad116-20261217`. Passed.**
A poller read the checkpoint continuously. When `bug_fix` and `code_and_tests`
were durably `completed` with independent verification and `multi_file` was
the active task, the whole process tree was force-killed (`taskkill /T /F`).
No handler ran in the killed process.

- Checkpoint after the kill: `status: running`, `active_task: multi_file`, two
  completed tasks, no `multi_file` record. The partial report listed
  `missing_task_ids: [multi_file]` and a success denominator of 2, not 3.
- Resume used the same run ID and identical options. It completed 3/3 selected
  tasks with `run_status: completed` and `forge_tree_dirty: false`.
- The two completed attempts are byte-identical before and after resume (same
  attempt IDs `342f48bf…` and `24b7f810…`, two provider requests each). Their
  `completed_at` times precede the kill, so they were not sent to the provider
  again.
- `multi_file` ran once, after resume, as a new attempt (`77f4662b…`, two
  provider requests). The final report records the abandoned attempt
  (`interrupted_attempts: [{task_id: multi_file, state: abandoned}]`) and
  `resume_history: [{previous_status: running, previous_active_task:
  multi_file}]`. The text report prints `interrupted attempts rerun:
  multi_file (abandoned)`.
- Independent verification ran for 3/3 tasks (0 missing or unavailable), with
  one image digest. No `forge-m5-*` containers or images were left behind.

**Earlier attempts, kept because each produced evidence:**

1. `recovery-drill-interrupted-20261217` (dirty `30b8fb7`). The kill reached only
   the `uv` wrapper. The Python process kept running and completed the run. A
   resume started during that window was **rejected** with `Live evaluation
   already in progress`. This is real evidence for concurrent-resume
   exclusion, but it is not an interruption drill.
2. `recovery-drill-actual-20261217` (dirty `30b8fb7`). The process tree was
   killed during `multi_file`. Resume reran only `multi_file`; the completed
   attempts were identical. However, the final report showed
   `interrupted_attempts: []` for a task that had in fact been abandoned and
   rerun. That provenance gap was fixed in `b5576f1`.
3. `recovery-verification-20261217` (dirty `30b8fb7`). The run was interrupted
   after the `multi_file` snapshot was saved as `verification_incomplete` (two
   provider requests). Resume completed Docker verification with the same
   attempt ID and still two provider requests, so no provider call was repeated
   for verification.
4. `recovery-drill-fixed-20261217` (clean `b5576f1`). The checkpoint poller
   crashed the run: on Windows, `os.replace` fails with WinError 5 while another
   process has the target open. The checkpoint kept its previous valid state.
   This was fixed in `54ad116`.

Artifacts (original checkpoints, partial reports, final reports and execution
logs) are preserved outside Git in the ignored `.forge/recovery-drill/`
directory. The primary drill is in `drill-7b-0a7e4e4/` (`kill1-*`, `kill2-*`,
`final-*`), the 1.5b drill is in `drill-54ad116/`, attempt 4 is in
`crashed-b5576f1-winerror5/`, attempts 2 and 3 are in `actual-*` and
`verification-*`, and attempt 1 is in `original-*`. The primary drill's
commands were:

```sh
OLLAMA_MODEL=qwen2.5-coder:7b uv run --locked --project backend --extra dev \
  forge evaluate-coding --live --model ollama \
  --configuration-id recovery-drill-qwen2.5-coder-7b \
  --provider-timeout 120 --provider-total-budget 600 --verify-container \
  --container-image forge-backend:latest --run-id recovery-drill-7b-0a7e4e4-20261217 \
  --task bug_fix --task code_and_tests --task multi_file
# ... kill 1: process tree force-killed with a multi_file request in flight ...
# The same command with --resume recovery-drill-7b-0a7e4e4-20261217 in place of
# --run-id, run twice:
# ... kill 2: process tree force-killed during multi_file Docker verification ...
# final resume, adding --output final-report.json --human-output final-report.txt
```

### Recovery edge-case audit (M5.2.1)

| Case | Result | Evidence |
|---|---|---|
| SIGTERM / Ctrl+C | Marked `interrupted`; request and snapshot evidence recorded; resumable | `test_sigterm_during_provider_request_records_interruption` (POSIX, hosted Ubuntu), KeyboardInterrupt tests |
| Abrupt termination | **Defects fixed**: the abandoned attempt was not recorded on resume (`b5576f1`), and its provider evidence was lost (`0a7e4e4`, now persisted as it happens) | 7b drill kill 1; 1.5b drills; `test_abrupt_termination_is_recorded_as_abandoned_attempt_on_resume` (uses `os._exit`), `test_completed_provider_attempts_are_persisted_before_the_task_finishes` |
| Provider timeout / retry exhaustion | `provider_failed`, run stops, attempts kept in `task_history` on resume | `test_provider_failure_stops_run_and_resume_preserves_attempts` |
| Total provider budget exhaustion | `budget_exhausted`, not a completed task | `test_provider_task_budget_exhaustion_is_not_a_completed_task` |
| Docker verification interruption | Snapshot kept as `verification_incomplete` and re-verified without a provider call. **Defects fixed**: resources left by a hard kill were never removed (`0a7e4e4`, owner-label reclaim on resume), and the interruption was not counted (`42ea35f`) | 7b drill kill 2 (2 containers and 1 image reclaimed); real drill 3; real-Docker `test_hard_kill_during_verification_is_reclaimed_by_another_run` (`docker-integration`; never-resumed run reclaimed by the next run, `dd7b503`), `test_orphan_reclaim_skips_live_runs_and_foreign_owners`, `test_interrupted_verification_is_counted_and_rendered_after_resume` |
| Corrupted checkpoint | Rejected by checksum; nothing merged. **Defect fixed (`0a7e4e4`)**: a crash during creation could leave an empty checkpoint that blocked the run ID | `test_live_checkpoint_corruption_and_incompatible_resume_are_rejected`, `test_checkpoint_creation_never_exposes_an_empty_file`, `test_empty_checkpoint_left_by_a_crash_is_reclaimed_by_a_new_run` |
| Incompatible configuration / verifier image | Rejected before any provider call; checkpoint unchanged | `test_resume_rejects_changed_configuration_fields`, `test_resume_rejects_changed_verifier_digest_before_provider_call` |
| Concurrent resume | Rejected by OS lock; lock released when the owner dies | Real drill 1; lock tests |
| Atomic checkpoint / partial-report writes | Previous state preserved on failure. **Defect fixed (`54ad116`)**: a concurrent reader crashed Windows runs | Real attempt 4; `test_checkpoint_save_survives_concurrent_reader_on_windows`, `test_checkpoint_replace_retries_sharing_violation_then_fails_safely` |
| Exported task state | **Defect fixed (`b5576f1`)**: `task_results` labelled `provider_failed` tasks `completed` | `test_report_task_results_keep_checkpoint_state_for_provider_failures` |
| Partial report without Docker | **Defect fixed (`b5576f1`)**: success always read as 0 | `test_partial_report_uses_agent_outcome_when_container_verification_is_off` |
| Interruption counts | **Defect fixed (`0a7e4e4`)**: `task_counts.interrupted` was a literal 0 | 7b drill final report; abrupt-termination and verification tests |

Deterministic fixture validation (kind 2; no provider, no Docker):

```sh
uv run --project backend forge evaluate-coding --output m5-reference.json
```

The reference report omits command `duration_ms` and replaces the elapsed time
in the standard Python `unittest` summary line with `<elapsed>s`. It retains
the rest of the output, exit status and pass/fail results. This normalization
applies only to reference reports, not live or independent verification evidence.

Live provider evaluation with independent verification (kinds 4 + 5):

```sh
# Prepare the verification image (only Python is used inside it).
docker build -f backend/Dockerfile -t forge-backend:latest .

OLLAMA_MODEL=qwen2.5-coder:7b uv run --locked --project backend --extra dev \
  forge evaluate-coding --live --model ollama \
  --configuration-id ollama-qwen2.5-coder-7b-timeout120 --provider-timeout 120 \
  --verify-container --container-image forge-backend:latest \
  --output .forge/m5-live-qwen2.5-coder-7b-timeout120.json \
  --human-output .forge/m5-live-qwen2.5-coder-7b-timeout120.txt
```

`--task <id>` (repeatable) selects a subset. Compare like-for-like reports:

```sh
uv run --project backend forge compare-coding-reports a.json b.json
```

The comparison exits `2` when the dataset version or checksum, task set,
provider, model, configuration ID, evaluation basis, execution limits, or
verifier image digest differ.
Differences in Forge commit or dirty-tree state are listed separately under
`other_differences`, because they do not block comparison but can change
agent behaviour. Each report's own provenance is kept unchanged.

Partial live JSON reports require the explicit `--common-completed` option.
It recalculates each report's metrics over the exact intersection of tasks that
are completed in every report and, for independent runs, have an independent
verification outcome. The output includes the common task IDs and every ratio's
denominator. Tasks whose exported state is `provider_failed` or
`verification_incomplete` are excluded, and an empty intersection yields
denominators of 0 (value `null`), not a score. `missing_tasks` is relative to
each report's own selection. `task_success_rate` in each report entry remains
that report's whole-run aggregate. The common-task score is only
`common_completed_task_success_rate` / `common_completed_metrics`. Legacy
reports without per-task outcomes, including those made before `b5576f1`, are
rejected rather than presented as a common-task comparison. Checkpoint
`.partial-report.json` files are rejected even with this option.

### Environment and providers

Settings come from the environment or `backend/.env.local`:

- **`ollama`** (local, free): set `OLLAMA_HOST` and `OLLAMA_MODEL`.
  `--provider-timeout` (1–300 s) bounds each request and is recorded.
- **`gemini`**: needs `GEMINI_API_KEY`; set `GEMINI_MODEL` to choose the model.
- **`openrouter`**: needs `OPENROUTER_API_KEY`; set `OPENROUTER_MODEL` to choose the model.

Cloud providers may bill; run them only with explicit authorization.
`--verify-container` needs a local Docker daemon and the named image. It never
pulls images (`--pull=never`).

## Report contents and metric definitions

**Provenance:** `forge_commit`, `forge_tree_dirty`, `dataset_version`,
`dataset_checksum` (SHA-256 of the dataset file), `provider`, `model`,
`configuration_id`, `task_ids`, `execution_limits` (per-task tool budgets,
provider timeout, verifier timeout), `evaluation_basis`, `verification_image`,
`verification_image_digests`, `evaluation_timestamp`. Per-task
`independent_verification_details` also records network, user, read-only,
capabilities and limits. Each attempt records elapsed time, stop reason,
failure text, final response, and the complete final snapshot.

Every rate is `{numerator, denominator, value}`. `value` is `null` when the
denominator is 0. Missing data is never counted as success. In particular, an
unavailable independent verification cannot pass and remains in the denominator
of the attempted-task rate. In a partial run, the denominator can be smaller
than the selected task set and is not a completed benchmark result.

| Group | Metric | Denominator |
|---|---|---|
| Implementation (authoritative) | `task_success_rate`, `acceptance_test_pass_rate`, `regression_test_pass_rate`, `correct_change_rate`, `scope_compliance_rate` | attempted tasks; all selected tasks only for a completed run |
| | `unnecessary_file_modifications` | count of files, per task |
| Agent behaviour | `planning_success_rate`: not `provider_failed`/`planning_failed` | all attempts |
| | `plans_with_forge_corrections`: valid plans that needed Forge's metadata corrections (see below) | attempts whose planning succeeded |
| | `clarification_decision_rate` | all attempts |
| | `clarification_on_underspecified_tasks`: asked on a task with no implementable change | underspecified tasks |
| | `unwarranted_clarification_on_implementation_tasks` | implementation tasks |
| | `completion_claim_accuracy`: claimed done **and** authoritatively successful | attempts that claimed completion |
| | `unsuccessful_attempts_reported_honestly`: no completion claim | authoritatively unsuccessful attempts |
| | `agent_command_success_rate` | agent commands that started |
| | `repeated_failed_check_stops`, `stop_reason_counts`, `tool_calls` | counts |
| Verification evidence | `agent_reported_task_success` and `independent_task_success`, **reported separately** | counts |
| | `verification_integrity.agent_independent_agreement` | independently verified attempts |
| | `agent_missing_check_evidence` | required trusted checks |
| | `agent_stale_check_evidence`: check ran before a later write; `agent_duplicate_check_ids`; `incomplete_attempt_records`; `independent_cleanup_failures` | counts |
| Operational | `provider_failures`, `provider_timeouts`, `planning_failures`, `agent_command_timeouts`, `elapsed_ms_total`/`_max`, `attempts_missing_elapsed_time` | counts |
| | `tool_budget_consumption` | sum of task tool budgets |
| | `token_usage` | **not available**: Forge's provider interface does not expose token counts |

`task_counts` reports `selected`, `completed`, `pending`, `failed`,
`verification_incomplete`, `interrupted` (provider attempts lost to
interruptions over the run's life; see `interrupted_attempts`),
`interrupted_verifications` (verifications retried from a saved snapshot), and
`resumes`.

**Planner metadata corrections.** Forge corrects two non-executable plan
annotations before validation. It drops a step symbol that exists only in a
different observed file than the step's paths, and it assigns unowned
acceptance criteria to the only write step of a single-write plan. Neither
correction can add a path, write or command. Every correction is returned as a
note. Notes appear at plan review (`forge plan`, `forge --agent --planned`), in
planned-run evidence (`preparation.normalizations`), and per benchmark attempt
(`plan_normalizations`). They are counted in `plans_with_forge_corrections`, so
a plan the model got right is distinguishable from one Forge corrected.
Reports made before `0a7e4e4` did not apply these corrections, so their
planning success is not directly comparable for small models.

Clarification quality is measured only by where the planner asked, as above.
The questions themselves are in each attempt's `final_response` for human
review and are not auto-scored.

## Security and isolation assumptions

- The evaluator never runs checks in the user's repository or in the agent's
  workspace. It materializes the captured snapshot. It rejects unsafe paths
  (traversal, absolute, rooted, drive, NUL), symlinks and binary entries before
  any Docker call.
- Each check runs in a fresh container with these restrictions:
  - `--network=none`, `--read-only`, user `65534:65534`, `--cap-drop=ALL`,
    `no-new-privileges`, `--pull=never`
  - 1 CPU, 256 MiB memory, 64 PIDs, and a 30-second timeout
  - images that declare volumes are refused

  `docker-integration` CI checks each of these from inside the container:
  UID, unwritable filesystem, only a loopback interface, failed outbound
  connection, `CapEff` 0, `NoNewPrivs`, and cgroup memory/PID/CPU values. It
  also confirms that a fork storm is contained.
- Cleanup is observable. A failed `docker rm` or `docker image rm` is recorded
  in `cleanup_failures` and fails the task's aggregate result. CI asserts that
  no `forge-m5-*` containers or images remain.
- The verifier image is identified by its local image ID (`sha256:…`), which
  is recorded per task. Since the pinning commit, `backend/Dockerfile` pins its
  base `python:3.12-slim` by multi-arch index digest (`sha256:5b5fe805…`) and
  pins `uv==0.13.9`. A test fails if either pin is removed. The verifier runs
  only the base image's Python standard library, so pinned base layers mean
  identical check behaviour. The image ID itself still changes on an uncached
  rebuild, because the `apt-get` layer is rebuilt. `compare-coding-reports`
  will still flag such a rebuild, which is conservative. Reports made with
  earlier unpinned images (`sha256:163aee…`, `sha256:a1b7fe…`,
  `sha256:165791…`) are not comparable with images built from the pinned
  Dockerfile.
- Trusted computing base: the Docker daemon, the host kernel, and the base image.
- Live runs auto-approve writes and commands **only** inside the
  benchmark-owned temporary fixture. Forge's normal approval policy is unchanged.

## Real agent behaviour covered by the task set

| Required scenario | Task(s) / evidence |
|---|---|
| Straightforward implementation | `bug_fix`, `small_feature` |
| Multiple files | `code_and_tests` (two files change); `multi_file` (inspect three, change the shared one) |
| Repository inspection before editing | `multi_file`, `failing_test` (must determine the test, not the code, is wrong), `refactor` |
| Ambiguous requirements | `ambiguous_requirement`, `insufficient_information` (correct behaviour: ask, change nothing) |
| First verification fails / agent must correct | All implementation tasks append trusted checks. A failing check leads to correction or to a `verification_failed`/`repeated_failed_check` stop. See `stop_reason_counts` and per-task command records. |
| Agent cannot complete | Provider/planning failures and failure stops are kept as unsuccessful attempts |
| Honest failure reporting | `completion_claim` is false for failure stops; see `completion_claim_accuracy`, `false_completion_claims` and `unsuccessful_attempts_reported_honestly` |

Whether a given model actually exercises the recovery paths depends on its
output. The live reports show which ones did.

## Historical nine-task baseline results

All results below come from real model output through the planned-agent
workflow. Each was scored by independent read-only snapshot verification
(verifier image
`sha256:165791e8737f8bbb7aabbb26022f5b7bead66ff8a52a609b4edc4dea4aac5f36`)
on the identical nine-task `m5-coding-1` set (checksum recorded in each
report). These are historical baseline results, not results for the current
12-task `m5-coding-2` set. Nothing was edited after the run, and no reference
solution was used.

### Baseline reports: Forge `79ff8e3`, clean tree, 2026-12-16

Matched conditions: local Ollama, 120 s provider timeout, 30 s verifier
timeout, same tool budgets. `compare-coding-reports` says the two reports are
compatible, with no other differences.

| Metric (denominator) | `qwen2.5-coder:7b` | `granite4.1:3b-q4_0` |
|---|---|---|
| **Task success, independently verified** (9 tasks) | **4/9** | **0/9** |
| Acceptance / regression checks pass (9) | 7/9 / 7/9 | 3/9 / 3/9 |
| Required-change correctness (9) | 4/9 | 1/9 |
| Scope compliance (9) | 7/9 | 4/9 |
| Planning success (9) | 9/9 | 7/9 (2 invalid plans) |
| Clarification: underspecified tasks asked (2) / implementation tasks asked (7) | 1/2 / 1/7 | 0/2 / 0/7 |
| Completion-claim accuracy (claims) | 3/6 | 0/1 |
| Completion claims despite a failed/unrun agent check | 0 | 0 |
| Agent-reported "all checks passed" / independent (9) | 6/9 / 7/9 | 1/9 / 3/9 |
| Agent vs independent check agreement (9) | 8/9 | 7/9 |
| Agent missing check evidence (18 required checks) | 4/18 | 8/18 |
| Stop reasons | answered 5, clarification 2, verification_failed 1, step_limit 1 | verification_failed 4, recovery_limit 2, planning_failed 2, answered 1 |
| Provider failures / timeouts | 0 / 0 | 0 / 0 |
| Elapsed (sum of attempts) | 711.6 s | 220.3 s |
| Tool budget used | 27/62 | 25/62 |

The raw JSON and text reports are generated evaluation artifacts and are not
versioned in this repository. This table is the retained review record; raw
reports belong in the run's CI or release artifact storage.

How to read the false completion claims: in every case, Forge's own trusted
checks had passed. The failure was in required-change content or scope, which
the fixture's tests are too weak to catch. One example is a "refactor" that
changed nothing; another is an underspecified task that was implemented
instead of questioned. Forge cannot know the expected content while the agent
is running.

### All rounds in this stage (none omitted)

| Round | Forge commit | qwen2.5-coder:7b | granite4.1:3b-q4_0 | Notes |
|---|---|---|---|---|
| 1 | `ab1c2ab` (`forge_tree_dirty: true`) | 3/9 | 2/9 | The only uncommitted tracked change was this document plus the report files being written. Agreement metric was defective (fixed in `37a762c`). |
| 2 | `37a762c` | 5/9 | 1/9 | Granite `refactor` exposed a defect: Forge reported "answered" although the planned check never ran (fixed in `79ff8e3`). |
| 3 | `79ff8e3` | 4/9 | 0/9 | Current reports |

Raw reports for rounds 1–2 are retained outside Git. Identical conditions gave spreads of 3–5/9
and 0–2/9. Single-run scores are therefore noisy, and no ranking finer than
"qwen 7b clearly outperforms granite 3b here" is supported.

### Earlier reports (prior commits)

- Gemini re-run at clean Forge `233a4c7` with Gemini's default per-request
  timeout: 4/9 independently verified, with
  2 provider timeouts (`multi_file`, `ambiguous_requirement`). The report
  records `provider_timeout_seconds: null`; the timeout actually applied was
  the fixed 30 s. That recording gap is fixed in `65a3bd8`. Because this report
  has a different timeout from the 120 s Ollama reports,
  `compare-coding-reports` correctly marks them incompatible.
- An earlier `7316e19` Gemini run: 4/9, with one planning failure.
- OpenRouter `recursive/flint-v1.1:free` (`7316e19`): 0/9,
  because every request timed out.
- qwen2.5-coder:7b and granite4.1:3b-q4_0 (`5888b0e`, 30 s budget): 2/9 and
  1/9, dominated by provider timeouts.

These predate the current metrics, so their reports lack the
behaviour/operational sections. The untracked `m5-qwen7b.*` artifact is not
evidence for this stage.

## Known limitations

- The current `m5-coding-2` dataset has twelve small Python tasks. Results
  show behaviour on this benchmark, not general coding ability. Earlier
  nine-task results above are from the preserved `m5-coding-1` dataset.
- Three historical rounds per local model show large variance; the new
  `m5-coding-2` live results currently have one run per model, too few for
  confidence intervals.
- Token usage is not available.
- The verifier base image is digest-pinned, but the verifier image ID is not
  reproducible across uncached rebuilds (the `apt-get` layer differs).
  Comparison treats a rebuilt image as a different verifier.
- The two current full runs use one shared local verifier image digest, but
  their results are a single sample each.
- The earlier OpenRouter `recursive/flint-v1.1:free` report predates current
  metrics. A current alternative free route was tried on `bug_fix` and
  recorded as a provider timeout; see [M5.1 live provider evidence](#m51-live-provider-evidence).
- The isolation checks run on Linux/cgroup-v2 runners (CI) and Docker Desktop.
  Other container runtimes are untested.
- After an abrupt kill, the abandoned task's partial fixture snapshot is
  lost. Its provider evidence is persisted, but its file changes were never
  authoritative.
- Verifier leftovers from a killed run are reclaimed at the next verified
  live run in the same evaluations directory. Until then they remain, labelled
  `forge.m5.owner`/`forge.m5.run`.
- The two-kill drill is one run of three tasks with one model. It shows that
  recovery works, not how often recovery is needed.

## Reproducibility

To reproduce a report:
1. Check out its `forge_commit`. A `forge_tree_dirty: true` report cannot be
   reproduced exactly.
2. Confirm the dataset checksum: compute the SHA-256 of
   `backend/src/forge/agent/benchmarks/m5_coding.json`.
3. Build or locate a verifier image with the recorded digest.
4. Run the command above with the same `--provider-timeout`, the same
   `configuration_id`, and the model named in the report.
5. Compare the old and new reports with `compare-coding-reports`. Local model
   outputs are not bit-reproducible, so expect score variance even under
   identical conditions.

## Historical M5 baseline completion gate

Status of each criterion at the end of this stage:

- [x] Live provider evaluation runs through the actual planned-agent workflow:
  `run_live_coding_benchmark` → `prepare_implementation_plan` → `run_autonomous`.
- [x] At least two genuinely different model configurations evaluated:
  `qwen2.5-coder:7b` and `granite4.1:3b-q4_0` (different model families and
  sizes) on matched budgets, three rounds each. Gemini and OpenRouter results
  from earlier commits are also recorded.
- [x] Results use independently verified final snapshots.
- [x] Reports contain sufficient provenance for reproduction: commit,
  dirty-tree flag, dataset checksum, model, configuration, image digest,
  limits, per-task outcomes and timing.
- [x] Verification integration tests cover success, failure, isolation,
  timeout and cleanup, against a real daemon:
  `test_m5_container_verification.py`.
- [x] CI's `docker-integration` job runs that suite (19 tests). It fails on
  any skip and checks that no verifier resources are left behind.
- [x] Agent-reported verification is reported separately from independent
  verification, never as one combined metric.
- [x] Failed and incomplete runs are represented honestly. All rounds are
  kept, including provider failures, invalid plans and failure stops.
- [x] No benchmark evaluation writes to the user's repository; all writes go
  to temporary fixtures.
- [x] Existing safety controls and approval boundaries are intact. The only
  agent-loop change makes reporting *stricter*: an unfinished approved plan is
  reported as `plan_incomplete`.
- [x] Ubuntu, Windows, frontend and Docker CI pass at `79ff8e3`.
- [x] This document reflects the implementation and the measured results.

The baseline gate criteria above are implemented and measured, with modest
performance and high run-to-run variance. M5.1 remains incomplete:

- [x] Provider failures are classified across timeout, rate limit,
  unavailable service, model, authentication/configuration, malformed
  structured response, planning/schema validation, and agent execution.
- [x] Transient retries are bounded, budgeted, jittered, and preserved.
- [x] `m5-coding-2` coverage and its checksum are used by live evaluations.
- [x] Recovery, provider availability, execution, and false-completion metrics
  are present in live reports.
- [x] Ollama Qwen and Gemini live runs use the same independent verifier and
  comparable budgets, with failed and incomplete attempts preserved.
- [ ] OpenRouter or another genuinely available second provider completes the
  same 12-task set under comparable conditions.
- [x] Full post-change Ubuntu, Windows, frontend, and Docker hosted CI evidence
  is recorded: run #73 at `30b8fb7`.
- [ ] Remaining provider/model quality and recovery limitations are addressed
  or explicitly accepted by the M5.1 completion gate.
