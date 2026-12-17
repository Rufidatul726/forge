# M5 coding evaluation

## Status

The M5 baseline is implemented and has live, independently verified provider
evidence. Provider taxonomy, bounded retry preservation, and the 12-task
`m5-coding-2` benchmark are implemented. M5.1 is not complete until the
remaining provider coverage and post-change CI/comparison evidence are fully
recorded. The measured live baseline is modest and varies noticeably between
models and runs.

## Hosted CI evidence

GitHub Actions run **#63**
([49827505912](https://github.com/Rufidatul726/forge/actions/runs/49827505912))
passed on 2026-12-16 at commit `233a4c7a49aa0429d56d6dc04db6cc75d13811b9`.
All four jobs passed: Ubuntu backend, Windows backend, frontend, and
`docker-integration`.

This is implemented-CI evidence only. It does not establish live model
availability, provider success, coding quality, or M5.1 completion. Docker CI
also does not replace independent live snapshot verification.

The local M5.2 working-tree changes described below are not covered by this
hosted run. Local Windows backend and Docker integration runs passed, and a
local Linux container ran the backend suite, including the POSIX SIGTERM test.
These checks are not hosted Actions evidence.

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

## Running

### M5.2 recovery gap analysis

**Status: incomplete.** Run ownership uses an OS-held lock, released on process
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
The POSIX SIGTERM recovery test passed in a local Linux container against the
working tree, and the Linux backend suite passed (647 passed, 6 skipped). The
suite initially exposed a SIGTERM/cancellation classification bug, which was
fixed before the passing run. This is local Linux evidence, not a hosted GitHub
Actions run; the changes must be pushed to a branch or pull request for hosted
CI to test them.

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
Currently that option lists common task IDs and missing tasks, but the reported
success rates remain each input report's original aggregate rates: it does not
recalculate scores over the intersection. Its fallback derives IDs from attempts,
which can include attempts without completed verification. Treat the IDs and
rates accordingly; do not interpret them as a verified common-task comparison.
Checkpoint `.partial-report.json` files are rejected even with this option.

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
  is recorded per task. Its base `python:3.12-slim` is **not** digest-pinned
  in `backend/Dockerfile`. Rebuilding the image can therefore change its digest,
  and `compare-coding-reports` will flag that.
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
  `compare-coding-reports` correctly marks them incompatible. The earlier
  `7316e19` Gemini report (also 4/9, with one planning failure) is kept in
- an earlier `7316e19` Gemini run: 4/9, with one planning failure.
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
- The verifier base image is identified but not digest-pinned.
- The two current full runs use one shared local verifier image digest, but
  their results are a single sample each.
- The earlier OpenRouter `recursive/flint-v1.1:free` report predates current
  metrics. A current alternative free route was tried on `bug_fix` and
  recorded as a provider timeout; see [M5.1 live provider evidence](#m51-live-provider-evidence).
- The isolation checks run on Linux/cgroup-v2 runners (CI) and Docker Desktop.
  Other container runtimes are untested.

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
- [ ] Full post-change Ubuntu, Windows, frontend, Docker, and hosted CI evidence
  is recorded.
- [ ] Remaining provider/model quality and recovery limitations are addressed
  or explicitly accepted by the M5.1 completion gate.
