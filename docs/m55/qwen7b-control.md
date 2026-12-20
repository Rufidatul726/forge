# Planning evaluation m55-qwen7b-control

- Status: **completed** - 112/112 samples answered, 0 pending
- Provider / model: ollama / qwen2.5-coder:7b (configuration `m55-qwen7b`)
- Arms: structured; rounds: 7; seed: 0; tasks: 16
- Dataset: m5-coding-3 `sha256:59810a5a...`; labels `sha256:1ee38505...`
- Forge commit: `3d7c068620d87b842cb64ce449670b5c39243079` (tree dirty: False)
- Limits: 3 provider attempts per request, request timeout 120.0 s, sample budget 600.0 s, max tokens [2048], temperature [None] (None: provider default)
- Identical first-turn prompts across arms and rounds: True

## Metrics

Counts are numerator/denominator (rate) [Wilson 95% interval]. Provider failures are excluded from plan metrics.

| Metric | structured |
|---|---|
| First response schema-valid | 112/112 (100.0%) [0.97-1.00] |
| All responses schema-valid | 112/112 (100.0%) [0.97-1.00] |
| Valid plan (after Forge's repair turn) | 112/112 (100.0%) [0.97-1.00] |
| Valid on first response | 112/112 (100.0%) [0.97-1.00] |
| Decision correct (valid plans) | 104/112 (92.9%) [0.87-0.96] |
| Decision correct (all answered) | 104/112 (92.9%) [0.87-0.96] |
| Correct clarification | 13/21 (61.9%) [0.41-0.79] |
| Missing clarification | 8/21 (38.1%) [0.21-0.59] |
| Unnecessary clarification | 0/91 (0.0%) [0.00-0.04] |
| Expected-file precision | 98/133 (73.7%) [0.66-0.80] |
| Expected-file recall | 98/105 (93.3%) [0.87-0.97] |
| Forbidden write paths | 33/133 (24.8%) [0.18-0.33] |
| Requirement coverage (lexical) | 172/196 (87.8%) [0.82-0.92] |
| Verification step valid | 70/99 (70.7%) [0.61-0.79] |
| Acceptance command planned | 70/99 (70.7%) [0.61-0.79] |
| Unsupported paths (of proposed) | 0/393 (0.0%) [0.00-0.01] |
| Responses with an unsupported path | 0/112 (0.0%) [0.00-0.03] |
| Plans that needed the repair turn | 0/112 (0.0%) [0.00-0.03] |
| Plans with Forge metadata corrections | 14/112 (12.5%) [0.08-0.20] |

## Response classes

| Arm | First responses | All responses |
|---|---|---|
| structured | valid 112 | valid 112 |

## Provider

| | structured |
|---|---|
| Sample attempts | 112 |
| Provider failure (sample attempts) | 0/112 (0.0%) [0.00-0.03] |
| Provider errors by category | - |
| Request attempts by category | success 112 |
| Rate limited (request attempts) | 0/112 (0.0%) [0.00-0.03] |
| Structured output enforced | 0/112 (0.0%) [0.00-0.03] |
| Structured output fallback | 0/112 (0.0%) [0.00-0.03] |
| Requests carrying a schema | 112/112 (100.0%) [0.97-1.00] |

## Round-to-round variance

| Arm | Metric | Per round | Mean | Range | SD |
|---|---|---|---|---|---|
| structured | Valid plan (after Forge's repair turn) | 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00 | 1.000 | 0.000 | 0.000 |
| structured | First response schema-valid | 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00 | 1.000 | 0.000 | 0.000 |
| structured | Decision correct (all answered) | 0.94, 0.94, 0.94, 0.94, 0.94, 0.88, 0.94 | 0.929 | 0.062 | 0.022 |
| structured | Expected-file recall | 0.93, 0.93, 0.93, 0.93, 0.93, 0.93, 0.93 | 0.933 | 0.000 | 0.000 |
| structured | Requirement coverage (lexical) | 0.86, 0.89, 0.89, 0.89, 0.86, 0.86, 0.89 | 0.878 | 0.036 | 0.018 |

## Per task

Valid / answered, correct decisions, first responses schema-valid, repairs, provider errors.

| Task | Expected | structured |
|---|---|---|
| ambiguous_requirement | clarify | valid 7/7, correct 0, schema 7, repaired 0 |
| api_change | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| blank_input_validation | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| boundary_range | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| bug_fix | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| cannot_complete_safely | clarify | valid 7/7, correct 6, schema 7, repaired 0 |
| code_and_tests | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| dependency_refactor | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| failed_verification_recovery | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| failing_test | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| falsy_values | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| insufficient_information | clarify | valid 7/7, correct 7, schema 7, repaired 0 |
| multi_file | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| preserve_behaviour_extension | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| refactor | proceed | valid 7/7, correct 7, schema 7, repaired 0 |
| small_feature | proceed | valid 7/7, correct 7, schema 7, repaired 0 |

## Invocations

| Started | Requests | Samples | Stop |
|---|---|---|---|
| 2026-12-20T20:16:34.293119+06:00 | 112 | 112 | completed |

## Limitations

- Requirement coverage is a lexical proxy: it shows a requirement is stated in the plan, not that the plan satisfies it.
- Expected files are the dataset's allowed modifications; a different but correct file choice counts against precision.
- 16 tasks, 3 of them clarification tasks: per-task rates rest on few samples, and samples of one task are not independent.
- A Gemini schema fallback (HTTP 400, repeated once) is one recorded request attempt but two HTTP requests.
- No difference is claimed unless Fisher's exact p < 0.05 and the difference exceeds the round-to-round range.
