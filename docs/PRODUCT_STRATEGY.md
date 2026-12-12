# Forge product strategy: evidence-backed change control

## Purpose

Forge should not try to replace every coding assistant. Its product promise is
narrower: help a maintainer move an AI-assisted change from request to review
with an inspectable record of what the agent inspected, changed, tested, cited,
and could not verify.

This is future planning. It does not claim that the Change Packet workflow or
its product metrics are implemented.

## Intended user and first job

The initial user is a maintainer or small engineering team responsible for a
long-lived private, security-sensitive, or compliance-sensitive repository.
They want AI help with a bounded change, but remain accountable for the result
and cannot accept an unexplained diff.

The first job to solve is:

> Given a requested repository change, help me understand the relevant code,
> form a bounded plan, make only approved changes, run appropriate checks, and
> hand me one artifact that makes review fast.

Initial tasks include a dependency migration, bug fix, API behavior change, or
documentation-informed implementation plan. This is not initially a replacement
for IDE autocomplete, a background pull-request factory, or a managed
autonomous service.

## Product principles

1. **Show evidence, not confidence.** Do not synthesize an opaque trust score.
   Show paths inspected, evidence used, actions performed, commands run, and
   failures encountered.
2. **Make the safe path easy.** Read-only exploration should be quick; mutation
   and command execution retain explicit policy and approval boundaries.
3. **Make uncertainty a result.** Missing evidence, incomplete inspection,
   skipped checks, and failed retrieval are useful outcomes, not hidden detail.
4. **Reuse proven work honestly.** Cached repository context and research can
   improve latency, but their origin and age must be visible.
5. **Optimize review time.** Forge wins only if a reviewer understands and
   verifies an AI-assisted change faster than with a raw chat transcript.
6. **Keep the core portable.** Model providers, local storage, policies, and
   evidence records remain inspectable without a mandatory hosted service.

## The Change Packet

A Change Packet is the durable output of one Forge task. It is a structured
record rendered in the CLI and web UI and exportable as Markdown and JSON. It
must be created for completed, blocked, failed, and cancelled tasks; a partial
packet is better than a misleading success report.

| Section | Required contents |
| --- | --- |
| Request | Original task, clarified scope, policy, provider/model, timestamps |
| Inspection | Context paths, tool-inspected paths, symbols, and reused inspections |
| Plan | Proposed steps, allowed actions, expected paths, assumptions, approval decision |
| Evidence | Source/report IDs, citations, retrieval origin/freshness, limitations |
| Change | Diff summary, changed/rejected paths, checkpoint and rollback availability |
| Verification | Commands/tests, exact arguments, exit status, duration, bounded output reference, skipped checks |
| Policy record | Approval outcomes, denied actions, policy blocks, budgets, cancellation |
| Review | Result state, outstanding risks, questions, human sign-off checklist |

Sensitive file contents, credentials, raw provider secrets, and unbounded
command output must never be included in a packet.

### Result states

| State | Meaning |
| --- | --- |
| verified | Approved scope was respected and required checks completed successfully. This does not prove semantic correctness. |
| needs_review | Useful result exists, but a check, evidence requirement, or inspection requirement is incomplete. |
| blocked | A policy, approval, provider, workspace, or evidence boundary prevented a required step. |
| failed | A task step failed and no safe complete result is available. |
| cancelled | A user or system stopped the task; completed work remains in the packet. |

Verified must use deterministic gates, not model self-assessment. At minimum:
the approved scope is known; changed paths are within it; required checks
passed; no policy violation occurred; external claims have valid citations or
are marked uncertain; and claimed inspected paths have recorded provenance.
A satisfied gate proves only that specific condition.

## Product workflow

Request
  -> fast read-only exploration
  -> plan + scoped approval
  -> approved change execution
  -> focused verification
  -> Change Packet + reviewer decision

The fast lane handles explanation, exploration, review, and plan drafting. It
is read-only and uses the incremental repository index, bounded task-context
retrieval, and safe evidence cache. The interface shows concrete milestones,
such as inspected paths and selected checks, rather than an unexplained
thinking state.

The change lane begins only after approval of an explicit scope. It applies
existing execution policies, write previews, checkpoints, and command
approvals. It selects focused verification from changed paths and repository
test relationships, then allows broader checks. Every decision feeds the
Change Packet.

## Delivery plan

### Phase 0: validate the problem

- Interview or observe 5-10 target maintainers handling AI-assisted changes.
- Collect 20 representative tasks, including successful, ambiguous, and
  blocked cases.
- Record baseline review time and the questions reviewers repeatedly ask.
- Confirm reviewability, not faster autocomplete or unattended PR generation,
  is the problem worth solving.

**Exit condition:** a defined user segment confirms an evidence-backed review
artifact would change its willingness to use an agent.

### Phase 1: Change Packet read-only MVP

- Define versioned packet models and local SQLite persistence.
- Emit inspection, research, policy, and outcome data already available in the
  agent and session services.
- Render packets in CLI and web UI; export Markdown and JSON.
- Add deterministic result-state gates; do not add a trust score.
- Add fixture-based tests for complete, partial, blocked, failed, and cancelled
  packets.

**Exit condition:** a read-only task produces a packet that identifies inspected
paths, evidence limitations, and open questions without requiring the full
transcript.

### Phase 2: approved-change and verification packets

- Connect plan approval, write previews, checkpoints, command approval, diffs,
  and focused test results to packets.
- Flag or block changes outside approved paths unless the user expands scope.
- Surface safe rollback links where a checkpoint exists.
- Add a reviewer checklist and clear needs-review reasons.

**Exit condition:** an approved change can be reviewed from its packet, diff,
and verification record with no hidden tool action.

### Phase 3: team handoff and integrations

- Export stable Markdown packets suitable for pull-request descriptions.
- Add team-configurable required checks and retention rules.
- Add integrations only if they preserve Forge policy, provenance, approval,
  and output-boundary guarantees.
- Evaluate MCP as a bounded extension mechanism, not a product goal by itself.

**Exit condition:** a team can use packets in its review workflow without a
proprietary Forge hosting service.

### Explicitly deferred

- Generic multi-agent orchestration without a packet or review benefit.
- Unattended code changes or pushes by default.
- A single numerical trust score.
- Claims that citations prove a generated conclusion is correct.
- Mandatory cloud models, hosted storage, or paid search providers.

## Speed strategy

Trust should not make every task slow. Reduce repeated work while retaining
provenance:

- keep incremental repository indexing and task-context selection warm;
- reuse exact inspections and eligible evidence with a reused/fresh label;
- classify tasks early as explain, review, plan, or change;
- select focused checks from changed paths before broader suites;
- run independent safe checks concurrently within resource limits;
- reserve stronger or more expensive models for synthesis and complex changes;
- stream visible milestones and make cancellation immediate.

Latency optimization must not silently skip a required check. A skipped or
timed-out check changes the packet state to needs_review or blocked.

## Measurement and decision gates

Measure with real task samples, not model confidence claims.

| Metric | What it tests |
| --- | --- |
| Median task-completion-to-reviewer-decision time | Whether packets reduce review effort |
| Packet completeness rate | Whether inspection, policy, verification, and risk data are captured |
| Unsupported-claim catch rate | Whether provenance/evidence gates surface invalid claims before review |
| Out-of-scope action rate | Whether policies and approvals constrain execution |
| Focused-check pass rate and later regression rate | Whether verification selection is useful without masking failures |
| User override/abandonment rate | Whether the workflow is too slow or restrictive |

Before promotion, compare at least 20 representative Forge tasks against the
target team's existing review process. Continue only if review decisions become
faster without an increase in missed scope, failed checks, or unsupported
claims.

## Technical fit and boundaries

Forge already has provider-neutral generation, structured tool dispatch,
execution policies, previewed writes, checkpoints, persistent sessions,
repository intelligence, bounded research retrieval, and citation provenance.
The product work should compose these records into one outcome rather than
duplicate their security controls.

The packet is an audit and review aid, not an authorization system, OS sandbox,
semantic verifier, legal-compliance certification, or proof that generated code
is safe. Human review and existing CI remain required.

## Next implementation decision

Do not begin broad MCP or delegated-agent work until Phase 0 identifies the
user and Phase 1 defines the packet schema and result gates. The next technical
artifact should be a small Change Packet data-model proposal covering versioning,
event provenance, sensitive-data redaction, SQLite storage, rendering, and
packet-state calculation.
