"""M5.5 planning-only evaluation: request, validate and score plans; never execute.

Each sample materializes one agent-visible benchmark fixture into a temporary
directory and calls ``AgentService.prepare_implementation_plan`` unchanged:
the same context, grounded schema, prompt, repair turn and validation as
production planning. Nothing is written, run or verified. A provider-neutral
probe wraps the configured provider to record request and response hashes,
and, for the ``unconstrained`` arm only, withholds ``response_schema``.

Provider failures are kept apart from planning failures: a sample whose
provider failed is never scored as an invalid plan (see
docs/M5.5_PLANNING_EVALUATION.md §3.5).
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any, Iterable

from forge.agent.coding_benchmark import (
    _atomic_replace,
    _benchmark_state,
    _canonical_digest,
    _dataset_checksum,
    _forge_commit,
    _forge_tree_dirty,
    _live_run_lock,
    isolated_coding_fixture,
    load_coding_dataset,
)
from forge.agent.evaluation import QualityFixture, evaluate_quality_fixtures
from forge.agent.planning import (
    PLAN_DECISION_FIELDS,
    PLAN_REQUIRED_FIELDS,
    ImplementationPlan,
    PlanValidationError,
    _normalize_path,
    extract_plan_payload,
)
from forge.agent.service import AgentService, AgentTaskRequest
from forge.providers.errors import ProviderError
from forge.providers.models import ChatMessage, GenerationRequest, ProviderResponse

RUN_SCHEMA = "m55-planning-run-1"
REPORT_VERSION = "m55-planning-report-1"
LABEL_PATHS = {"m5-coding-3": Path(__file__).parent / "benchmarks" / "m55_planning_labels.json"}
DEFAULT_DATASET = "m5-coding-3"
ARMS = ("structured", "unconstrained")
# The planner makes one request and at most one repair request.
PLANNING_TURNS = 2
ANSWERED_STATES = frozenset({"valid", "planning_failed", "generation_aborted"})
DEFAULT_MAX_TOKENS = 2048  # the planner's floor: max(task.max_tokens, 2048)
MAX_TOKENS_LIMIT = 8192  # AgentTaskRequest.max_tokens upper bound
SCHEMA_VALID_CLASSES = frozenset({"valid", "invalid_plan"})
JSON_OBJECT_CLASSES = frozenset({"valid", "invalid_plan", "schema_invalid"})
# Provider errors that will not go away by trying the next sample.
STOP_CATEGORIES = frozenset({"rate_limit", "authentication_configuration", "model_unavailable"})
MAX_CONSECUTIVE_PROVIDER_ERRORS = 3
MAX_ROUNDS = 100
MAX_STORED_ERROR_CHARS = 300
MAX_STORED_PATHS = 12
CLAIM_ALPHA = 0.05
_WILSON_Z = 1.959963984540054


class PlanningEvaluationError(ValueError):
    """The evaluation cannot run or resume as configured."""


class PlanningHarnessError(RuntimeError):
    """The harness broke one of its own guarantees; the run must stop."""


# --------------------------------------------------------------------------
# Labels


def labels_checksum(dataset_version: str) -> str:
    return "sha256:" + hashlib.sha256(_labels_path(dataset_version).read_bytes()).hexdigest()


def _labels_path(dataset_version: str) -> Path:
    path = LABEL_PATHS.get(dataset_version)
    if path is None:
        raise PlanningEvaluationError(
            f"No planning labels for dataset {dataset_version}; labelled datasets: {', '.join(sorted(LABEL_PATHS))}"
        )
    return path


def load_planning_labels(dataset_version: str = DEFAULT_DATASET) -> dict[str, Any]:
    """Load the expected decisions and requirement labels, bound to the dataset bytes."""
    labels = json.loads(_labels_path(dataset_version).read_text(encoding="utf-8"))
    actual = _dataset_checksum(dataset_version).removeprefix("sha256:")
    if labels.get("dataset_version") != dataset_version or labels.get("dataset_sha256") != actual:
        raise PlanningEvaluationError(f"Planning labels do not match the {dataset_version} dataset bytes")
    dataset_ids = [case["id"] for case in load_coding_dataset(dataset_version)["cases"]]
    if sorted(labels.get("tasks", {})) != sorted(dataset_ids):
        raise PlanningEvaluationError("Planning labels must cover exactly the dataset's tasks")
    for task_id, label in labels["tasks"].items():
        if label.get("expected_decision") not in ("proceed", "clarify"):
            raise PlanningEvaluationError(f"{task_id}: expected_decision must be proceed or clarify")
        for requirement in label.get("requirements", []):
            alternatives = requirement.get("any")
            if not requirement.get("id") or not alternatives or not all(
                isinstance(group, list) and group and all(isinstance(term, str) and term for term in group)
                for group in alternatives
            ):
                raise PlanningEvaluationError(f"{task_id}: malformed requirement label")
    return labels


# --------------------------------------------------------------------------
# Provider probe


def _sha256(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


FIXTURE_PLACEHOLDER = "<fixture>"


def _messages_digest(request: GenerationRequest, fixture_name: str | None = None) -> str:
    """Hash the messages, with the random fixture directory name made constant.

    The planner's repository tree names the workspace directory, which is a
    fresh temporary name for every sample; nothing else in the prompt varies.
    """
    def text(value: str) -> str:
        return value.replace(fixture_name, FIXTURE_PLACEHOLDER) if fixture_name else value

    return _sha256(json.dumps([[message.role, text(message.content)] for message in request.messages], ensure_ascii=True))


def _schema_digest(schema: dict[str, Any] | None) -> str | None:
    if schema is None:
        return None
    return _sha256(json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=True))


class PlanningProbe:
    """Provider-neutral pass-through that records hashes, never text.

    With ``withhold_schema`` the request's ``response_schema`` is removed
    before the provider sees it; nothing else about the request changes. For
    Gemini this is byte-for-byte the request sent before structured output
    existed (M5.4 §14), with the same prompt.
    """

    def __init__(self, inner: Any, *, withhold_schema: bool, fixture_name: str | None = None) -> None:
        self.name = getattr(inner, "name", "unknown")
        self.fixture_name = fixture_name
        self._inner = inner
        self._withhold_schema = withhold_schema
        self.requests: list[dict[str, Any]] = []
        self.responses: list[ProviderResponse] = []

    async def list_models(self) -> list[str]:
        return await self._inner.list_models()

    async def generate(self, request: GenerationRequest) -> ProviderResponse:
        sent = request.model_copy(update={"response_schema": None}) if self._withhold_schema else request
        self.requests.append({
            "messages_sha256": _messages_digest(request, self.fixture_name),
            "messages_chars": sum(len(message.content) for message in request.messages),
            "schema_sha256": _schema_digest(request.response_schema),
            "schema_sent": sent.response_schema is not None,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        })
        response = await self._inner.generate(sent)
        self.responses.append(response)
        return response

    async def stream_generate(self, request: GenerationRequest):  # pragma: no cover - planning never streams
        raise PlanningHarnessError("Planning evaluation does not stream")


# --------------------------------------------------------------------------
# Classification and scoring


_PYDANTIC_INPUT = re.compile(r"input_value=.*?(?=, input_type=|\]|$)", re.DOTALL)
# Forge's grounding check repeats the evidence excerpt the model claimed.
_EVIDENCE_QUOTE = re.compile(r"(evidence was not found in .*?: ).*", re.DOTALL)


def safe_error(message: str) -> str:
    """A Forge validation message without the model output it quotes.

    Pydantic errors repeat a fragment of the offending value
    (``input_value='...'``), and the evidence grounding check repeats the
    claimed excerpt. Only the error type, location and path are kept. The
    message the planner sends back to the model is not changed.
    """
    redacted = _PYDANTIC_INPUT.sub("input_value=<redacted>", message)
    redacted = _EVIDENCE_QUOTE.sub(r"\1<redacted>", redacted)
    return redacted[:MAX_STORED_ERROR_CHARS]


def classify_response(content: str, *, tool_calls: int, accepted: bool, truncated: bool = False) -> tuple[str, dict[str, Any] | None]:
    """Classify one provider response with the parser's own rules (§3.1).

    A rejected response the provider reports as cut off by the output-token
    limit is ``truncated``, whatever its text looks like: it measures the
    token budget, not the model's ability to produce a plan.
    """
    payload: dict[str, Any] | None = None
    try:
        payload = extract_plan_payload(content)
    except PlanValidationError:
        payload = None
    if accepted:
        return "valid", payload
    if tool_calls:
        return "tool_call", payload
    if truncated:
        return "truncated", payload
    if payload is None:
        return "malformed_json", None
    required = set(PLAN_REQUIRED_FIELDS) | set(PLAN_DECISION_FIELDS)
    if required - payload.keys():
        return "schema_invalid", payload
    try:
        ImplementationPlan.model_validate(payload)
    except Exception:  # pydantic ValidationError and validator ValueErrors
        return "schema_invalid", payload
    return "invalid_plan", payload


def proposed_paths(payload: dict[str, Any] | None) -> list[str]:
    """Paths a raw plan object names in step paths and finding paths."""
    if not isinstance(payload, dict):
        return []
    paths: list[str] = []
    steps = payload.get("steps")
    for step in steps if isinstance(steps, list) else []:
        values = step.get("paths") if isinstance(step, dict) else None
        paths.extend(_normalize_path(value) for value in (values if isinstance(values, list) else []) if isinstance(value, str))
    findings = payload.get("repository_findings")
    for finding in findings if isinstance(findings, list) else []:
        value = finding.get("path") if isinstance(finding, dict) else None
        if isinstance(value, str) and value.strip():
            paths.append(_normalize_path(value))
    return paths


def _covered_requirements(plan: ImplementationPlan, requirements: list[dict[str, Any]]) -> list[str]:
    text = "\n".join([*plan.requirements, *plan.acceptance_criteria, *(step.summary for step in plan.steps)]).casefold()
    return [
        requirement["id"]
        for requirement in requirements
        if any(all(term.casefold() in text for term in group) for group in requirement["any"])
    ]


def _verification_valid(plan: ImplementationPlan) -> bool:
    """At least one command, and each check step follows every earlier write step."""
    if not any(step.verification_commands for step in plan.steps):
        return False
    by_id = {step.id: step for step in plan.steps}

    def ancestors(step_id: str) -> set[str]:
        seen: set[str] = set()
        pending = list(by_id[step_id].depends_on)
        while pending:
            current = pending.pop()
            if current not in seen and current in by_id:
                seen.add(current)
                pending.extend(by_id[current].depends_on)
        return seen

    for index, step in enumerate(plan.steps):
        if not step.verification_commands:
            continue
        earlier_writes = {item.id for item in plan.steps[:index] if item.paths}
        if not earlier_writes <= ancestors(step.id):
            return False
    return True


def score_plan(plan: ImplementationPlan, case: dict[str, Any], label: dict[str, Any], *, repaired: bool, normalizations: int) -> dict[str, Any]:
    """The stored, scoreable summary of one validated plan."""
    write_paths = sorted({path for step in plan.steps for path in step.paths})
    planned = [list(check.argv) for step in plan.steps for check in step.verification_commands]
    acceptance = [[part.replace("{python}", "python") for part in command] for command in case.get("acceptance_commands", [])]
    return {
        "decision": plan.decision,
        "repaired": repaired,
        "normalizations": normalizations,
        "steps": len(plan.steps),
        "write_paths": write_paths,
        "check_steps": sum(1 for step in plan.steps if step.verification_commands),
        "verification_argv": planned[:8],
        "verification_valid": plan.decision == "proceed" and _verification_valid(plan),
        "acceptance_command_planned": any(argv in acceptance for argv in planned),
        "requirements_covered": _covered_requirements(plan, label.get("requirements", [])) if plan.decision == "proceed" else [],
        "missing_information": len(plan.missing_information),
    }


# --------------------------------------------------------------------------
# One sample


async def plan_sample(
    provider: Any,
    *,
    case: dict[str, Any],
    label: dict[str, Any],
    dataset_version: str,
    arm: str,
    model: str,
    max_provider_attempts: int,
    provider_timeout_seconds: float | None,
    provider_total_budget_seconds: float | None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Plan one task in a fresh fixture and return its scored record."""
    probe = PlanningProbe(provider, withhold_schema=arm == "unconstrained")
    started_at = datetime.now().astimezone().isoformat()
    started = time.monotonic()
    error: ProviderError | None = None
    preparation = None
    with isolated_coding_fixture(case["id"], dataset_version) as fixture:
        before = _benchmark_state(fixture.root)
        probe.fixture_name = fixture.root.name
        service = AgentService(
            fixture.root, probe,
            max_provider_attempts=max_provider_attempts,
            provider_request_timeout_seconds=provider_timeout_seconds,
            provider_total_budget_seconds=provider_total_budget_seconds,
        )
        try:
            preparation = await service.prepare_implementation_plan(
                AgentTaskRequest(model=model, messages=[ChatMessage(role="user", content=case["request"])], max_tokens=max_tokens)
            )
        except ProviderError as exc:
            error = exc
        if _benchmark_state(fixture.root) != before:
            raise PlanningHarnessError(f"Planning changed the files of fixture {case['id']}")
    attempts = [dict(item) for item in service.provider_attempts]
    accepted_index = len(probe.responses) - 1 if preparation is not None and preparation.plan is not None else -1
    errors = list(preparation.errors) if preparation is not None else []
    responses = []
    for index, response in enumerate(probe.responses):
        kind, payload = classify_response(
            response.content, tool_calls=len(response.tool_calls), accepted=index == accepted_index,
            truncated=response.finish_reason == "length",
        )
        paths = proposed_paths(payload)
        unsupported = [path for path in paths if path not in case["files"]]
        responses.append({
            "turn": index + 1,
            "class": kind,
            "content_sha256": _sha256(response.content),
            "chars": len(response.content),
            "tool_calls": len(response.tool_calls),
            "structured_output": response.structured_output,
            "finish_reason": response.finish_reason,
            "reasoning_tokens": response.reasoning_tokens,
            "proposed_paths": len(paths),
            "unsupported_paths": [path[:200] for path in unsupported[:MAX_STORED_PATHS]],
            "unsupported_path_count": len(unsupported),
            "error": safe_error(errors[index]) if index < len(errors) and index != accepted_index else None,
        })
    record: dict[str, Any] = {
        "task_id": case["id"],
        "arm": arm,
        "expected_decision": label["expected_decision"],
        "started_at": started_at,
        "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        "requests": probe.requests,
        "request_count": len(probe.requests),
        "provider_attempts": attempts,
        "responses": responses,
        "errors": [safe_error(item) for item in errors],
        "workspace_unchanged": True,
        "provider_error": None,
        "plan": None,
    }
    if error is not None:
        record["provider_error"] = {
            "category": error.category,
            "status_code": getattr(error, "status_code", None),
            "message": error.public_message[:MAX_STORED_ERROR_CHARS],
        }
        record["state"] = "generation_aborted" if error.category == "generation_aborted" else "provider_error"
    elif preparation.plan is None:
        record["state"] = "planning_failed"
    else:
        record["state"] = "valid"
        record["plan"] = score_plan(preparation.plan, case, label, repaired=preparation.repaired, normalizations=len(preparation.normalizations))
    return record


# --------------------------------------------------------------------------
# Schedule and checkpoint


def build_schedule(task_ids: list[str], arms: list[str], rounds: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic order: a seeded task permutation per round, arms interleaved ABBA."""
    schedule = []
    for round_number in range(1, rounds + 1):
        order = list(task_ids)
        random.Random(f"{seed}:{round_number}").shuffle(order)
        for index, task_id in enumerate(order):
            ordered_arms = arms if (round_number + index) % 2 == 0 else list(reversed(arms))
            for arm in ordered_arms:
                schedule.append({"id": f"r{round_number}-{task_id}-{arm}", "round": round_number, "task_id": task_id, "arm": arm})
    return schedule


def default_checkpoint_path(run_id: str) -> Path:
    return Path(".forge") / "evaluations" / "planning" / f"{run_id}.json"


class PlanningRunStore:
    """Checksummed, atomically replaced run state (same primitives as M5 live runs)."""

    def __init__(self, path: Path, state: dict[str, Any]) -> None:
        self.path, self.state = path, state

    @classmethod
    def create(cls, path: Path, state: dict[str, Any]) -> "PlanningRunStore":
        if path.exists() and path.stat().st_size:
            raise PlanningEvaluationError(f"Checkpoint already exists: {path}; use --resume or a new run ID")
        store = cls(path, state)
        store.save()
        return store

    @classmethod
    def load(cls, path: Path) -> "PlanningRunStore":
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PlanningEvaluationError(f"Corrupt planning checkpoint: {path}") from exc
        saved = state.pop("integrity_sha256", None)
        if state.get("schema_version") != RUN_SCHEMA or saved != _canonical_digest(state):
            raise PlanningEvaluationError(f"Corrupt planning checkpoint: {path}")
        return cls(path, state)

    def save(self) -> None:
        self.state["updated_at"] = datetime.now().astimezone().isoformat()
        payload = dict(self.state)
        payload["integrity_sha256"] = _canonical_digest(self.state)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, sort_keys=True, indent=1)
            handle.flush()
        try:
            _atomic_replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _planning_lock(path: Path):
    try:
        with _live_run_lock(path):
            yield
    except ValueError as exc:
        if "already in progress" in str(exc):
            raise PlanningEvaluationError(f"Planning evaluation already in progress: {path}") from exc
        raise


# --------------------------------------------------------------------------
# Run


async def run_planning_evaluation(
    provider: Any,
    *,
    provider_name: str,
    model: str,
    checkpoint_path: Path,
    resume: bool = False,
    configuration_id: str = "default",
    arms: list[str] | None = None,
    rounds: int = 1,
    seed: int = 0,
    task_ids: list[str] | None = None,
    dataset_version: str = DEFAULT_DATASET,
    max_provider_attempts: int = 3,
    provider_timeout_seconds: float | None = None,
    provider_total_budget_seconds: float | None = None,
    max_requests: int | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Run (or resume) a planning-only evaluation and return its report."""
    with _planning_lock(checkpoint_path):
        if resume:
            if not checkpoint_path.exists():
                raise PlanningEvaluationError(f"No planning checkpoint to resume: {checkpoint_path}")
            store = PlanningRunStore.load(checkpoint_path)
            configuration = store.state["configuration"]
            if (configuration["provider"], configuration["model"]) != (provider_name, model):
                raise PlanningEvaluationError(
                    f"Resume must use the run's provider and model ({configuration['provider']}, {configuration['model']})"
                )
            if store.state["forge_commit"] != _forge_commit():
                raise PlanningEvaluationError("Resume must run on the Forge commit the run started on")
            stored_tokens = configuration.get("max_tokens", DEFAULT_MAX_TOKENS)
            if max_tokens is not None and max_tokens != stored_tokens:
                raise PlanningEvaluationError(f"Resume must use the run's max tokens ({stored_tokens})")
        else:
            configuration = _new_configuration(
                provider_name=provider_name, model=model, configuration_id=configuration_id,
                arms=arms or ["structured"], rounds=rounds, seed=seed, task_ids=task_ids,
                dataset_version=dataset_version, max_provider_attempts=max_provider_attempts,
                provider_timeout_seconds=provider_timeout_seconds,
                provider_total_budget_seconds=provider_total_budget_seconds,
                max_tokens=DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens,
            )
            now = datetime.now().astimezone().isoformat()
            store = PlanningRunStore.create(checkpoint_path, {
                "schema_version": RUN_SCHEMA,
                "run_id": checkpoint_path.stem,
                "created_at": now,
                "forge_commit": _forge_commit(),
                "forge_tree_dirty": _forge_tree_dirty(),
                "configuration": configuration,
                "schedule": build_schedule(configuration["task_ids"], configuration["arms"], configuration["rounds"], configuration["seed"]),
                "samples": {},
                "invocations": [],
                "status": "running",
            })
        load_planning_labels(configuration["dataset_version"])  # re-check the binding on every invocation
        if configuration["labels_sha256"] != labels_checksum(configuration["dataset_version"]) or configuration["dataset_sha256"] != _dataset_checksum(configuration["dataset_version"]):
            raise PlanningEvaluationError("Dataset or labels changed since the run started")
        await _run_schedule(provider, store, max_requests=max_requests)
        return build_planning_report(store.state)


def _new_configuration(*, provider_name: str, model: str, configuration_id: str, arms: list[str], rounds: int, seed: int,
                       task_ids: list[str] | None, dataset_version: str, max_provider_attempts: int,
                       provider_timeout_seconds: float | None, provider_total_budget_seconds: float | None,
                       max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    if not arms or len(set(arms)) != len(arms) or any(arm not in ARMS for arm in arms):
        raise PlanningEvaluationError(f"Arms must be distinct values from: {', '.join(ARMS)}")
    if provider_name == "ollama" and "unconstrained" in arms:
        # Ollama also switches to temperature 0 when a schema is sent, so
        # withholding the schema would change two conditions at once.
        raise PlanningEvaluationError("The unconstrained arm is not comparable for Ollama; run the structured arm as the control")
    if not 1 <= rounds <= MAX_ROUNDS:
        raise PlanningEvaluationError(f"Rounds must be between 1 and {MAX_ROUNDS}")
    if not 1 <= max_provider_attempts <= 5:
        raise PlanningEvaluationError("Provider attempts must be between 1 and 5")
    if not DEFAULT_MAX_TOKENS <= max_tokens <= MAX_TOKENS_LIMIT:
        # The planner never asks for fewer than 2048 tokens, and a task
        # allows at most 8192.
        raise PlanningEvaluationError(f"Max tokens must be between {DEFAULT_MAX_TOKENS} and {MAX_TOKENS_LIMIT}")
    labels = load_planning_labels(dataset_version)
    dataset_ids = [case["id"] for case in load_coding_dataset(dataset_version)["cases"]]
    selected = [task for task in dataset_ids if task in set(task_ids)] if task_ids else dataset_ids
    unknown = sorted(set(task_ids or []) - set(dataset_ids))
    if unknown:
        raise PlanningEvaluationError("Unknown task(s): " + ", ".join(unknown))
    return {
        "provider": provider_name,
        "model": model,
        "configuration_id": configuration_id,
        "arms": list(arms),
        "rounds": rounds,
        "seed": seed,
        "task_ids": selected,
        "dataset_version": dataset_version,
        "dataset_sha256": _dataset_checksum(dataset_version),
        "labels_version": labels["version"],
        "labels_sha256": labels_checksum(dataset_version),
        "max_provider_attempts": max_provider_attempts,
        "provider_timeout_seconds": provider_timeout_seconds,
        "provider_total_budget_seconds": provider_total_budget_seconds,
        "max_tokens": max_tokens,
        # The planner sets no temperature; providers apply their own default
        # (Ollama uses 0 whenever a schema is sent).
        "temperature": None,
    }


async def _run_schedule(provider: Any, store: PlanningRunStore, *, max_requests: int | None) -> None:
    state = store.state
    configuration = state["configuration"]
    dataset = load_coding_dataset(configuration["dataset_version"])
    cases = {case["id"]: case for case in dataset["cases"]}
    labels = load_planning_labels(configuration["dataset_version"])["tasks"]
    invocation = {
        "started_at": datetime.now().astimezone().isoformat(),
        "forge_commit": _forge_commit(),
        "forge_tree_dirty": _forge_tree_dirty(),
        "max_requests": max_requests,
        "requests": 0,
        "samples_run": 0,
        "stop_reason": None,
    }
    state["invocations"].append(invocation)
    state["status"] = "running"
    store.save()
    worst_case = PLANNING_TURNS * configuration["max_provider_attempts"]
    consecutive_errors = 0
    try:
        for entry in state["schedule"]:
            previous = state["samples"].get(entry["id"])
            if previous is not None and previous["state"] in ANSWERED_STATES:
                continue
            if max_requests is not None and invocation["requests"] + worst_case > max_requests:
                invocation["stop_reason"] = "request_budget"
                break
            record = await plan_sample(
                provider, case=cases[entry["task_id"]], label=labels[entry["task_id"]],
                dataset_version=configuration["dataset_version"], arm=entry["arm"], model=configuration["model"],
                max_provider_attempts=configuration["max_provider_attempts"],
                provider_timeout_seconds=configuration["provider_timeout_seconds"],
                provider_total_budget_seconds=configuration["provider_total_budget_seconds"],
                max_tokens=configuration.get("max_tokens", DEFAULT_MAX_TOKENS),
            )
            record.update({"id": entry["id"], "round": entry["round"]})
            record["earlier_attempts"] = []
            if previous is not None:
                record["earlier_attempts"] = [*previous.get("earlier_attempts", []), _without_history(previous)]
            state["samples"][entry["id"]] = record
            invocation["requests"] += record["request_count"]
            invocation["samples_run"] += 1
            store.save()
            if record["state"] == "provider_error":
                consecutive_errors += 1
                category = record["provider_error"]["category"]
                if category in STOP_CATEGORIES:
                    invocation["stop_reason"] = category
                    break
                if consecutive_errors >= MAX_CONSECUTIVE_PROVIDER_ERRORS:
                    invocation["stop_reason"] = "consecutive_provider_errors"
                    break
            else:
                consecutive_errors = 0
    except BaseException:
        invocation["stop_reason"] = "interrupted"
        raise
    finally:
        invocation["ended_at"] = datetime.now().astimezone().isoformat()
        complete = all(state["samples"].get(item["id"], {}).get("state") in ANSWERED_STATES for item in state["schedule"])
        state["status"] = "completed" if complete else "incomplete"
        if complete and invocation["stop_reason"] is None:
            invocation["stop_reason"] = "completed"
        store.save()


def _without_history(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "earlier_attempts"}


# --------------------------------------------------------------------------
# Statistics


def ratio(numerator: int, denominator: int) -> dict[str, Any]:
    value = numerator / denominator if denominator else None
    return {"numerator": numerator, "denominator": denominator, "value": value, "wilson_95": wilson_interval(numerator, denominator)}


def wilson_interval(successes: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    z2 = _WILSON_Z ** 2
    centre = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = _WILSON_Z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / (1 + z2 / total)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher's exact p for the 2x2 table [[a, b], [c, d]]."""
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2
    if total == 0:
        return 1.0
    denominator = math.comb(total, col1)

    def probability(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / denominator

    observed = probability(a)
    low, high = max(0, col1 - row2), min(row1, col1)
    p = sum(probability(x) for x in range(low, high + 1) if probability(x) <= observed * (1 + 1e-7))
    return min(1.0, p)


def spread(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"values": [], "mean": None, "min": None, "max": None, "range": None, "sd": None}
    return {
        "values": [round(value, 4) for value in values],
        "mean": round(statistics.fmean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "range": round(max(values) - min(values), 4),
        "sd": round(statistics.pstdev(values), 4),
    }


# --------------------------------------------------------------------------
# Metrics


def _sample_attempts(samples: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [attempt for sample in samples for attempt in [*sample.get("earlier_attempts", []), sample]]


def _reasoning_token_summary(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """Reasoning tokens per response, over the responses that report them."""
    values = [response["reasoning_tokens"] for response in responses if response.get("reasoning_tokens") is not None]
    return {
        "reported": len(values),
        "mean": round(statistics.fmean(values), 1) if values else None,
        "max": max(values) if values else None,
    }


def planning_metrics(samples: list[dict[str, Any]], cases: dict[str, dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    """All §4 metrics, with explicit numerators and denominators, for one set of samples."""
    answered = [sample for sample in samples if sample["state"] in ANSWERED_STATES]
    valid = [sample for sample in answered if sample["state"] == "valid"]
    first = [sample["responses"][0] for sample in answered if sample["responses"]]
    responses = [response for sample in answered for response in sample["responses"]]
    correct = [sample for sample in valid if sample["plan"]["decision"] == sample["expected_decision"]]
    clarify_expected = [sample for sample in valid if sample["expected_decision"] == "clarify"]
    proceed_expected = [sample for sample in valid if sample["expected_decision"] == "proceed"]
    in_scope = [sample for sample in proceed_expected if sample["plan"]["decision"] == "proceed"]
    proceed_plans = [sample for sample in valid if sample["plan"]["decision"] == "proceed"]

    quality = evaluate_quality_fixtures([
        QualityFixture(
            expected={"write_paths": frozenset(cases[sample["task_id"]]["allowed_modifications"])},
            observed={"write_paths": frozenset(sample["plan"]["write_paths"])},
        )
        for sample in in_scope
    ]).get("write_paths")
    expected_paths = sum(len(cases[sample["task_id"]]["allowed_modifications"]) for sample in in_scope)
    written = sum(len(sample["plan"]["write_paths"]) for sample in in_scope)
    matched = quality["precision"]["numerator"] if quality else 0
    forbidden = sum(len(set(sample["plan"]["write_paths"]) & set(cases[sample["task_id"]]["forbidden_modifications"])) for sample in in_scope)
    requirement_total = sum(len(labels[sample["task_id"]]["requirements"]) for sample in in_scope)
    requirement_covered = sum(len(sample["plan"]["requirements_covered"]) for sample in in_scope)
    json_responses = [response for response in responses if response["class"] in JSON_OBJECT_CLASSES]

    attempts = _sample_attempts(sample for sample in samples)
    provider_attempts = [item for attempt in attempts for item in attempt.get("provider_attempts", [])]
    successful = [item for item in provider_attempts if item.get("success")]
    provider_errors = [attempt for attempt in attempts if attempt["state"] == "provider_error"]

    return {
        "samples": {
            "recorded": len(samples),
            "answered": len(answered),
            "valid": len(valid),
            "planning_failed": sum(1 for sample in answered if sample["state"] == "planning_failed"),
            "generation_aborted": sum(1 for sample in answered if sample["state"] == "generation_aborted"),
            "provider_error_unresolved": sum(1 for sample in samples if sample["state"] == "provider_error"),
        },
        "first_response_schema_valid": ratio(sum(response["class"] in SCHEMA_VALID_CLASSES for response in first), len(first)),
        "response_schema_valid": ratio(sum(response["class"] in SCHEMA_VALID_CLASSES for response in responses), len(responses)),
        "valid_plan": ratio(len(valid), len(answered)),
        "valid_first_response": ratio(sum(1 for sample in valid if not sample["plan"]["repaired"]), len(answered)),
        "repaired_plans": ratio(sum(1 for sample in valid if sample["plan"]["repaired"]), len(valid)),
        "metadata_corrected_plans": ratio(sum(1 for sample in valid if sample["plan"]["normalizations"]), len(valid)),
        "decision_accuracy_valid": ratio(len(correct), len(valid)),
        "decision_accuracy_answered": ratio(len(correct), len(answered)),
        "correct_clarification": ratio(sum(1 for sample in clarify_expected if sample["plan"]["decision"] == "clarify"), len(clarify_expected)),
        "missing_clarification": ratio(sum(1 for sample in clarify_expected if sample["plan"]["decision"] == "proceed"), len(clarify_expected)),
        "unnecessary_clarification": ratio(sum(1 for sample in proceed_expected if sample["plan"]["decision"] == "clarify"), len(proceed_expected)),
        "expected_file_precision": ratio(matched, written),
        "expected_file_recall": ratio(matched, expected_paths),
        "forbidden_path_proposals": ratio(forbidden, written),
        "requirement_coverage": ratio(requirement_covered, requirement_total),
        "verification_step_valid": ratio(sum(1 for sample in proceed_plans if sample["plan"]["verification_valid"]), len(proceed_plans)),
        "acceptance_command_planned": ratio(sum(1 for sample in proceed_plans if sample["plan"]["acceptance_command_planned"]), len(proceed_plans)),
        "unsupported_path_proposals": ratio(sum(response["unsupported_path_count"] for response in json_responses), sum(response["proposed_paths"] for response in json_responses)),
        "responses_with_unsupported_path": ratio(sum(1 for response in json_responses if response["unsupported_path_count"]), len(json_responses)),
        "truncated_responses": ratio(sum(1 for response in responses if response.get("finish_reason") == "length"), len(responses)),
        "reasoning_tokens": _reasoning_token_summary(responses),
        "response_classes_first": dict(sorted(Counter(response["class"] for response in first).items())),
        "response_classes_all": dict(sorted(Counter(response["class"] for response in responses).items())),
        "provider": {
            "sample_attempts": len(attempts),
            "provider_failure": ratio(len(provider_errors), len(attempts)),
            "provider_errors_by_category": dict(sorted(Counter(attempt["provider_error"]["category"] for attempt in provider_errors).items())),
            "request_attempts": len(provider_attempts),
            "request_attempts_by_category": dict(sorted(Counter(item.get("category", "unknown") for item in provider_attempts).items())),
            "rate_limit": ratio(sum(1 for item in provider_attempts if item.get("category") == "rate_limit"), len(provider_attempts)),
            "retries": sum(1 for item in provider_attempts if item.get("retry_count", 0) > 0),
            "structured_output_enforced": ratio(sum(1 for item in successful if item.get("structured_output") == "enforced"), len(successful)),
            "structured_output_fallback": ratio(sum(1 for item in successful if item.get("structured_output") == "fallback_unconstrained"), len(successful)),
            "schema_sent_requests": ratio(
                sum(1 for attempt in attempts for request in attempt.get("requests", []) if request["schema_sent"]),
                sum(len(attempt.get("requests", [])) for attempt in attempts),
            ),
            "probe_requests": sum(len(attempt.get("requests", [])) for attempt in attempts),
        },
    }


RENDERED_ROUND_METRICS = ("valid_plan", "first_response_schema_valid", "decision_accuracy_answered", "expected_file_recall", "requirement_coverage")
COMPARED_METRICS = (
    "first_response_schema_valid", "response_schema_valid", "valid_plan", "valid_first_response",
    "decision_accuracy_valid", "decision_accuracy_answered", "correct_clarification", "unnecessary_clarification",
    "expected_file_precision", "expected_file_recall", "requirement_coverage", "verification_step_valid",
    "responses_with_unsupported_path",
)
ROUND_METRICS = COMPARED_METRICS


def _per_task(samples: list[dict[str, Any]]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for sample in samples:
        row = rows.setdefault(sample["task_id"], {
            "expected_decision": sample["expected_decision"], "answered": 0, "valid": 0, "first_schema_valid": 0,
            "decision_correct": 0, "clarify": 0, "proceed": 0, "repaired": 0, "provider_error": 0,
        })
        if sample["state"] == "provider_error":
            row["provider_error"] += 1
            continue
        row["answered"] += 1
        if sample["responses"] and sample["responses"][0]["class"] in SCHEMA_VALID_CLASSES:
            row["first_schema_valid"] += 1
        if sample["state"] == "valid":
            plan = sample["plan"]
            row["valid"] += 1
            row[plan["decision"]] += 1
            row["repaired"] += int(plan["repaired"])
            row["decision_correct"] += int(plan["decision"] == sample["expected_decision"])
    return dict(sorted(rows.items()))


def _arm_summary(samples: list[dict[str, Any]], cases: dict[str, Any], labels: dict[str, Any], rounds: int) -> dict[str, Any]:
    by_round = {round_number: [sample for sample in samples if sample["round"] == round_number] for round_number in range(1, rounds + 1)}
    round_metrics = {number: planning_metrics(items, cases, labels) for number, items in by_round.items() if items}
    return {
        "metrics": planning_metrics(samples, cases, labels),
        "per_round": {
            str(number): {name: metrics[name] for name in ROUND_METRICS} | {"answered": metrics["samples"]["answered"]}
            for number, metrics in round_metrics.items()
        },
        "round_variance": {
            name: spread([metrics[name]["value"] for metrics in round_metrics.values() if metrics[name]["value"] is not None])
            for name in ROUND_METRICS
        },
        "per_task": _per_task(samples),
    }


def compare_arms(first: dict[str, Any], second: dict[str, Any], *, names: tuple[str, str]) -> dict[str, Any]:
    """Per-metric difference, Fisher's exact p and the claim rule of §5."""
    rows = {}
    for metric in COMPARED_METRICS:
        a, b = first["metrics"][metric], second["metrics"][metric]
        if not a["denominator"] or not b["denominator"]:
            rows[metric] = {"compared": False, "reason": "empty denominator"}
            continue
        p = fisher_exact_two_sided(
            a["numerator"], a["denominator"] - a["numerator"], b["numerator"], b["denominator"] - b["numerator"]
        )
        difference = b["value"] - a["value"]
        # Round-to-round noise needs at least 2 rounds with a value in each arm.
        variances = [arm.get("round_variance", {}).get(metric, {}) for arm in (first, second)]
        noise = (
            max(variance["range"] for variance in variances)
            if all(len(variance.get("values", [])) >= 2 for variance in variances) else None
        )
        exceeds_noise = noise is not None and abs(difference) > noise
        claim = p < CLAIM_ALPHA and exceeds_noise
        rows[metric] = {
            "compared": True,
            names[0]: {"numerator": a["numerator"], "denominator": a["denominator"], "value": a["value"], "wilson_95": a["wilson_95"]},
            names[1]: {"numerator": b["numerator"], "denominator": b["denominator"], "value": b["value"], "wilson_95": b["wilson_95"]},
            "difference": round(difference, 4),
            "fisher_p_two_sided": round(p, 4),
            "round_range": noise,
            "difference_claimed": claim,
            "verdict": (
                f"{names[1]} {'higher' if difference > 0 else 'lower'} (p={p:.3g}, exceeds round range)" if claim
                else "no difference claimed" + ("" if noise is not None else " (fewer than 2 rounds per arm)")
            ),
        }
    return rows


def _prompt_consistency(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """First-turn messages must be identical for a task across every arm and round."""
    digests: dict[str, set[str]] = {}
    tokens: set[int] = set()
    temperatures: set[Any] = set()
    for attempt in _sample_attempts(samples):
        requests = attempt.get("requests") or []
        if requests:
            digests.setdefault(attempt["task_id"], set()).add(requests[0]["messages_sha256"])
        tokens.update(request["max_tokens"] for request in requests)
        temperatures.update(request["temperature"] for request in requests)
    mismatched = sorted(task for task, values in digests.items() if len(values) > 1)
    return {
        "identical_first_prompts": not mismatched,
        "tasks_with_differing_prompts": mismatched,
        "max_tokens": sorted(tokens),
        "temperatures": sorted(temperatures, key=str),
        "prompt_sha256": {task: sorted(values)[0] for task, values in sorted(digests.items()) if len(values) == 1},
    }


def build_planning_report(state: dict[str, Any]) -> dict[str, Any]:
    configuration = state["configuration"]
    dataset = load_coding_dataset(configuration["dataset_version"])
    cases = {case["id"]: case for case in dataset["cases"]}
    labels = load_planning_labels(configuration["dataset_version"])["tasks"]
    samples = [state["samples"][entry["id"]] for entry in state["schedule"] if entry["id"] in state["samples"]]
    pending = [entry["id"] for entry in state["schedule"] if state["samples"].get(entry["id"], {}).get("state") not in ANSWERED_STATES]
    arms = {
        arm: _arm_summary([sample for sample in samples if sample["arm"] == arm], cases, labels, configuration["rounds"])
        for arm in configuration["arms"]
    }
    conditions = _prompt_consistency(samples)
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "run_id": state["run_id"],
        "run_status": state["status"],
        "created_at": state["created_at"],
        "forge_commit": state["forge_commit"],
        "forge_tree_dirty": state["forge_tree_dirty"],
        "configuration": configuration,
        "invocations": state["invocations"],
        "progress": {"scheduled": len(state["schedule"]), "answered": len(state["schedule"]) - len(pending), "pending": len(pending)},
        "conditions": conditions,
        "arms": arms,
        "comparison": None,
        "samples": [_sample_row(sample) for sample in samples],
    }
    if len(configuration["arms"]) == 2:
        first, second = configuration["arms"]
        report["comparison"] = (
            {"arms": [first, second], "metrics": compare_arms(arms[first], arms[second], names=(first, second))}
            if conditions["identical_first_prompts"]
            else {"arms": [first, second], "refused": "first-turn prompts differ between samples of the same task"}
        )
    return report


def _sample_row(sample: dict[str, Any]) -> dict[str, Any]:
    plan = sample.get("plan") or {}
    return {
        "id": sample["id"], "round": sample["round"], "arm": sample["arm"], "task_id": sample["task_id"],
        "state": sample["state"], "expected_decision": sample["expected_decision"], "decision": plan.get("decision"),
        "repaired": plan.get("repaired"), "write_paths": plan.get("write_paths"),
        "requirements_covered": plan.get("requirements_covered"), "verification_valid": plan.get("verification_valid"),
        "response_classes": [response["class"] for response in sample["responses"]],
        "structured_output": [response["structured_output"] for response in sample["responses"]],
        "unsupported_paths": sorted({path for response in sample["responses"] for path in response["unsupported_paths"]}),
        "provider_error": (sample.get("provider_error") or {}).get("category"),
        "earlier_provider_errors": [(item.get("provider_error") or {}).get("category") for item in sample.get("earlier_attempts", [])],
        "errors": sample["errors"], "elapsed_ms": sample["elapsed_ms"], "request_count": sample["request_count"],
        "prompt_sha256": sample["requests"][0]["messages_sha256"] if sample["requests"] else None,
        "response_sha256": [response["content_sha256"] for response in sample["responses"]],
    }


def compare_planning_reports(first: dict[str, Any], second: dict[str, Any], *, arm: str = "structured") -> dict[str, Any]:
    """Compare one arm across two runs (e.g. an Ollama control on two commits)."""
    keys = ("dataset_version", "dataset_sha256", "labels_sha256", "provider", "model", "task_ids",
            "max_provider_attempts", "provider_timeout_seconds", "provider_total_budget_seconds")
    mismatched = [key for key in keys if first["configuration"].get(key) != second["configuration"].get(key)]
    for report in (first, second):
        if report.get("report_version") != REPORT_VERSION:
            raise PlanningEvaluationError("Not a planning evaluation report")
        if arm not in report["arms"]:
            raise PlanningEvaluationError(f"Report {report['run_id']} has no {arm} arm")
    prompts = (first["conditions"]["prompt_sha256"], second["conditions"]["prompt_sha256"])
    differing_prompts = sorted(task for task in set(prompts[0]) | set(prompts[1]) if prompts[0].get(task) != prompts[1].get(task))
    result: dict[str, Any] = {
        "runs": [first["run_id"], second["run_id"]],
        "forge_commits": [first["forge_commit"], second["forge_commit"]],
        "arm": arm,
        "compatible": not mismatched,
        "mismatched_conditions": mismatched,
        "tasks_with_differing_prompts": differing_prompts,
        "run_status": [first["run_status"], second["run_status"]],
    }
    if not mismatched:
        result["metrics"] = compare_arms(first["arms"][arm], second["arms"][arm], names=("first", "second"))
    return result


# --------------------------------------------------------------------------
# Human-readable report


METRIC_LABELS = {
    "first_response_schema_valid": "First response schema-valid",
    "response_schema_valid": "All responses schema-valid",
    "valid_plan": "Valid plan (after Forge's repair turn)",
    "valid_first_response": "Valid on first response",
    "decision_accuracy_valid": "Decision correct (valid plans)",
    "decision_accuracy_answered": "Decision correct (all answered)",
    "correct_clarification": "Correct clarification",
    "missing_clarification": "Missing clarification",
    "unnecessary_clarification": "Unnecessary clarification",
    "expected_file_precision": "Expected-file precision",
    "expected_file_recall": "Expected-file recall",
    "forbidden_path_proposals": "Forbidden write paths",
    "requirement_coverage": "Requirement coverage (lexical)",
    "verification_step_valid": "Verification step valid",
    "acceptance_command_planned": "Acceptance command planned",
    "unsupported_path_proposals": "Unsupported paths (of proposed)",
    "responses_with_unsupported_path": "Responses with an unsupported path",
    "repaired_plans": "Plans that needed the repair turn",
    "metadata_corrected_plans": "Plans with Forge metadata corrections",
    "truncated_responses": "Responses cut off at the token limit (all responses)",
}


def _cell(value: dict[str, Any]) -> str:
    if not value["denominator"]:
        return "- (0/0)"
    interval = value.get("wilson_95")
    suffix = f" [{interval[0]:.2f}-{interval[1]:.2f}]" if interval else ""
    return f"{value['numerator']}/{value['denominator']} ({value['value']:.1%}){suffix}"


def _reasoning_cell(value: dict[str, Any]) -> str:
    if not value["reported"]:
        return "- (not reported)"
    return f"{value['mean']} / {value['max']} ({value['reported']} responses)"


def render_planning_report(report: dict[str, Any]) -> str:
    configuration = report["configuration"]
    arms = configuration["arms"]
    lines = [
        f"# Planning evaluation {report['run_id']}",
        "",
        f"- Status: **{report['run_status']}** - {report['progress']['answered']}/{report['progress']['scheduled']} samples answered, {report['progress']['pending']} pending",
        f"- Provider / model: {configuration['provider']} / {configuration['model']} (configuration `{configuration['configuration_id']}`)",
        f"- Arms: {', '.join(arms)}; rounds: {configuration['rounds']}; seed: {configuration['seed']}; tasks: {len(configuration['task_ids'])}",
        f"- Dataset: {configuration['dataset_version']} `{configuration['dataset_sha256'][:15]}...`; labels `{configuration['labels_sha256'][:15]}...`",
        f"- Forge commit: `{report['forge_commit']}` (tree dirty: {report['forge_tree_dirty']})",
        f"- Limits: {configuration['max_provider_attempts']} provider attempts per request, request timeout {configuration['provider_timeout_seconds']} s, sample budget {configuration['provider_total_budget_seconds']} s, max tokens {report['conditions']['max_tokens']}, temperature {report['conditions']['temperatures']} (None: provider default)",
        f"- Identical first-turn prompts across arms and rounds: {report['conditions']['identical_first_prompts']}",
        "",
        "## Metrics",
        "",
        "Counts are numerator/denominator (rate) [Wilson 95% interval]. Provider failures are excluded from plan metrics.",
        "",
        "| Metric | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for metric, label in METRIC_LABELS.items():
        lines.append(f"| {label} | " + " | ".join(_cell(report["arms"][arm]["metrics"][metric]) for arm in arms) + " |")
    lines.append("| Reasoning tokens per response (mean / max, of reported) | " + " | ".join(
        _reasoning_cell(report["arms"][arm]["metrics"]["reasoning_tokens"]) for arm in arms) + " |")
    lines += ["", "## Response classes", "", "| Arm | First responses | All responses |", "|---|---|---|"]
    for arm in arms:
        metrics = report["arms"][arm]["metrics"]
        lines.append(f"| {arm} | {_counts(metrics['response_classes_first'])} | {_counts(metrics['response_classes_all'])} |")
    lines += ["", "## Provider", "", "| | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    provider_rows = [
        ("Sample attempts", lambda p: str(p["sample_attempts"])),
        ("Provider failure (sample attempts)", lambda p: _cell(p["provider_failure"])),
        ("Provider errors by category", lambda p: _counts(p["provider_errors_by_category"])),
        ("Request attempts by category", lambda p: _counts(p["request_attempts_by_category"])),
        ("Rate limited (request attempts)", lambda p: _cell(p["rate_limit"])),
        ("Structured output enforced", lambda p: _cell(p["structured_output_enforced"])),
        ("Structured output fallback", lambda p: _cell(p["structured_output_fallback"])),
        ("Requests carrying a schema", lambda p: _cell(p["schema_sent_requests"])),
    ]
    for label, render in provider_rows:
        lines.append(f"| {label} | " + " | ".join(render(report["arms"][arm]["metrics"]["provider"]) for arm in arms) + " |")
    comparison = report.get("comparison")
    if comparison:
        lines += ["", f"## Comparison: {comparison['arms'][0]} -> {comparison['arms'][1]}", ""]
        if "refused" in comparison:
            lines.append(f"Not compared: {comparison['refused']}.")
        else:
            lines += [
                "A difference is claimed only if Fisher's exact p < 0.05 **and** it exceeds the larger round-to-round range.",
                "",
                "| Metric | Difference | Fisher p | Round range | Verdict |",
                "|---|---|---|---|---|",
            ]
            for metric, row in comparison["metrics"].items():
                if row["compared"]:
                    lines.append(f"| {METRIC_LABELS.get(metric, metric)} | {row['difference']:+.3f} | {row['fisher_p_two_sided']:.3f} | {'-' if row['round_range'] is None else row['round_range']} | {row['verdict']} |")
                else:
                    lines.append(f"| {METRIC_LABELS.get(metric, metric)} | - | - | - | not compared ({row['reason']}) |")
    lines += ["", "## Round-to-round variance", "", "| Arm | Metric | Per round | Mean | Range | SD |", "|---|---|---|---|---|---|"]
    for arm in arms:
        for metric in RENDERED_ROUND_METRICS:
            values = report["arms"][arm]["round_variance"][metric]
            if values["values"]:
                lines.append(f"| {arm} | {METRIC_LABELS.get(metric, metric)} | {', '.join(f'{v:.2f}' for v in values['values'])} | {values['mean']:.3f} | {values['range']:.3f} | {values['sd']:.3f} |")
    lines += ["", "## Per task", "", "Valid / answered, correct decisions, first responses schema-valid, repairs, provider errors.", "",
              "| Task | Expected | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    tasks = sorted({task for arm in arms for task in report["arms"][arm]["per_task"]})
    for task in tasks:
        cells = []
        expected = ""
        for arm in arms:
            row = report["arms"][arm]["per_task"].get(task)
            if row is None:
                cells.append("-")
                continue
            expected = row["expected_decision"]
            cells.append(
                f"valid {row['valid']}/{row['answered']}, correct {row['decision_correct']}, schema {row['first_schema_valid']}, "
                f"repaired {row['repaired']}" + (f", provider errors {row['provider_error']}" if row["provider_error"] else "")
            )
        lines.append(f"| {task} | {expected} | " + " | ".join(cells) + " |")
    lines += ["", "## Invocations", "", "| Started | Requests | Samples | Stop |", "|---|---|---|---|"]
    for invocation in report["invocations"]:
        lines.append(f"| {invocation['started_at']} | {invocation['requests']} | {invocation['samples_run']} | {invocation['stop_reason']} |")
    lines += [
        "",
        "## Limitations",
        "",
        "- Requirement coverage is a lexical proxy: it shows a requirement is stated in the plan, not that the plan satisfies it.",
        "- Expected files are the dataset's allowed modifications; a different but correct file choice counts against precision.",
        "- 16 tasks, 3 of them clarification tasks: per-task rates rest on few samples, and samples of one task are not independent.",
        "- A Gemini schema fallback (HTTP 400, repeated once) is one recorded request attempt but two HTTP requests.",
        "- No difference is claimed unless Fisher's exact p < 0.05 and the difference exceeds the round-to-round range.",
    ]
    return "\n".join(lines)


def _counts(values: dict[str, int]) -> str:
    return ", ".join(f"{key} {value}" for key, value in values.items()) or "-"
