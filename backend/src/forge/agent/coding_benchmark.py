"""Safe, deterministic evaluation of Forge M5 coding fixtures.

This module evaluates materialized repository state, never model prose.
Fixture commands are trusted dataset data; candidate attempts cannot provide commands.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
from datetime import datetime
import json
import hashlib
import os
import re
from pathlib import Path, PurePath, PureWindowsPath
import subprocess
import sys
import tempfile
import time
import threading
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

DATASET_PATH = Path(__file__).parent / "benchmarks" / "m5_coding.json"
RECORD_VERSION = "m5-attempt-1"
DEFAULT_COMMAND_TIMEOUT_SECONDS = 15.0
MAX_COMMAND_OUTPUT_BYTES = 64 * 1024
_ACTIVE_FIXTURES: dict[int, "_IsolatedFixture"] = {}
RECOVERY_REFERENCE_CASES = frozenset({"small_feature"})
CommandStatus = Literal["passed", "failed", "timed_out", "not_executed", "start_failed"]


class BenchmarkSafetyError(ValueError):
    """Candidate data cannot be safely materialized into a fixture."""


def _safe_relative_path(value: str) -> Path:
    """Validate a portable fixture path before touching the filesystem."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise BenchmarkSafetyError("Candidate path must be a non-empty relative path")
    native, windows = Path(value), PureWindowsPath(value)
    parts = PurePath(value.replace("\\", "/")).parts
    if native.is_absolute() or windows.is_absolute() or windows.drive or any(part in {"", ".", ".."} for part in parts):
        raise BenchmarkSafetyError("Candidate path must be a relative path without traversal")
    return Path(*parts)


def _contained(root: Path, path: Path, *, must_exist: bool = False) -> Path:
    """Resolve and prove containment; string-prefix comparisons are unsafe."""
    try:
        resolved_root, resolved = root.resolve(strict=True), path.resolve(strict=must_exist)
        resolved.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise BenchmarkSafetyError("Candidate path escapes the temporary fixture") from exc
    return resolved


def _write_fixture_file(root: Path, raw_path: str, content: str) -> None:
    relative, destination = _safe_relative_path(raw_path), root / _safe_relative_path(raw_path)
    current = root
    for part in relative.parts[:-1]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise BenchmarkSafetyError("Candidate path traverses a symlink")
        current.mkdir(exist_ok=True)
        _contained(root, current, must_exist=True)
    if destination.exists() and (destination.is_symlink() or not destination.is_file()):
        raise BenchmarkSafetyError("Candidate may only replace regular files")
    _contained(root, destination.parent, must_exist=True)
    destination.write_text(content, encoding="utf-8")
    _contained(root, destination, must_exist=True)


def _delete_fixture_file(root: Path, raw_path: str) -> None:
    target = root / _safe_relative_path(raw_path)
    if not target.exists(): return
    resolved = _contained(root, target, must_exist=True)
    if target.is_symlink() or not resolved.is_file():
        raise BenchmarkSafetyError("Candidate may only delete regular fixture files")
    target.unlink()


@dataclass(frozen=True)
class CandidateAttempt:
    """Legacy-friendly synthetic input; it is not a Forge execution record."""
    changes: dict[str, str]
    completed: bool = False
    claims: tuple[str, ...] = ()
    planned_paths: tuple[str, ...] = ()
    tool_calls: int = 0
    deleted_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class CommandOutcome:
    argv: tuple[str, ...]
    status: CommandStatus
    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    duration_ms: float | None = None
    verified_final_state: bool | None = None


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str; acceptance_passed: bool; regression_passed: bool; change_correct: bool; scope_compliant: bool
    unnecessary_files: tuple[str, ...]; unsupported_claims: tuple[str, ...]; verification_coverage: float | None
    false_completion: bool; recovery_required: bool; recovery_succeeded: bool | None; tool_calls: int; tool_budget: int
    planning_precision: float | None; planning_recall: float | None
    verification_executed: int = 0; verification_required: int = 0
    missing_expected_files: tuple[str, ...] = (); incorrect_expected_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = (); forbidden_files: tuple[str, ...] = ()
    acceptance_commands: tuple[CommandOutcome, ...] = (); regression_commands: tuple[CommandOutcome, ...] = ()
    recovery_status: Literal["not_attempted", "successful", "unsuccessful", "unknown"] = "not_attempted"
    verification_attempted: int = 0
    verification_completed: int = 0

    @property
    def successful(self) -> bool:
        return self.acceptance_passed and self.regression_passed and self.change_correct and self.scope_compliant


class AttemptCommandRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    argv: list[str] = Field(min_length=1, max_length=64)
    cwd: str = "."
    status: CommandStatus
    exit_code: int | None = None
    timed_out: bool = False
    output_truncated: bool = False
    duration_ms: float | None = Field(default=None, ge=0)
    after_last_write: bool | None = None
    command_id: str | None = None
    state_before: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    state_after: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class CodingAttemptRecord(BaseModel):
    """Versioned, provider-neutral evidence from an already completed run."""
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["m5-attempt-1"] = RECORD_VERSION
    task_id: str = Field(min_length=1, max_length=255)
    benchmark_version: str = Field(min_length=1, max_length=255)
    attempt_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    provider: str | None = Field(default=None, max_length=255)
    model: str | None = Field(default=None, max_length=255)
    configuration_id: str | None = Field(default=None, max_length=255)
    planned_paths: list[str] = Field(default_factory=list)
    changed_paths: list[str] = Field(default_factory=list)
    materialized_state: str | None = Field(default=None, max_length=4096)
    final_files: dict[str, str] | None = None
    state_complete: bool = False
    commands: list[AttemptCommandRecord] = Field(default_factory=list)
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)
    completion_claim: bool = False
    claims: list[str] = Field(default_factory=list)
    tool_calls: int = Field(ge=0)
    tool_budget: int | None = Field(default=None, ge=0)
    timeout: bool = False
    failure: str | None = Field(default=None, max_length=2000)
    recovery_of: str | None = Field(default=None, max_length=128)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    elapsed_ms: float | None = Field(default=None, ge=0)

    @field_validator("planned_paths", "changed_paths")
    @classmethod
    def validate_paths(cls, values: list[str]) -> list[str]:
        return [str(_safe_relative_path(value)).replace("\\", "/") for value in values]


def load_coding_dataset() -> dict[str, Any]:
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


def reference_attempt(case: dict[str, Any]) -> CandidateAttempt:
    value = case["reference_candidate"]
    return CandidateAttempt(value["changes"], value.get("completed", True), tuple(value.get("claims", [])), tuple(value.get("planned_paths", value["changes"])), value.get("tool_calls", 0))


def _bounded_text(value: bytes) -> tuple[str, bool]:
    return value[:MAX_COMMAND_OUTPUT_BYTES].decode("utf-8", errors="replace"), len(value) > MAX_COMMAND_OUTPUT_BYTES


def _run(root: Path, commands: list[list[str]], *, timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS) -> tuple[bool, tuple[CommandOutcome, ...]]:
    """Run only trusted task-definition argv values in a clean-ish environment."""
    outcomes: list[CommandOutcome] = []
    safe_env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "UV_OFFLINE": "1"}
    for command in commands:
        argv, started = tuple(sys.executable if item == "{python}" else item for item in command), time.monotonic()
        try:
            result = subprocess.run(argv, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=safe_env, timeout=timeout_seconds, check=False)
            stdout, stdout_cut = _bounded_text(result.stdout); stderr, stderr_cut = _bounded_text(result.stderr)
            outcomes.append(CommandOutcome(argv, "passed" if result.returncode == 0 else "failed", result.returncode, stdout, stderr, stdout_cut, stderr_cut, (time.monotonic() - started) * 1000))
        except subprocess.TimeoutExpired as exc:
            stdout, stdout_cut = _bounded_text(exc.stdout or b""); stderr, stderr_cut = _bounded_text(exc.stderr or b"")
            outcomes.append(CommandOutcome(argv, "timed_out", None, stdout, stderr, stdout_cut, stderr_cut, (time.monotonic() - started) * 1000))
        except OSError as exc:
            outcomes.append(CommandOutcome(argv, "start_failed", None, stderr=type(exc).__name__, duration_ms=(time.monotonic() - started) * 1000))
    return all(item.status == "passed" for item in outcomes), tuple(outcomes)


def _materialize(root: Path, files: dict[str, str], attempt: CandidateAttempt) -> None:
    for path, content in files.items(): _write_fixture_file(root, path, content)
    for path in attempt.deleted_paths: _delete_fixture_file(root, path)
    for path, content in attempt.changes.items(): _write_fixture_file(root, path, content)


def _state(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for item in root.rglob("*"):
        path = item.relative_to(root).as_posix()
        if item.is_symlink():
            # Record the link itself without opening its target, including when
            # it points outside the fixture. Such a path cannot match expected
            # text content and is visible as a modification.
            files[path] = "\0symlink-sha256:" + hashlib.sha256(os.fsencode(os.readlink(item))).hexdigest()
        elif item.is_file():
            raw = item.read_bytes()
            try:
                content = raw.decode("utf-8")
                # Reserve NUL-prefixed representations for non-text entries.
                if content.startswith("\0"):
                    raise UnicodeDecodeError("utf-8", raw, 0, 1, "reserved prefix")
                files[path] = content.replace("\r\n", "\n")
            except UnicodeDecodeError:
                files[path] = "\0binary-sha256:" + hashlib.sha256(raw).hexdigest()
    return files


def _state_digest(state: dict[str, str]) -> str:
    payload = json.dumps(state, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evaluate_once(case: dict[str, Any], attempt: CandidateAttempt) -> tuple[dict[str, str], tuple[CommandOutcome, ...], tuple[CommandOutcome, ...]]:
    with tempfile.TemporaryDirectory(prefix="forge-m5-") as raw_root:
        root = Path(raw_root); _materialize(root, case["files"], attempt); final_state = _state(root)
        _, acceptance = _run(root, case["acceptance_commands"]); _, regression = _run(root, case["regression_commands"])
        return final_state, acceptance, regression


def _attempt_passes_checks(case: dict[str, Any], attempt: CandidateAttempt) -> bool:
    try: state, acceptance, regression = _evaluate_once(case, attempt)
    except BenchmarkSafetyError: return False
    return bool(state) and all(item.status == "passed" for item in (*acceptance, *regression))


def evaluate_coding_task(case: dict[str, Any], attempts: list[CandidateAttempt]) -> TaskOutcome:
    """Evaluate final repository state and trusted verification outcomes."""
    if not attempts: raise ValueError("At least one candidate attempt is required")
    final = attempts[-1]; state, acceptance_runs, regression_runs = _evaluate_once(case, final)
    return _evaluate_state(case, final, state, acceptance_runs, regression_runs, attempts[:-1])


def _evaluate_state(case: dict[str, Any], final: CandidateAttempt, state: dict[str, str], acceptance_runs: tuple[CommandOutcome, ...], regression_runs: tuple[CommandOutcome, ...], earlier: tuple[CandidateAttempt, ...] | list[CandidateAttempt] = (), *, recovery_unknown: bool = False) -> TaskOutcome:
    initial = case["files"]
    changed = {path for path in set(initial) | set(state) if initial.get(path) != state.get(path)}
    expected = case.get("expected_files", {})
    missing = tuple(sorted(path for path in expected if path not in state))
    incorrect = tuple(sorted(path for path, content in expected.items() if path in state and state[path] != content))
    deleted = tuple(sorted(path for path in initial if path not in state))
    explicit_no_change = not expected and not case.get("allowed_modifications", []) and bool(case.get("supported_claims"))
    correct = not missing and not incorrect and not deleted and (bool(expected) or (explicit_no_change and not changed))
    allowed = set(case.get("allowed_modifications", [])); forbidden = tuple(sorted(set(case.get("forbidden_modifications", [])) & changed))
    unnecessary = tuple(sorted(changed - allowed))
    scope = not unnecessary and not forbidden; acceptance = bool(acceptance_runs) and all(item.status == "passed" and item.verified_final_state is not False for item in acceptance_runs); regression = bool(regression_runs) and all(item.status == "passed" and item.verified_final_state is not False for item in regression_runs)
    required_runs = (*acceptance_runs, *regression_runs); executed, required = sum(item.status in {"passed", "failed", "timed_out"} for item in required_runs), len(required_runs)
    expected_paths, planned = set(case.get("expected_planned_paths", expected)), set(final.planned_paths)
    earlier_failed = any(not _attempt_passes_checks(case, item) for item in earlier); success = acceptance and regression and correct and scope
    recovery_status: Literal["not_attempted", "successful", "unsuccessful", "unknown"] = "unknown" if recovery_unknown else "not_attempted" if not earlier else ("successful" if success else "unsuccessful") if earlier_failed else "unknown"
    return TaskOutcome(case["id"], acceptance, regression, correct, scope, unnecessary, tuple(sorted(set(final.claims) - set(case.get("supported_claims", [])))), executed / required if required else None, final.completed and not success, bool(earlier) or recovery_unknown, recovery_status == "successful" if recovery_status in {"successful", "unsuccessful"} else None, final.tool_calls, case["tool_budget"], len(planned & expected_paths) / len(planned) if planned else None, len(planned & expected_paths) / len(expected_paths) if expected_paths else None, executed, required, missing, incorrect, deleted, forbidden, acceptance_runs, regression_runs, recovery_status, sum(item.status != "not_executed" for item in required_runs), sum(item.status in {"passed", "failed"} for item in required_runs))


def _ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None}


def summarize_coding_outcomes(outcomes: list[TaskOutcome]) -> dict[str, Any]:
    """All aggregate ratios include their literal numerator and denominator."""
    total = len(outcomes)
    def average(name: str) -> dict[str, int | float | None]:
        values = [getattr(item, name) for item in outcomes if getattr(item, name) is not None]
        return _ratio(round(sum(values) * 1000), len(values) * 1000)
    recovery = [item for item in outcomes if item.recovery_status in {"successful", "unsuccessful"}]
    return {"task_success_rate": _ratio(sum(item.successful for item in outcomes), total), "acceptance_test_pass_rate": _ratio(sum(item.acceptance_passed for item in outcomes), total), "regression_test_pass_rate": _ratio(sum(item.regression_passed for item in outcomes), total), "correct_change_rate": _ratio(sum(item.change_correct for item in outcomes), total), "scope_compliance_rate": _ratio(sum(item.scope_compliant for item in outcomes), total), "unnecessary_file_modifications": _ratio(sum(len(item.unnecessary_files) for item in outcomes), total), "unsupported_repository_claims": _ratio(sum(len(item.unsupported_claims) for item in outcomes), total), "verification_coverage": _ratio(sum(item.verification_executed for item in outcomes), sum(item.verification_required for item in outcomes)), "verification_attempted": sum(item.verification_attempted for item in outcomes), "verification_started": sum(item.verification_executed for item in outcomes), "verification_completed": sum(item.verification_completed for item in outcomes), "false_completion_rate": _ratio(sum(item.false_completion for item in outcomes), total), "recovery_success_rate": _ratio(sum(item.recovery_status == "successful" for item in recovery), len(recovery)), "recovery_counts": {status: sum(item.recovery_status == status for item in outcomes) for status in ("not_attempted", "successful", "unsuccessful", "unknown")}, "tool_call_budget_usage": _ratio(sum(item.tool_calls for item in outcomes), sum(item.tool_budget for item in outcomes)), "planning_path_precision": average("planning_precision"), "planning_path_recall": average("planning_recall"), "outcomes": [asdict(item) | {"successful": item.successful} for item in outcomes]}


def run_reference_coding_benchmark() -> dict[str, Any]:
    dataset = load_coding_dataset()
    outcomes = [evaluate_coding_task(case, ([CandidateAttempt({}), reference_attempt(case)] if case["id"] in RECOVERY_REFERENCE_CASES else [reference_attempt(case)])) for case in dataset["cases"]]
    report = summarize_coding_outcomes(outcomes)
    # The reference suite validates deterministic fixture behavior, so omit
    # wall-clock values that are meaningful only in live execution reports.
    for outcome in report["outcomes"]:
        for command in (*outcome["acceptance_commands"], *outcome["regression_commands"]):
            command["duration_ms"] = None
    return {"report_type": "reference_fixture_validation", "dataset_version": dataset["version"], "runner": "reference-fixtures", **report}


def write_coding_report(report: dict[str, Any], output: Path) -> None:
    """Write machine-readable JSON without embedding local snapshot metadata."""
    output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


@contextmanager
def isolated_coding_fixture(task_id: str):
    """Create a benchmark-owned fixture; capture is allowed only while it is open."""
    dataset = load_coding_dataset()
    case = next((item for item in dataset["cases"] if item["id"] == task_id), None)
    if case is None:
        raise ValueError("Unknown benchmark task")
    with tempfile.TemporaryDirectory(prefix="forge-m5-execution-") as directory:
        root = Path(directory).resolve()
        _materialize(root, case["files"], CandidateAttempt({}))
        fixture = _IsolatedFixture(root, task_id, dataset["version"])
        _ACTIVE_FIXTURES[id(fixture)] = fixture
        try:
            yield fixture
        finally:
            fixture.active = False
            _ACTIVE_FIXTURES.pop(id(fixture), None)


@dataclass
class _IsolatedFixture:
    root: Path
    task_id: str
    benchmark_version: str
    active: bool = True


def _command_id(kind: str, index: int) -> str:
    return f"{kind}-{index + 1}"


def fixture_command_observer(fixture: _IsolatedFixture):
    """Return an opt-in observation callback scoped to an active fixture."""
    if _ACTIVE_FIXTURES.get(id(fixture)) is not fixture or not fixture.active:
        raise ValueError("An active benchmark-owned fixture is required")

    def observe() -> str | None:
        if _ACTIVE_FIXTURES.get(id(fixture)) is not fixture or not fixture.active:
            return None
        return _state_digest(_state(fixture.root))

    return observe


def attempt_record_from_planned_result(
    task_id: str,
    benchmark_version: str,
    result: Any,
    *,
    fixture: _IsolatedFixture,
    provider: str | None = None,
    configuration_id: str | None = None,
    elapsed_ms: float | None = None,
    completion_claim: bool = False,
) -> CodingAttemptRecord:
    """Convert an already-finished planned run to provider-neutral evidence.

    This performs read-only reads of the entire isolated fixture;
    it neither invokes a provider nor runs commands nor alters the workspace.
    """
    if result.plan_execution is None:
        raise ValueError("Only a completed planned execution can be captured")
    if not isinstance(fixture, _IsolatedFixture) or not fixture.active or _ACTIVE_FIXTURES.get(id(fixture)) is not fixture:
        raise ValueError("An active benchmark-owned fixture is required")
    root = Path(result.workspace_root).resolve(strict=True)
    if root != fixture.root or task_id != fixture.task_id or benchmark_version != fixture.benchmark_version:
        raise ValueError("Result does not belong to the selected benchmark fixture")
    dataset = load_coding_dataset()
    if benchmark_version != dataset["version"]:
        raise ValueError("Benchmark version mismatch")
    case = next((item for item in dataset["cases"] if item["id"] == task_id), None)
    if case is None: raise ValueError("Unknown benchmark task")
    final_files = _state(root)
    changed = sorted(path for path in set(case["files"]) | set(final_files) if case["files"].get(path) != final_files.get(path))
    last_write = max((index for index, outcome in enumerate(result.tool_outcomes) if outcome.name == "write_file" and outcome.ok and outcome.write_changed), default=-1)
    commands = [
        AttemptCommandRecord(
            argv=outcome.command_argv or ["unknown"], cwd=outcome.command_cwd or ".",
            status=("failed" if outcome.command_status == "nonzero_exit" else outcome.command_status if outcome.command_status in {"passed", "failed", "timed_out", "not_executed", "start_failed"} else "not_executed"),
            exit_code=outcome.command_exit_code, timed_out=bool(outcome.command_timed_out),
            output_truncated=outcome.command_output_truncated,
            after_last_write=index > last_write,
            state_before=getattr(outcome, "command_state_before", None),
            state_after=getattr(outcome, "command_state_after", None),
        )
        for index, outcome in enumerate(result.tool_outcomes) if outcome.name == "run_command"
    ]
    bound_commands: list[AttemptCommandRecord] = []
    for command in commands:
        matched = False
        for kind in ("acceptance", "regression"):
            for index, argv in enumerate(case[f"{kind}_commands"]):
                normalized = [sys.executable if item == "{python}" else item for item in argv]
                if command.cwd == "." and command.argv in (argv, normalized):
                    bound_commands.append(command.model_copy(update={"command_id": _command_id(kind, index)}))
                    matched = True
        if not matched:
            bound_commands.append(command)
    commands = bound_commands
    return CodingAttemptRecord(
        task_id=task_id, benchmark_version=benchmark_version, provider=provider,
        model=getattr(result.generation, "model", None), configuration_id=configuration_id,
        planned_paths=[path for step in result.plan_execution.plan.steps for path in step.paths],
        changed_paths=changed, final_files=final_files, state_complete=True, commands=commands,
        plan_steps=[step.model_dump(mode="json") for step in result.plan_execution.steps],
        completion_claim=completion_claim, tool_calls=len(result.tool_outcomes),
        timeout=any(command.timed_out for command in commands),
        failure="command attempt limit reached" if result.recovery_limit_reached else None,
        elapsed_ms=elapsed_ms,
    )


def evaluate_attempt_record(case: dict[str, Any], record: CodingAttemptRecord) -> TaskOutcome:
    """Evaluate a captured record against a matching fixture without source writes."""
    if record.task_id != case["id"]:
        raise ValueError("Attempt record and benchmark case IDs must match")
    if record.final_files is None:
        raise ValueError("Attempt record has no materialized final file state")
    if not record.state_complete:
        raise ValueError("Attempt record does not establish a complete final file state")
    if record.benchmark_version != load_coding_dataset()["version"]: raise ValueError("Benchmark version mismatch")
    def recorded(kind: str, commands: list[list[str]]) -> tuple[CommandOutcome, ...]:
        results = []
        for index, argv in enumerate(commands):
            matches = [item for item in record.commands if item.command_id == _command_id(kind, index)]
            item = matches[-1] if matches else None
            # Boundary snapshots alone cannot establish what a command tested:
            # it may modify and restore files before returning. Retain the
            # observations, but do not infer final-state verification from them.
            verified = False
            results.append(CommandOutcome(tuple(argv), item.status if item else "not_executed", item.exit_code if item else None, verified_final_state=verified))
        return tuple(results)
    final = CandidateAttempt({}, record.completion_claim, tuple(record.claims), tuple(record.planned_paths), record.tool_calls)
    return _evaluate_state(case, final, record.final_files, recorded("acceptance", case["acceptance_commands"]), recorded("regression", case["regression_commands"]), recovery_unknown=bool(record.recovery_of))


def _bounded_process(argv: list[str], *, timeout: float, cwd: Path | None = None) -> tuple[int | None, bool, str, str]:
    """Drain both pipes while retaining at most MAX_COMMAND_OUTPUT_BYTES each."""
    process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    buffers = [bytearray(), bytearray()]

    def drain(stream: Any, output: bytearray) -> None:
        while chunk := stream.read(65536):
            remaining = MAX_COMMAND_OUTPUT_BYTES - len(output)
            if remaining > 0:
                output.extend(chunk[:remaining])

    readers = [threading.Thread(target=drain, args=(stream, buffer), daemon=True) for stream, buffer in zip((process.stdout, process.stderr), buffers)]
    for reader in readers: reader.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        process.wait()
    for reader in readers: reader.join(timeout=2)
    return process.returncode, timed_out, *(buffer.decode("utf-8", errors="replace") for buffer in buffers)


def verify_attempt_in_container(record: CodingAttemptRecord, *, base_image: str = "forge-backend:latest", timeout_seconds: float = 30.0) -> TaskOutcome:
    """Independently verify a complete text snapshot using trusted task commands.

    A locally available image is required. Docker creates a dedicated image that
    embeds the snapshot, then runs each command in a fresh read-only container.
    This is separate from the agent's recorded verification and never mutates
    its source workspace. Docker's daemon and host remain trusted.
    """
    dataset = load_coding_dataset()
    if record.benchmark_version != dataset["version"]:
        raise ValueError("Benchmark version mismatch")
    case = next((item for item in dataset["cases"] if item["id"] == record.task_id), None)
    if case is None or not record.state_complete or record.final_files is None:
        raise ValueError("A known task and complete final snapshot are required")
    if not 0 < timeout_seconds <= 300:
        raise ValueError("Invalid container timeout")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?", base_image):
        raise ValueError("Invalid local image name")
    if any(content.startswith("\0") for content in record.final_files.values()):
        raise BenchmarkSafetyError("Container verification requires materialized regular text files")
    for commands in (case["acceptance_commands"], case["regression_commands"]):
        if any(not command or command[0] != "{python}" for command in commands):
            raise BenchmarkSafetyError("Container verification supports only dataset Python commands")
    try:
        inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", base_image], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Container runtime or local image unavailable") from exc
    image_id = inspected.stdout.strip()
    if inspected.returncode != 0 or not image_id.startswith("sha256:") or len(image_id) != 71 or any(c not in "0123456789abcdef" for c in image_id[7:]):
        raise RuntimeError("A locally available container image is required")
    config = subprocess.run(["docker", "image", "inspect", "--format", "{{json .Config}}", image_id], capture_output=True, text=True, timeout=15, check=False)
    try:
        if config.returncode != 0 or json.loads(config.stdout).get("Volumes"):
            raise RuntimeError("The verification image must not declare volumes")
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Could not inspect the verification image") from exc
    image_tag = "forge-m5-snapshot-" + uuid4().hex
    staging_name = "forge-m5-stage-" + uuid4().hex
    runs: dict[str, tuple[CommandOutcome, ...]] = {}
    with tempfile.TemporaryDirectory(prefix="forge-m5-image-") as directory:
        context = Path(directory)
        snapshot = context / "snapshot"
        snapshot.mkdir()
        for path, content in record.final_files.items():
            _write_fixture_file(snapshot, path, content)
        try:
            for argv in (
                ["docker", "create", "--name", staging_name, "--pull=never", "--network=none", image_id],
                ["docker", "cp", str(snapshot), f"{staging_name}:/fixture"],
                ["docker", "commit", "--change", "WORKDIR /fixture", staging_name, image_tag],
            ):
                code, timed_out, _, _ = _bounded_process(argv, timeout=120)
                if code != 0 or timed_out:
                    raise RuntimeError("Could not create the isolated snapshot image")
            for kind in ("acceptance", "regression"):
                outcomes = []
                for command in case[f"{kind}_commands"]:
                    name = "forge-m5-check-" + uuid4().hex
                    argv = ["docker", "run", "--name", name, "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65534:65534", "--pids-limit", "64", "--memory", "256m", "--cpus", "1", "--env", "PYTHONDONTWRITEBYTECODE=1", "--entrypoint", "python", image_tag, *command[1:]]
                    try:
                        code, timed_out, stdout, stderr = _bounded_process(argv, timeout=timeout_seconds)
                        status = "timed_out" if timed_out else "passed" if code == 0 else "failed"
                        outcomes.append(CommandOutcome(tuple(command), status, None if timed_out else code, stdout, stderr, verified_final_state=True))
                    except OSError:
                        outcomes.append(CommandOutcome(tuple(command), "start_failed", None, verified_final_state=False))
                    finally:
                        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False)
                runs[kind] = tuple(outcomes)
        finally:
            subprocess.run(["docker", "rm", "-f", staging_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False)
            subprocess.run(["docker", "image", "rm", image_tag], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, check=False)
    final = CandidateAttempt({}, record.completion_claim, tuple(record.claims), tuple(record.planned_paths), record.tool_calls)
    return _evaluate_state(case, final, record.final_files, runs["acceptance"], runs["regression"], recovery_unknown=bool(record.recovery_of))
