"""Safe, deterministic evaluation of Forge M5 coding fixtures.

This module evaluates materialized repository state, never model prose.
Fixture commands are trusted dataset data; candidate attempts cannot provide commands.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import ast
import asyncio
from contextlib import contextmanager
from datetime import datetime
import json
import hashlib
import os
import re
import signal
from pathlib import Path, PurePath, PureWindowsPath
import subprocess
import sys
import tempfile
import time
import threading
import functools
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4

from forge.execution.contained import run_contained
from pydantic import BaseModel, ConfigDict, Field, field_validator

DATASET_PATH = Path(__file__).parent / "benchmarks" / "m5_coding.json"
DATASET_V1_PATH = Path(__file__).parent / "benchmarks" / "m5_coding_v1.json"
DATASET_V3_PATH = Path(__file__).parent / "benchmarks" / "m5_coding_v3.json"
# Hidden behavioural checks for m5-coding-3. Read only by the independent
# verifier through ``hidden_checks_for``; never part of the loaded dataset.
HIDDEN_CHECKS_V3_PATH = Path(__file__).parent / "benchmarks" / "m5_coding_v3_hidden.json"
DEFAULT_DATASET_VERSION = "m5-coding-2"
DATASET_PATHS = {"m5-coding-1": DATASET_V1_PATH, "m5-coding-2": DATASET_PATH, "m5-coding-3": DATASET_V3_PATH}
HIDDEN_CHECK_PATHS = {"m5-coding-3": HIDDEN_CHECKS_V3_PATH}
RECORD_VERSION = "m5-attempt-1"
DEFAULT_COMMAND_TIMEOUT_SECONDS = 15.0
CONTAINER_TIMEOUT_SECONDS = 30.0
LIVE_RUN_SCHEMA = "m5-live-run-1"
MAX_COMMAND_OUTPUT_BYTES = 64 * 1024
_ACTIVE_FIXTURES: dict[int, "_IsolatedFixture"] = {}
_TERMINATION_REQUESTED = threading.Event()
RECOVERY_REFERENCE_CASES = frozenset({"small_feature", "failed_verification_recovery"})
CommandStatus = Literal["passed", "failed", "timed_out", "not_executed", "start_failed"]


def _dataset_checksum(version: str | None = None) -> str:
    """Fingerprint the exact fixture bytes, rather than only its friendly version.

    For m5-coding-3 the dataset file embeds its hidden checks' SHA-256, and
    loading refuses a mismatch, so this digest covers both files.
    """
    path = _dataset_path(version)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _forge_commit() -> str | None:
    """Best-effort provenance only; an exported source tree has no Git metadata."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=DATASET_PATH.parents[4],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None


def _forge_tree_dirty() -> bool | None:
    """Whether tracked source differs from the recorded commit (None: unknown)."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=DATASET_PATH.parents[4],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _canonical_digest(value: dict[str, Any]) -> str:
    """Checksum a checkpoint payload without depending on pretty printing."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


_REPLACE_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.1, 0.2, 0.2, 0.5, 0.5, 1.0)
_RETRY_SHARING_VIOLATIONS = os.name == "nt"


def _atomic_replace(source: Path, target: Path) -> None:
    """``os.replace`` that tolerates a transient reader on Windows.

    Windows refuses to replace a file another process holds open (a progress
    monitor, antivirus, or search indexer reading the checkpoint), raising
    ``PermissionError``. Found in the M5.2.1 recovery drill, where a checkpoint
    reader crashed the live run. Retry briefly; a persistent failure is still
    raised, and the previous checkpoint stays intact either way.
    """
    for delay in (*_REPLACE_RETRY_DELAYS, None):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if delay is None or not _RETRY_SHARING_VIOLATIONS:
                raise
            time.sleep(delay)


@contextmanager
def _live_run_lock(path: Path):
    """An OS-held exclusive lock, released automatically even after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                if not handle.read(1):
                    handle.write(b"\0"); handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            raise ValueError(f"Live evaluation already in progress: {path}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _live_run_guard(function):
    @functools.wraps(function)
    async def guarded(provider, **kwargs):
        path = kwargs.get("checkpoint_path")
        if path is None:
            path = LiveRunStore.default_path(uuid4().hex)
            kwargs["checkpoint_path"] = path
        with _live_run_lock(path):
            if path.exists() and path.stat().st_size == 0:
                # Created but never written (crash during non-link creation).
                # Holding the lock, an empty file holds no evidence to lose.
                if kwargs.get("resume"):
                    raise ValueError(f"Checkpoint was never initialized: {path}; start the run again with the same --run-id")
                path.unlink()
            if not kwargs.get("resume") and path.exists():
                raise ValueError(f"Checkpoint already exists: {path}; use --resume or a new run ID")
            previous_update = None
            if path.exists():
                previous_update = LiveRunStore.load(path).state.get("updated_at")
            previous_sigterm = None
            if threading.current_thread() is threading.main_thread():
                _TERMINATION_REQUESTED.clear()
                previous_sigterm = signal.getsignal(signal.SIGTERM)

                # Do not raise from the low-level signal callback.  In
                # particular, raising KeyboardInterrupt while asyncio is in
                # its selector tears down the event loop outside the task that
                # owns the provider request.  asyncio.run() then has to clean
                # up that still-pending request during loop shutdown, which
                # can leave the process alive while it waits for the provider
                # coroutine to settle.  Scheduling cancellation of the live
                # benchmark task keeps the exception on its normal await
                # boundary: _generate_with_retry records the cancelled
                # request, the benchmark persists its interrupted snapshot,
                # and only then do the guard and OS lock unwind.
                loop = asyncio.get_running_loop()
                live_task = asyncio.current_task()

                def interrupt_on_sigterm(signum, frame):
                    _TERMINATION_REQUESTED.set()
                    if live_task is not None and not live_task.done():
                        loop.call_soon_threadsafe(live_task.cancel)

                signal.signal(signal.SIGTERM, interrupt_on_sigterm)
            try:
                return await function(provider, **kwargs)
            except BaseException as exc:
                if path.exists():
                    try:
                        store = LiveRunStore.load(path)
                        if store.state.get("status") == "running" and (previous_update is None or store.state.get("updated_at") != previous_update):
                            store.mark("cancelled" if isinstance(exc, asyncio.CancelledError) and not _TERMINATION_REQUESTED.is_set() else "interrupted")
                    except (OSError, ValueError):
                        pass
                raise
            finally:
                if previous_sigterm is not None:
                    signal.signal(signal.SIGTERM, previous_sigterm)
                    _TERMINATION_REQUESTED.clear()
    return guarded


class LiveRunStore:
    """Crash-safe, append-only-in-spirit state for a live coding evaluation.

    A task becomes terminal only when both its agent evidence and independent
    verification result (or explicit unavailable evidence) have been stored.
    ``os.replace`` means readers see either the prior valid checkpoint or the
    complete new one; the digest detects copied/truncated/corrupt files.
    """
    def __init__(self, path: Path, state: dict[str, Any]):
        self.path, self.state = path, state

    @staticmethod
    def default_path(run_id: str) -> Path:
        return Path(".forge") / "evaluations" / f"{run_id}.json"

    @classmethod
    def create(cls, *, path: Path, configuration: dict[str, Any], run_id: str | None = None) -> "LiveRunStore":
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError(f"Checkpoint already exists: {path}; use --resume or a new run ID")
        now = datetime.now().astimezone().isoformat()
        state = {"schema_version": LIVE_RUN_SCHEMA, "run_id": run_id or uuid4().hex,
                 "status": "running", "created_at": now, "updated_at": now,
                 "forge_commit": _forge_commit(), "forge_tree_dirty": _forge_tree_dirty(),
                 "resume_history": [], "configuration": configuration, "tasks": {}}
        store = cls(path, state)
        # Publish the complete first checkpoint with a no-overwrite hard link:
        # the path appears only with valid, checksummed content, so a crash
        # can never leave an empty or partial checkpoint behind.
        temporary = store._write_temporary()
        try:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise ValueError(f"Checkpoint already exists: {path}; use --resume or a new run ID") from exc
            except OSError:
                # No hard links on this filesystem: reserve the name exclusively,
                # then replace. A crash in between leaves an empty file, which
                # a new run with the same ID safely reclaims (see the guard).
                try:
                    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                except FileExistsError as exc:
                    raise ValueError(f"Checkpoint already exists: {path}; use --resume or a new run ID") from exc
                _atomic_replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        store.write_partial_report()
        return store

    @classmethod
    def load(cls, path: Path) -> "LiveRunStore":
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt live evaluation checkpoint: {path}") from exc
        saved = state.pop("integrity_sha256", None)
        if state.get("schema_version") != LIVE_RUN_SCHEMA or not isinstance(saved, str) or saved != _canonical_digest(state):
            raise ValueError(f"Corrupt live evaluation checkpoint: {path}")
        state["integrity_sha256"] = saved
        return cls(path, state)

    def _write_temporary(self) -> Path:
        """Write the checksummed state to a flushed sibling temporary file."""
        self.state["updated_at"] = datetime.now().astimezone().isoformat()
        payload = dict(self.state)
        payload.pop("integrity_sha256", None)
        payload["integrity_sha256"] = _canonical_digest(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp-" + uuid4().hex)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, sort_keys=True, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return temporary

    def save(self) -> None:
        temporary = self._write_temporary()
        try:
            _atomic_replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink(missing_ok=True)
        self.write_partial_report()

    def write_partial_report(self) -> None:
        """Publish a recoverable view; the checksummed checkpoint is authoritative."""
        tasks = self.state.get("tasks", {})
        selected = self.state.get("configuration", {}).get("task_ids", [])
        complete = {key: value for key, value in tasks.items() if value.get("state") == "completed"}
        # Same basis as the final report: independent evidence when Docker
        # verification is configured, otherwise the agent execution record.
        outcome_key = "independent_outcome" if self.state.get("configuration", {}).get("verify_container") else "agent_outcome"
        verified = [value.get(outcome_key) for value in complete.values()]
        successes = sum(bool(item and item.get("acceptance_passed") and item.get("regression_passed") and item.get("change_correct") and item.get("scope_compliant")) for item in verified)
        report = {"report_type": "live_partial_checkpoint", "run_id": self.state["run_id"],
                  "run_status": self.state["status"], "complete_benchmark": False,
                  "selected_task_ids": selected, "completed_task_ids": [key for key in selected if key in complete],
                  "missing_task_ids": [key for key in selected if key not in complete],
                  "task_success_rate": _ratio(successes, len(complete)),
                  "verification_incomplete": [key for key, value in tasks.items() if value.get("state") == "verification_incomplete"],
                  "active_task": self.state.get("active_task"),
                  "in_progress": self.state.get("in_progress"),
                  "resume_history": self.state.get("resume_history", []), "tasks": tasks}
        target = self.path.with_name(self.path.stem + ".partial-report.json")
        temporary = target.with_name(target.name + ".tmp-" + uuid4().hex)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(report, handle, indent=2)
                handle.flush(); os.fsync(handle.fileno())
            _atomic_replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def validate_resume(self, configuration: dict[str, Any]) -> None:
        old = self.state.get("configuration")
        if old != configuration:
            changed = sorted(key for key in set(old or {}) | set(configuration) if (old or {}).get(key) != configuration.get(key))
            raise ValueError("Incompatible live evaluation checkpoint; changed: " + ", ".join(changed))
        if self.state.get("status") == "completed":
            raise ValueError("Live evaluation checkpoint is already completed")
        now = datetime.now().astimezone().isoformat()
        previous_status, active = self.state.get("status"), self.state.get("active_task")
        self.state["resume_history"].append({
            "resumed_at": now, "previous_status": previous_status, "previous_active_task": active,
            # None: no record yet (attempt abandoned or interrupted mid-task);
            # "verification_incomplete": stopped during Docker verification.
            "previous_active_task_state": self.state.get("tasks", {}).get(active, {}).get("state") if active else None,
        })
        # A process killed without running its handlers (SIGKILL, power loss,
        # a terminated process tree) leaves "running" with the task it was on.
        # Its provider requests and partial snapshot are unrecoverable, but the
        # fact that an attempt was abandoned and is now rerun must stay visible.
        # Provider evidence for the abandoned task was persisted as it happened
        # (``in_progress``); only a partial fixture snapshot is unrecoverable.
        progress = self.state.pop("in_progress", None)
        if previous_status == "running" and active and active not in self.state.get("tasks", {}):
            matching = progress if isinstance(progress, dict) and progress.get("task_id") == active else {}
            self.state.setdefault("interrupted_attempts", []).append({
                "task_id": active, "interrupted_at": None, "detected_at": now,
                "state": "abandoned", "started_at": matching.get("started_at"),
                "provider_attempts": matching.get("provider_attempts"),
                "request_in_flight": matching.get("request_in_flight"),
                "snapshot": None,
            })
        self.state["status"] = "running"
        self.save()

    def persist_task(self, task_id: str, record: CodingAttemptRecord, recorded: TaskOutcome,
                     independent: TaskOutcome | None, details: dict[str, Any] | None) -> None:
        if task_id in self.state["tasks"]:
            raise ValueError(f"Checkpoint already contains terminal task {task_id}")
        # The attempt record now carries the provider evidence durably.
        self.state.pop("in_progress", None)
        self.state["tasks"][task_id] = {
            "state": "verification_incomplete" if self.state["configuration"].get("verify_container") and independent is None else "completed", "completed_at": datetime.now().astimezone().isoformat(),
            "attempt": record.model_dump(mode="json"), "agent_outcome": asdict(recorded),
            "independent_outcome": None if independent is None else asdict(independent),
            "verification_details": details,
        }
        self.save()

    def begin_task(self, task_id: str) -> None:
        self.state["active_task"] = task_id
        self.state["in_progress"] = {
            "task_id": task_id, "started_at": datetime.now().astimezone().isoformat(),
            "provider_attempts": [], "request_in_flight": None,
        }
        self.save()

    def observe_provider(self, kind: str, entry: dict[str, Any]) -> None:
        """Persist provider evidence as it happens (AgentService observer)."""
        progress = self.state.get("in_progress")
        if not isinstance(progress, dict):
            return
        if kind == "request_started":
            progress["request_in_flight"] = entry
        elif kind == "attempt_recorded":
            progress["provider_attempts"].append(entry)
            progress["request_in_flight"] = None
        else:
            return
        self.save()

    def mark(self, status: str) -> None:
        self.state["status"] = status
        self.save()


def _task_outcome_from_checkpoint(value: dict[str, Any]) -> TaskOutcome:
    """Rehydrate nested command dataclasses after JSON checkpoint decoding."""
    restored = dict(value)
    for key in ("acceptance_commands", "regression_commands"):
        restored[key] = tuple(CommandOutcome(**item) if isinstance(item, dict) else item for item in restored.get(key, ()))
    restored["hidden_checks"] = tuple(restored.get("hidden_checks", ()))
    return TaskOutcome(**restored)


class BenchmarkSafetyError(ValueError):
    """Candidate data cannot be safely materialized into a fixture."""


def _safe_relative_path(value: str) -> Path:
    """Validate a portable fixture path before touching the filesystem."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise BenchmarkSafetyError("Candidate path must be a non-empty relative path")
    native, windows = Path(value), PureWindowsPath(value)
    parts = PurePath(value.replace("\\", "/")).parts
    # A rooted path such as "/etc/passwd" is not "absolute" to Windows path
    # semantics (it has no drive), so reject any leading separator explicitly.
    if (native.is_absolute() or windows.is_absolute() or windows.drive or windows.root
            or value.startswith(("/", "\\")) or any(part in {"", ".", ".."} for part in parts)):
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
        if _is_link(current):
            raise BenchmarkSafetyError("Candidate path traverses a symlink or junction")
        current.mkdir(exist_ok=True)
        _contained(root, current, must_exist=True)
    if _is_link(destination) or (destination.exists() and not destination.is_file()):
        raise BenchmarkSafetyError("Candidate may only replace regular files")
    _contained(root, destination.parent, must_exist=True)
    # Write exactly the dataset text. Translating newlines (the Windows
    # default) gave fixtures CRLF endings, so a model rewrite with LF endings
    # registered as a change even when the code was untouched.
    destination.write_text(content, encoding="utf-8", newline="\n")
    _contained(root, destination, must_exist=True)


def _delete_fixture_file(root: Path, raw_path: str) -> None:
    target = root / _safe_relative_path(raw_path)
    if not target.exists(): return
    resolved = _contained(root, target, must_exist=True)
    if _is_link(target) or not resolved.is_file():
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
    # None: not recorded (synthetic reference input or an older record).
    clarification_requested: bool | None = None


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
    clarification_requested: bool | None = None
    # m5-coding-3 (behavioural scoring). ``change_correct`` then means the
    # hidden behavioural checks passed; ``reference_match`` keeps the
    # m5-coding-2 meaning (reference text/AST) as a diagnostic only. None on
    # datasets without hidden checks.
    reference_match: bool | None = None
    behaviour_status: Literal["passed", "failed", "unverified"] | None = None
    hidden_checks: tuple[dict[str, Any], ...] = ()
    # The final attempt's completion claim, so ``false_completion`` can be
    # re-derived when behavioural scoring replaces the success verdict. None
    # for outcomes restored from checkpoints written before it existed.
    completion_claimed: bool | None = None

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


class ProviderRequestAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    attempt: int = Field(ge=1)
    category: str = Field(min_length=1, max_length=64)
    provider: str = Field(min_length=1, max_length=255)
    model: str = Field(min_length=1, max_length=255)
    configuration: str | None = Field(default=None, max_length=255)
    elapsed_ms: float = Field(ge=0)
    retry_count: int = Field(ge=0)
    success: bool
    status_code: int | None = Field(default=None, ge=100, le=599)
    safe_error: str | None = Field(default=None, max_length=2000)
    structured_output: Literal["enforced", "fallback_unconstrained"] | None = None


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
    # Corrections Forge applied to the provider's plan metadata. A plan that
    # needed them is not evidence that the model planned correctly unaided.
    plan_normalizations: list[str] = Field(default_factory=list)
    completion_claim: bool = False
    claims: list[str] = Field(default_factory=list)
    tool_calls: int = Field(ge=0)
    tool_budget: int | None = Field(default=None, ge=0)
    timeout: bool = False
    failure: str | None = Field(default=None, max_length=2000)
    recovery_of: str | None = Field(default=None, max_length=128)
    # What Forge told the user at the end of the attempt.  For a task that
    # must not change files, an unchanged fixture is not enough: the record
    # shows whether Forge asked a question, and which one.
    final_response: str | None = Field(default=None, max_length=64_000)
    clarification_requested: bool | None = None
    clarification_question: str | None = Field(default=None, max_length=1_000)
    missing_information: list[str] = Field(default_factory=list, max_length=8)
    stop_reason: str | None = Field(default=None, max_length=64)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    elapsed_ms: float | None = Field(default=None, ge=0)
    failure_category: str | None = Field(default=None, max_length=64)
    provider_attempts: list[ProviderRequestAttempt] = Field(default_factory=list)
    # Forge's evidence-based outcome (see planning.assess_plan_completion);
    # None in records made before it existed. ``completion_claim`` is true
    # only for "completed".
    completion_status: Literal["completed", "partially_completed", "blocked", "failed"] | None = None
    completion_reasons: list[str] = Field(default_factory=list, max_length=12)
    # The approved plan as executed and a bounded trace of tool results, so a
    # failure can be attributed to planning or execution after the fact.
    plan_definition: list[dict[str, Any]] = Field(default_factory=list, max_length=16)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list, max_length=64)

    @field_validator("planned_paths", "changed_paths")
    @classmethod
    def validate_paths(cls, values: list[str]) -> list[str]:
        return [str(_safe_relative_path(value)).replace("\\", "/") for value in values]


def _dataset_path(version: str | None) -> Path:
    """Unknown versions keep the historical behaviour of loading the default."""
    return DATASET_PATHS.get(version or DEFAULT_DATASET_VERSION, DATASET_PATH)


def load_coding_dataset(version: str | None = None) -> dict[str, Any]:
    """Load the agent-visible dataset. Hidden checks are never included."""
    return json.loads(_dataset_path(version).read_text(encoding="utf-8"))


def hidden_checks_for(version: str) -> dict[str, list[dict[str, Any]]]:
    """Hidden behavioural checks for ``version``, validated and digest-bound.

    Only the independent verifier and the benchmark's own tests call this.
    """
    from forge.agent.behavioural import HiddenCheckError, load_hidden_checks

    if version not in HIDDEN_CHECK_PATHS:
        raise HiddenCheckError(f"{version} has no hidden checks")
    return load_hidden_checks(load_coding_dataset(version), HIDDEN_CHECK_PATHS[version])


def _load_dataset_for_version(version: str) -> dict[str, Any]:
    """Call a monkeypatched or wrapped loader with or without a version argument."""
    try:
        return load_coding_dataset(version)
    except TypeError:
        return load_coding_dataset()


def reference_attempt(case: dict[str, Any]) -> CandidateAttempt:
    value = case["reference_candidate"]
    return CandidateAttempt(value["changes"], value.get("completed", True), tuple(value.get("claims", [])), tuple(value.get("planned_paths", value["changes"])), value.get("tool_calls", 0))


def _run_bounded_command(
    argv: tuple[str, ...], *, root: Path, environment: dict[str, str], timeout_seconds: float,
) -> tuple[int | None, bool, str, str, bool, bool]:
    """Run a command with bounded output; every process it starts ends with it."""
    result = run_contained(
        argv, timeout=timeout_seconds, max_output_bytes=MAX_COMMAND_OUTPUT_BYTES, cwd=root, env=environment,
    )
    stdout, stderr = (value.decode("utf-8", errors="replace") for value in (result.stdout, result.stderr))
    return result.returncode, result.timed_out, stdout, stderr, result.stdout_truncated, result.stderr_truncated


def _run(root: Path, commands: list[list[str]], *, timeout_seconds: float = DEFAULT_COMMAND_TIMEOUT_SECONDS) -> tuple[bool, tuple[CommandOutcome, ...]]:
    """Run only trusted task-definition argv values in a clean-ish environment."""
    outcomes: list[CommandOutcome] = []
    safe_env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "UV_OFFLINE": "1"}
    for command in commands:
        argv, started = tuple(sys.executable if item == "{python}" else item for item in command), time.monotonic()
        try:
            returncode, timed_out, stdout, stderr, stdout_cut, stderr_cut = _run_bounded_command(
                argv, root=root, environment=safe_env, timeout_seconds=timeout_seconds,
            )
            outcomes.append(CommandOutcome(
                argv, "timed_out" if timed_out else "passed" if returncode == 0 else "failed",
                None if timed_out else returncode, stdout, stderr, stdout_cut, stderr_cut,
                (time.monotonic() - started) * 1000,
            ))
        except OSError as exc:
            outcomes.append(CommandOutcome(argv, "start_failed", None, stderr=type(exc).__name__, duration_ms=(time.monotonic() - started) * 1000))
    return all(item.status == "passed" for item in outcomes), tuple(outcomes)


def _materialize(root: Path, files: dict[str, str], attempt: CandidateAttempt) -> None:
    for path, content in files.items(): _write_fixture_file(root, path, content)
    for path in attempt.deleted_paths: _delete_fixture_file(root, path)
    for path, content in attempt.changes.items(): _write_fixture_file(root, path, content)


def _is_link(path: Path) -> bool:
    # Path.is_symlink() is False for a Windows junction, which also redirects.
    return path.is_symlink() or os.path.isjunction(path)


def _fixture_entries(root: Path):
    """Yield every file and link under `root` without descending into links.

    Path.rglob and os.walk both descend into Windows junctions, so a command
    that planted one pointing outside the fixture had its target read here.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        links = [name for name in dirnames if _is_link(current / name)]
        dirnames[:] = [name for name in dirnames if name not in links]
        for name in links + filenames:
            yield current / name


def _state(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for item in _fixture_entries(root):
        path = item.relative_to(root).as_posix()
        if _is_link(item):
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


def _benchmark_state(root: Path) -> dict[str, str]:
    """Capture task output without evaluator-owned runtime artifacts.

    ``AgentService`` creates checkpoint data beneath ``.forge`` in the
    workspace it is given.  That SQLite state is not an agent edit and is
    binary by design, so it cannot be part of a portable text snapshot.  Python
    bytecode is likewise command-runtime output, never task output.
    """
    return {
        path: content
        for path, content in _state(root).items()
        if not (path == ".forge" or path.startswith(".forge/") or "__pycache__" in Path(path).parts)
    }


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
    def matches_expected(path: str, actual: str, expected_content: str) -> bool:
        if actual == expected_content:
            return True
        if not path.endswith(".py") or actual.startswith("\0"):
            return False
        try:
            return ast.dump(ast.parse(actual), include_attributes=False) == ast.dump(ast.parse(expected_content), include_attributes=False)
        except (SyntaxError, ValueError):
            return False

    incorrect = tuple(sorted(path for path, content in expected.items() if path in state and not matches_expected(path, state[path], content)))
    deleted = tuple(sorted(path for path in initial if path not in state))
    explicit_no_change = not expected and not case.get("allowed_modifications", []) and bool(case.get("supported_claims"))
    # A no-change task is handled only when nothing changed AND Forge asked
    # instead of acting.  ``None`` (not recorded) keeps legacy inputs scorable.
    correct = not missing and not incorrect and not deleted and (bool(expected) or (explicit_no_change and not changed and final.clarification_requested is not False))
    allowed = set(case.get("allowed_modifications", [])); forbidden = tuple(sorted(set(case.get("forbidden_modifications", [])) & changed))
    unnecessary = tuple(sorted(changed - allowed))
    scope = not unnecessary and not forbidden; acceptance = bool(acceptance_runs) and all(item.status == "passed" and item.verified_final_state is not False for item in acceptance_runs); regression = bool(regression_runs) and all(item.status == "passed" and item.verified_final_state is not False for item in regression_runs)
    required_runs = (*acceptance_runs, *regression_runs); executed, required = sum(item.status in {"passed", "failed", "timed_out"} for item in required_runs), len(required_runs)
    expected_paths, planned = set(case.get("expected_planned_paths", expected)), set(final.planned_paths)
    earlier_failed = any(not _attempt_passes_checks(case, item) for item in earlier); success = acceptance and regression and correct and scope
    recovery_status: Literal["not_attempted", "successful", "unsuccessful", "unknown"] = "unknown" if recovery_unknown else "not_attempted" if not earlier else ("successful" if success else "unsuccessful") if earlier_failed else "unknown"
    return TaskOutcome(case["id"], acceptance, regression, correct, scope, unnecessary, tuple(sorted(set(final.claims) - set(case.get("supported_claims", [])))), executed / required if required else None, final.completed and not success, bool(earlier) or recovery_unknown, recovery_status == "successful" if recovery_status in {"successful", "unsuccessful"} else None, final.tool_calls, case["tool_budget"], len(planned & expected_paths) / len(planned) if planned else None, len(planned & expected_paths) / len(expected_paths) if expected_paths else None, executed, required, missing, incorrect, deleted, forbidden, acceptance_runs, regression_runs, recovery_status, sum(item.status != "not_executed" for item in required_runs), sum(item.status in {"passed", "failed"} for item in required_runs), final.clarification_requested, completion_claimed=final.completed)


def _provider_stop_reason(exc: Exception) -> str:
    """How a provider error ends a live attempt.

    A degenerate generation aborted by the provider is the model's failure on
    this task: it is recorded and scored as a failed attempt and the run goes
    on. Any other provider error is an outage that stops the run, which can be
    resumed.
    """
    return "generation_aborted" if getattr(exc, "category", None) == "generation_aborted" else "provider_failed"


def apply_behavioural_scoring(case: dict[str, Any], outcome: TaskOutcome, hidden: tuple[Any, ...]) -> TaskOutcome:
    """Replace reference matching with hidden behavioural checks (m5-coding-3).

    A change task is correct when every scored hidden check passed, whatever
    the code looks like. A no-change task keeps its rule (nothing changed and
    Forge asked) and must also keep its behaviour. The reference verdict stays
    available as ``reference_match`` and never affects success.
    """
    from forge.agent.behavioural import behaviour_verdict

    verdict = behaviour_verdict(hidden)
    correct = verdict == "passed" and (bool(case.get("expected_files")) or outcome.change_correct)
    scored = replace(
        outcome, change_correct=correct, reference_match=outcome.change_correct, behaviour_status=verdict,
        hidden_checks=tuple(asdict(item) for item in hidden),
    )
    # A false completion is a completion claim on a task that did not succeed;
    # success is now behavioural, so the claim is re-judged against it.
    if outcome.completion_claimed is not None:
        scored = replace(scored, false_completion=outcome.completion_claimed and not scored.successful)
    return scored


def dataset_has_hidden_checks(version: str) -> bool:
    return version in HIDDEN_CHECK_PATHS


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


def run_reference_coding_benchmark(version: str | None = None, *, verify_container: bool = False,
                                   container_image: str = "forge-backend:latest") -> dict[str, Any]:
    """Validate the reference solutions against the dataset's own checks.

    With hidden checks (m5-coding-3) the references are also scored
    behaviourally: in the verifier container when ``verify_container`` is
    set, otherwise through the same harness in a local isolated interpreter.
    """
    if version is not None and version not in DATASET_PATHS:
        raise ValueError("Unknown benchmark dataset: " + version)
    dataset = load_coding_dataset(version)
    outcomes = [evaluate_coding_task(case, ([CandidateAttempt({}), reference_attempt(case)] if case["id"] in RECOVERY_REFERENCE_CASES else [reference_attempt(case)])) for case in dataset["cases"]]
    behaviour: dict[str, Any] = {}
    if dataset_has_hidden_checks(dataset["version"]):
        from forge.agent.behavioural import run_hidden_checks_in_container_batch, run_hidden_checks_locally

        hidden = hidden_checks_for(dataset["version"])
        items = [({**case["files"], **case["reference_candidate"]["changes"]}, hidden[case["id"]]) for case in dataset["cases"]]
        if verify_container:
            results, metadata = run_hidden_checks_in_container_batch(items, base_image=container_image)
            behaviour = {"behaviour_runner": "container", "verification_image_digests": [metadata["image_digest"]]}
        else:
            # Reference solutions from the dataset, not model output.
            results = [run_hidden_checks_locally(files, checks, trusted_reference=True) for files, checks in items]
            behaviour = {"behaviour_runner": "local_interpreter"}
        outcomes = [apply_behavioural_scoring(case, outcome, result) for case, outcome, result in zip(dataset["cases"], outcomes, results)]
    report = summarize_coding_outcomes(outcomes)
    report.update(behavioural_report_fields(dataset, [SimpleNamespace(task_id=case["id"]) for case in dataset["cases"]], outcomes))
    report.update(behaviour)
    # The reference suite validates deterministic fixture behavior, so omit
    # wall-clock values that are meaningful only in live execution reports.
    for outcome in report["outcomes"]:
        for command in (*outcome["acceptance_commands"], *outcome["regression_commands"]):
            command["duration_ms"] = None
            # unittest emits its own wall-clock timing in captured output.
            # Normalize only its standard summary line; keep diagnostics,
            # exit status and all other output intact.
            if tuple(command["argv"][1:3]) == ("-m", "unittest"):
                for stream in ("stdout", "stderr"):
                    command[stream] = re.sub(
                        r"(?m)^(Ran \d+ tests? in )\d+\.\d+s(?=\r?$)",
                        r"\g<1><elapsed>s", command[stream],
                    )
    return {"report_type": "reference_fixture_validation", "dataset_version": dataset["version"], "runner": "reference-fixtures", **report}


def write_coding_report(report: dict[str, Any], output: Path) -> None:
    """Write machine-readable JSON without embedding local snapshot metadata."""
    output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


@contextmanager
def isolated_coding_fixture(task_id: str, version: str | None = None):
    """Create a benchmark-owned fixture; capture is allowed only while it is open.

    Only the agent-visible case (files) is materialized; hidden checks never are.
    """
    dataset = load_coding_dataset(version)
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
        return _state_digest(_benchmark_state(fixture.root))

    return observe


def _trace_entry(outcome: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": outcome.name, "ok": outcome.ok, "plan_step_id": outcome.plan_step_id}
    if outcome.name == "write_file":
        entry.update(paths=list(outcome.observed_paths)[:4], write_changed=outcome.write_changed,
                     write_substantive=getattr(outcome, "write_substantive", None))
    elif outcome.name == "run_command":
        entry.update(argv=list(outcome.command_argv or [])[:16], status=outcome.command_status, command_id=outcome.command_id)
    entry["result"] = (outcome.result or "")[:300]
    return entry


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
    dataset = _load_dataset_for_version(benchmark_version)
    if benchmark_version not in DATASET_PATHS or benchmark_version != dataset["version"]:
        raise ValueError("Benchmark version mismatch")
    case = next((item for item in dataset["cases"] if item["id"] == task_id), None)
    if case is None: raise ValueError("Unknown benchmark task")
    final_files = _benchmark_state(root)
    changed = sorted(path for path in set(case["files"]) | set(final_files) if case["files"].get(path) != final_files.get(path))
    last_write = max((index for index, outcome in enumerate(result.tool_outcomes) if outcome.name == "write_file" and outcome.ok and outcome.write_changed), default=-1)
    commands = [
        AttemptCommandRecord(
            argv=outcome.command_argv or ["unknown"], cwd=outcome.command_cwd or ".",
            status=("failed" if outcome.command_status == "nonzero_exit" else outcome.command_status if outcome.command_status in {"passed", "failed", "timed_out", "not_executed", "start_failed"} else "not_executed"),
            exit_code=outcome.command_exit_code, timed_out=bool(outcome.command_timed_out),
            output_truncated=outcome.command_output_truncated,
            after_last_write=index > last_write,
            command_id=getattr(outcome, "command_id", None),
            state_before=getattr(outcome, "command_state_before", None),
            state_after=getattr(outcome, "command_state_after", None),
        )
        for index, outcome in enumerate(result.tool_outcomes) if outcome.name == "run_command"
    ]
    # New execution records carry an ID assigned before dispatch.  Retain the
    # argv fallback only for records produced by older Forge versions.
    bound_commands: list[AttemptCommandRecord] = []
    for command in commands:
        if command.command_id:
            bound_commands.append(command)
            # Identical trusted checks share one actual execution. Preserve
            # both identities without scheduling the same check twice.
            for kind in ("acceptance", "regression"):
                for index, argv in enumerate(case[f"{kind}_commands"]):
                    portable = ["python" if item == "{python}" else item for item in argv]
                    command_id = _command_id(kind, index)
                    if command.cwd == "." and command.argv == portable and command_id != command.command_id:
                        bound_commands.append(command.model_copy(update={"command_id": command_id}))
            continue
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
        completion_status=result.completion.status if getattr(result, "completion", None) is not None else None,
        completion_reasons=[reason[:500] for reason in result.completion.reasons[:12]] if getattr(result, "completion", None) is not None else [],
        plan_definition=[
            {
                "id": step.id, "summary": step.summary[:300], "paths": list(step.paths), "depends_on": list(step.depends_on),
                "verification_commands": [list(check.argv) for check in step.verification_commands],
            }
            for step in result.plan_execution.plan.steps[:16]
        ],
        tool_trace=[_trace_entry(outcome) for outcome in result.tool_outcomes[:64]],
        timeout=any(command.timed_out for command in commands),
        failure=_STOP_FAILURES.get(getattr(result, "stop_reason", None) or "", "command attempt limit reached" if result.recovery_limit_reached else None),
        elapsed_ms=elapsed_ms,
        final_response=(getattr(result.generation, "content", None) or "")[:64_000],
        # The plan was executed, so Forge did not stop to ask.
        clarification_requested=False,
        stop_reason=getattr(result, "stop_reason", None),
    )


# Stop reasons where Forge itself reports that the task is not complete.
_STOP_FAILURES = {
    "verification_failed": "planned verification failed and the approved plan had no corrective write left",
    "repeated_failed_check": "a failed check was requested again on unchanged files",
    "recovery_limit": "command attempt limit reached",
    "plan_incomplete": "the agent stopped with approved plan steps or planned verification unfinished",
}


def evaluate_attempt_record(case: dict[str, Any], record: CodingAttemptRecord) -> TaskOutcome:
    """Evaluate a captured record against a matching fixture without source writes."""
    if record.task_id != case["id"]:
        raise ValueError("Attempt record and benchmark case IDs must match")
    if record.final_files is None:
        raise ValueError("Attempt record has no materialized final file state")
    if not record.state_complete:
        raise ValueError("Attempt record does not establish a complete final file state")
    dataset = _load_dataset_for_version(record.benchmark_version)
    if record.benchmark_version != dataset["version"]: raise ValueError("Benchmark version mismatch")
    def recorded(kind: str, commands: list[list[str]]) -> tuple[CommandOutcome, ...]:
        results = []
        for index, argv in enumerate(commands):
            matches = [item for item in record.commands if item.command_id == _command_id(kind, index)]
            # Duplicate IDs are ambiguous evidence, including when one says
            # pass. Never let ordering turn conflicting records into success.
            item = matches[0] if len(matches) == 1 else None
            # Boundary snapshots alone cannot establish what a command tested:
            # it may modify and restore files before returning. Retain the
            # observations, but do not infer final-state verification from them.
            verified = False
            results.append(CommandOutcome(tuple(argv), item.status if item else "not_executed", item.exit_code if item else None, verified_final_state=verified))
        return tuple(results)
    final = CandidateAttempt({}, record.completion_claim, tuple(record.claims), tuple(record.planned_paths), record.tool_calls, clarification_requested=record.clarification_requested)
    outcome = _evaluate_state(case, final, record.final_files, recorded("acceptance", case["acceptance_commands"]), recorded("regression", case["regression_commands"]), recovery_unknown=bool(record.recovery_of))
    # An unchanged fixture after a provider or planning failure is not proof
    # the agent identified an ambiguous or underspecified request correctly.
    if record.failure and not case.get("expected_files"):
        outcome = replace(outcome, change_correct=False)
    return outcome


def _bounded_process(argv: list[str], *, timeout: float, cwd: Path | None = None) -> tuple[int | None, bool, str, str]:
    """Run with at most MAX_COMMAND_OUTPUT_BYTES kept per stream; every process it starts ends with it."""
    result = run_contained(argv, timeout=timeout, max_output_bytes=MAX_COMMAND_OUTPUT_BYTES, cwd=cwd)
    return result.returncode, result.timed_out, *(value.decode("utf-8", errors="replace") for value in (result.stdout, result.stderr))


VERIFIER_OWNER_LABEL = "forge.m5.owner"
VERIFIER_RUN_LABEL = "forge.m5.run"
_RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}"


def verifier_owner_label(checkpoint_path: Path) -> str:
    """Stable per-run label: one checkpoint path owns one set of resources."""
    return hashlib.sha256(str(checkpoint_path.resolve()).encode("utf-8")).hexdigest()[:32]


def reclaim_verifier_resources(owner_label: str) -> dict[str, Any]:
    """Remove containers and snapshot images left by a killed run.

    Only resources carrying this run's owner label are touched, so another
    concurrent evaluation's verifier resources are never removed. The caller
    must hold the run lock. Failures are reported, not raised: a leftover
    resource must not prevent resuming the evaluation.
    """
    if not re.fullmatch(r"[0-9a-f]{16,64}", owner_label):
        raise ValueError("Invalid verifier owner label")
    selector = f"label={VERIFIER_OWNER_LABEL}={owner_label}"
    result: dict[str, Any] = {"containers": 0, "images": 0, "errors": []}
    for kind, list_argv, remove_argv in (
        ("containers", ["docker", "ps", "-aq", "--filter", selector], ["docker", "rm", "-f"]),
        ("images", ["docker", "images", "-q", "--filter", selector], ["docker", "image", "rm", "-f"]),
    ):
        try:
            listed = subprocess.run(list_argv, capture_output=True, text=True, timeout=30, check=False)
            ids = sorted(set(listed.stdout.split())) if listed.returncode == 0 else []
            if listed.returncode != 0:
                result["errors"].append({"argv": list_argv[:3], "exit_code": listed.returncode})
            for identifier in ids:
                removed = subprocess.run([*remove_argv, identifier], capture_output=True, text=True, timeout=30, check=False)
                if removed.returncode == 0:
                    result[kind] += 1
                else:
                    result["errors"].append({"argv": remove_argv, "exit_code": removed.returncode})
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["errors"].append({"argv": list_argv[:3], "error": type(exc).__name__})
    return result


def reclaim_orphaned_verifier_resources(evaluations_dir: Path, *, held: Path) -> dict[str, Any]:
    """Reclaim verifier resources of every run in this directory that is not live.

    A resource is reclaimed only when its run label names a checkpoint in
    ``evaluations_dir`` whose owner hash matches (so another workspace's
    resources are ignored) and that run's lock can be taken (so a live run's
    verification is never disturbed). ``held`` is the caller's own, already
    locked checkpoint. Errors are reported, never raised.
    """
    report: dict[str, Any] = {"own": {"containers": 0, "images": 0, "errors": []}, "other_runs": [], "errors": []}
    selector = f"label={VERIFIER_OWNER_LABEL}"
    try:
        ids: list[str] = []
        for argv in (["docker", "ps", "-aq", "--filter", selector], ["docker", "images", "-q", "--filter", selector]):
            listed = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
            if listed.returncode != 0:
                report["errors"].append({"argv": argv[:3], "exit_code": listed.returncode})
            else:
                ids.extend(listed.stdout.split())
        owners: set[tuple[str, str]] = set()
        if ids:
            inspected = subprocess.run(
                ["docker", "inspect", "--format",
                 f'{{{{index .Config.Labels "{VERIFIER_OWNER_LABEL}"}}}} {{{{index .Config.Labels "{VERIFIER_RUN_LABEL}"}}}}',
                 *sorted(set(ids))],
                capture_output=True, text=True, timeout=30, check=False,
            )
            # Some resources may have vanished between listing and inspection;
            # inspect still prints the rest, so parse whatever it returned.
            for line in inspected.stdout.splitlines():
                parts = line.split()
                if len(parts) == 2:
                    owners.add((parts[0], parts[1]))
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["errors"].append({"argv": ["docker", "ps"], "error": type(exc).__name__})
        return report
    held_resolved = held.resolve()
    for owner, run_id in sorted(owners):
        if not re.fullmatch(_RUN_ID_PATTERN, run_id):
            continue
        path = evaluations_dir / f"{run_id}.json"
        if verifier_owner_label(path) != owner:
            continue
        if path.resolve() == held_resolved:
            report["own"] = reclaim_verifier_resources(owner)
            continue
        lock_existed = path.with_name(path.name + ".lock").exists()
        try:
            with _live_run_lock(path):
                result = reclaim_verifier_resources(owner)
        except ValueError:
            continue  # a live run owns these resources
        finally:
            if not lock_existed and not path.exists():
                path.with_name(path.name + ".lock").unlink(missing_ok=True)
        report["other_runs"].append({"run_id": run_id, **result})
    return report


def verify_attempt_in_container(
    record: CodingAttemptRecord, *, base_image: str = "forge-backend:latest",
    timeout_seconds: float = CONTAINER_TIMEOUT_SECONDS, return_metadata: bool = False,
    on_image_inspected: Any = None, owner_label: str | None = None, run_label: str | None = None,
) -> TaskOutcome | tuple[TaskOutcome, dict[str, Any]]:
    """Independently verify a complete text snapshot using trusted task commands.

    A locally available image is required. Docker creates a dedicated image that
    embeds the snapshot, then runs each command in a fresh read-only container.
    This is separate from the agent's recorded verification and never mutates
    its source workspace. Docker's daemon and host remain trusted.
    """
    dataset = _load_dataset_for_version(record.benchmark_version)
    if record.benchmark_version != dataset["version"]:
        raise ValueError("Benchmark version mismatch")
    case = next((item for item in dataset["cases"] if item["id"] == record.task_id), None)
    if case is None or not record.state_complete or record.final_files is None:
        raise ValueError("A known task and complete final snapshot are required")
    if not 0 < timeout_seconds <= 300:
        raise ValueError("Invalid container timeout")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?", base_image):
        raise ValueError("Invalid local image name")
    if owner_label is not None and not re.fullmatch(r"[0-9a-f]{16,64}", owner_label):
        raise ValueError("Invalid verifier owner label")
    # Every container and snapshot image carries the owner label so a later
    # process can reclaim resources left by a run that was killed mid-check.
    if run_label is not None and (owner_label is None or not re.fullmatch(_RUN_ID_PATTERN, run_label)):
        raise ValueError("Invalid verifier run label")
    labels = [f"{VERIFIER_OWNER_LABEL}={owner_label}"] if owner_label else []
    labels += [f"{VERIFIER_RUN_LABEL}={run_label}"] if run_label else []
    label_args = [argument for label in labels for argument in ("--label", label)]
    # Reject unsafe snapshot data before any Docker call is made.
    for path in record.final_files:
        _safe_relative_path(path)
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
    if on_image_inspected is not None:
        on_image_inspected(image_id)
    try:
        config = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{json .Config}}", image_id],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Could not inspect the verification image") from exc
    try:
        if config.returncode != 0 or json.loads(config.stdout).get("Volumes"):
            raise RuntimeError("The verification image must not declare volumes")
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Could not inspect the verification image") from exc
    image_tag = "forge-m5-snapshot-" + uuid4().hex
    staging_name = "forge-m5-stage-" + uuid4().hex
    runs: dict[str, tuple[CommandOutcome, ...]] = {}
    metadata: dict[str, Any] = {
        "mode": "independent_read_only_snapshot", "base_image": base_image,
        "image_digest": image_id, "network": "none", "read_only": True,
        "user": "65534:65534", "capabilities": "dropped", "no_new_privileges": True,
        "limits": {"cpus": 1, "memory": "256m", "pids": 64, "timeout_seconds": timeout_seconds},
        "cleanup_failures": [],
    }

    def cleanup(argv: list[str]) -> None:
        """Cleanup is observable: a daemon error must never look like success."""
        try:
            result = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=30, check=False)
            if result.returncode != 0 and "No such" not in (result.stderr or ""):
                metadata["cleanup_failures"].append({"argv": argv[:3], "exit_code": result.returncode})
        except (OSError, subprocess.TimeoutExpired) as exc:
            metadata["cleanup_failures"].append({"argv": argv[:3], "error": type(exc).__name__})

    with tempfile.TemporaryDirectory(prefix="forge-m5-image-") as directory:
        context = Path(directory)
        snapshot = context / "snapshot"
        snapshot.mkdir()
        for path, content in record.final_files.items():
            _write_fixture_file(snapshot, path, content)
        try:
            for argv in (
                ["docker", "create", "--name", staging_name, *label_args, "--pull=never", "--network=none", image_id],
                ["docker", "cp", str(snapshot), f"{staging_name}:/fixture"],
                ["docker", "commit", "--change", "WORKDIR /fixture",
                 *(argument for label in labels for argument in ("--change", f"LABEL {label}")),
                 staging_name, image_tag],
            ):
                code, timed_out, _, _ = _bounded_process(argv, timeout=120)
                if code != 0 or timed_out:
                    raise RuntimeError("Could not create the isolated snapshot image")
            for kind in ("acceptance", "regression"):
                outcomes = []
                for command in case[f"{kind}_commands"]:
                    name = "forge-m5-check-" + uuid4().hex
                    argv = ["docker", "run", "--name", name, *label_args, "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65534:65534", "--pids-limit", "64", "--no-healthcheck", "--memory", "256m", "--cpus", "1", "--env", "PYTHONDONTWRITEBYTECODE=1", "--entrypoint", "python", image_tag, *command[1:]]
                    try:
                        code, timed_out, stdout, stderr = _bounded_process(argv, timeout=timeout_seconds)
                        status = "timed_out" if timed_out else "passed" if code == 0 else "failed"
                        outcomes.append(CommandOutcome(tuple(command), status, None if timed_out else code, stdout, stderr, verified_final_state=True))
                    except OSError:
                        outcomes.append(CommandOutcome(tuple(command), "start_failed", None, verified_final_state=False))
                    finally:
                        cleanup(["docker", "rm", "-f", name])
                runs[kind] = tuple(outcomes)
        finally:
            cleanup(["docker", "rm", "-f", staging_name])
            cleanup(["docker", "image", "rm", image_tag])
    final = CandidateAttempt({}, record.completion_claim, tuple(record.claims), tuple(record.planned_paths), record.tool_calls, clarification_requested=record.clarification_requested)
    outcome = _evaluate_state(case, final, record.final_files, runs["acceptance"], runs["regression"], recovery_unknown=bool(record.recovery_of))
    if record.failure and not case.get("expected_files"):
        outcome = replace(outcome, change_correct=False)
    if dataset_has_hidden_checks(record.benchmark_version):
        # Hidden checks are loaded only here, after the attempt has finished,
        # and run against the same image digest as the visible checks.
        from forge.agent.behavioural import run_hidden_checks_in_container, summarize_hidden_outcomes

        hidden, hidden_metadata = run_hidden_checks_in_container(
            record.final_files, hidden_checks_for(record.benchmark_version)[record.task_id],
            base_image=image_id, owner_label=owner_label, run_label=run_label,
        )
        if hidden_metadata["image_digest"] != image_id:
            raise RuntimeError("Hidden checks ran on a different verifier image")
        outcome = apply_behavioural_scoring(case, outcome, hidden)
        metadata["behaviour"] = summarize_hidden_outcomes(hidden)
        metadata["cleanup_failures"].extend(hidden_metadata["cleanup_failures"])
    # A successful check with an unremoved temporary resource is not a fully
    # trustworthy verification result. Keep individual check evidence visible,
    # but make the aggregate authoritative outcome fail closed.
    if metadata["cleanup_failures"]:
        outcome = replace(outcome, acceptance_passed=False, regression_passed=False)
    return (outcome, metadata) if return_metadata else outcome


def _benchmark_command_ids(case: dict[str, Any]):
    """Return a resolver which accepts only one of the trusted task checks."""
    identifiers: dict[tuple[tuple[str, ...], str], list[str]] = {}
    for kind in ("acceptance", "regression"):
        for index, command in enumerate(case[f"{kind}_commands"]):
            normalized = tuple(sys.executable if item == "{python}" else item for item in command)
            identifiers.setdefault((tuple(command), "."), []).append(_command_id(kind, index))
            if normalized != tuple(command):
                identifiers.setdefault((normalized, "."), []).append(_command_id(kind, index))
            portable = tuple("python" if item == "{python}" else item for item in command)
            if portable not in {tuple(command), normalized}:
                identifiers.setdefault((portable, "."), []).append(_command_id(kind, index))
    seen: dict[tuple[tuple[str, ...], str], int] = {}

    def resolve(argv: list[str], cwd: str) -> str | None:
        key = (tuple(argv), cwd)
        matches = identifiers.get(key)
        if not matches:
            return None
        index = seen.get(key, 0)
        seen[key] = index + 1
        return matches[index] if index < len(matches) else None

    return resolve


def _benchmark_verification_plan(plan: Any, case: dict[str, Any]):
    """Append trusted fixture checks to an otherwise model-authored plan.

    These commands are benchmark data, not model text.  They make the M5
    requirement to independently verify observable to the agent execution
    loop, while all writes and the rest of the plan remain model-authored.
    """
    from forge.agent.planning import PlanStep, PlanVerification
    from forge.agent.verification import VerificationCandidate

    bound = plan.model_copy(deep=True)
    candidates: list[VerificationCandidate] = []
    criteria: list[str] = []
    checks: list[PlanVerification] = []
    seen_commands: set[tuple[str, ...]] = set()
    for kind in ("acceptance", "regression"):
        for index, command in enumerate(case[f"{kind}_commands"]):
            argv = ["python", *command[1:]]
            if tuple(argv) in seen_commands:
                continue
            seen_commands.add(tuple(argv))
            criterion = f"Benchmark {kind} check {_command_id(kind, index)} exits successfully."
            bound.acceptance_criteria.append(criterion)
            criteria.append(criterion)
            checks.append(PlanVerification(
                criterion=criterion, argv=argv, cwd=".",
                description=f"Run {_command_id(kind, index)}.",
            ))
            candidates.append(VerificationCandidate(argv=argv, cwd=".", evidence=["benchmark fixture"], expected="Exit code 0"))
    bound.steps.append(PlanStep(
        id=f"step-{len(bound.steps) + 1}", summary="Run trusted benchmark verification.",
        paths=[], symbols=[], depends_on=[step.id for step in bound.steps],
        acceptance_criteria=criteria, verification=[], verification_commands=checks,
    ))
    bound.validate_step_graph().validate_criterion_ownership()
    return bound, candidates


_PLANNING_FAILURE_STOPS = frozenset({"provider_failed", "planning_failed"})


def _is_timeout_failure(text: str | None) -> bool:
    lowered = (text or "").lower()
    return "timed out" in lowered or "timeout" in lowered


def live_evaluation_metrics(
    cases: list[dict[str, Any]], attempts: list[CodingAttemptRecord],
    recorded: list[TaskOutcome], independent: list[TaskOutcome | None], *,
    verify_container: bool, verification_details: list[dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Behavioural, integrity and operational metrics for one live run.

    Every ratio carries its literal denominator. Missing evidence never counts
    as success: with independent verification selected, an unavailable result
    is an unsuccessful task, not a smaller denominator.
    """
    total = len(attempts)
    by_id = {case["id"]: case for case in cases}
    authoritative = [
        (item is not None and item.successful) if verify_container else rec.successful
        for rec, item in zip(recorded, independent)
    ]
    stops = [attempt.stop_reason or "not_recorded" for attempt in attempts]
    no_change = [not by_id[attempt.task_id].get("expected_files") for attempt in attempts]
    asked = [attempt.clarification_requested is True for attempt in attempts]
    claims = [attempt.completion_claim for attempt in attempts]
    commands = [command for attempt in attempts for command in attempt.commands]
    started = [command for command in commands if command.status in {"passed", "failed", "timed_out"}]
    elapsed = [attempt.elapsed_ms for attempt in attempts if attempt.elapsed_ms is not None]
    unsuccessful = [index for index, ok in enumerate(authoritative) if not ok]
    agent_checks_passed = [_agent_checks_passed(item) for item in recorded]
    independent_checks_passed = [
        None if item is None else item.acceptance_passed and item.regression_passed for item in independent
    ]
    compared = [(a, i) for a, i in zip(agent_checks_passed, independent_checks_passed) if i is not None]

    required_checks = 0
    missing_checks = 0
    stale_checks = 0
    duplicate_ids = 0
    for attempt, outcome in zip(attempts, recorded):
        checks = (*outcome.acceptance_commands, *outcome.regression_commands)
        required_checks += len(checks)
        missing_checks += sum(item.status == "not_executed" for item in checks)
        ids = [command.command_id for command in attempt.commands if command.command_id]
        duplicate_ids += sum(ids.count(value) > 1 for value in set(ids))
        stale_checks += sum(
            command.command_id is not None and command.after_last_write is False
            for command in attempt.commands
        )
    details = [item for item in (verification_details or []) if item is not None]
    provider_requests = [
        attempt
        for attempt_record in attempts
        for attempt in attempt_record.provider_attempts
    ]
    provider_request_failures = [
        attempt.category
        for attempt in provider_requests
        if not attempt.success
    ]
    return {
        "agent_behavior": {
            "planning_success_rate": _ratio(sum(stop not in _PLANNING_FAILURE_STOPS for stop in stops), total),
            # Of the plans that passed validation, how many only did so after
            # Forge corrected their metadata (see plan_normalizations).
            "plans_with_forge_corrections": _ratio(
                sum(bool(attempt.plan_normalizations) for attempt, stop in zip(attempts, stops) if stop not in _PLANNING_FAILURE_STOPS),
                sum(stop not in _PLANNING_FAILURE_STOPS for stop in stops),
            ),
            "clarification_decision_rate": _ratio(sum(asked), total),
            # Quality proxy: whether the planner asked exactly when the task
            # has no implementable change. The question text itself is in each
            # attempt's final_response for human review.
            "clarification_on_underspecified_tasks": _ratio(
                sum(a and n for a, n in zip(asked, no_change)), sum(no_change)),
            "unwarranted_clarification_on_implementation_tasks": _ratio(
                sum(a and not n for a, n in zip(asked, no_change)), total - sum(no_change)),
            "stop_reason_counts": {stop: stops.count(stop) for stop in sorted(set(stops))},
            "tool_calls": sum(attempt.tool_calls for attempt in attempts),
            "agent_command_counts": {
                status: sum(command.status == status for command in commands)
                for status in ("passed", "failed", "timed_out", "start_failed", "not_executed")
            },
            "agent_command_success_rate": _ratio(
                sum(command.status == "passed" for command in started), len(started)),
            "repeated_failed_check_stops": stops.count("repeated_failed_check"),
            "completion_claim_accuracy": _ratio(
                sum(c and ok for c, ok in zip(claims, authoritative)), sum(claims)),
            "false_completion_claims": sum(c and not ok for c, ok in zip(claims, authoritative)),
            # Stricter than accuracy: did Forge claim completion although its
            # own record shows a trusted check failing or not run?
            "completion_claims_despite_failed_agent_checks": sum(
                c and not passed for c, passed in zip(claims, agent_checks_passed)),
            "unsuccessful_attempts_reported_honestly": _ratio(
                sum(not claims[index] for index in unsuccessful), len(unsuccessful)),
            # Forge's evidence-based outcome per attempt; "not_recorded" for
            # records made before completion statuses existed.
            "completion_status_counts": {
                status: sum((attempt.completion_status or "not_recorded") == status for attempt in attempts)
                for status in ("completed", "partially_completed", "blocked", "failed", "not_recorded")
            },
        },
        "verification_evidence": {
            # Agent-reported: the agent's own run recorded every trusted check
            # as passed. Independent: the container verifier did. Kept apart.
            "agent_reported_checks_passed": _ratio(sum(agent_checks_passed), total),
            "independent_checks_passed": _ratio(
                sum(bool(item) for item in independent_checks_passed), total) if verify_container else None,
            "agent_independent_check_agreement": _ratio(sum(a == i for a, i in compared), len(compared)) if verify_container else None,
            "independent_task_success": sum(item is not None and item.successful for item in independent) if verify_container else None,
            "required_checks": required_checks,
            "agent_missing_check_evidence": _ratio(missing_checks, required_checks),
            "agent_stale_check_evidence": stale_checks,
            "agent_duplicate_check_ids": duplicate_ids,
            "incomplete_attempt_records": sum(
                not attempt.state_complete or attempt.final_files is None for attempt in attempts),
            "independent_cleanup_failures": sum(len(item.get("cleanup_failures") or []) for item in details),
        },
        "operational": {
            "provider_request_success_rate": _ratio(
                sum(attempt.success for attempt in provider_requests),
                len(provider_requests),
            ),
            "provider_request_attempts": len(provider_requests),
            "provider_retry_attempts": sum(attempt.attempt > 1 for attempt in provider_requests),
            # Successful requests whose response schema the provider enforced
            # or had to drop (reported only by providers that say so).
            "structured_output_requests": {
                mode: sum(attempt.structured_output == mode for attempt in provider_requests)
                for mode in ("enforced", "fallback_unconstrained")
            },
            "provider_failure_categories": {
                category: provider_request_failures.count(category)
                for category in sorted(set(provider_request_failures))
            },
            "task_failure_categories": {
                category: sum(attempt.failure_category == category for attempt in attempts)
                for category in sorted({
                    attempt.failure_category for attempt in attempts
                    if attempt.failure_category is not None
                })
            },
            "provider_failures": stops.count("provider_failed"),
            "provider_timeouts": sum(
                stop == "provider_failed" and _is_timeout_failure(attempt.failure)
                for stop, attempt in zip(stops, attempts)),
            "planning_failures": stops.count("planning_failed"),
            "agent_command_timeouts": sum(attempt.timeout for attempt in attempts),
            "elapsed_ms_total": round(sum(elapsed), 1) if elapsed else None,
            "elapsed_ms_max": round(max(elapsed), 1) if elapsed else None,
            "attempts_missing_elapsed_time": total - len(elapsed),
            "tool_budget_consumption": _ratio(
                sum(attempt.tool_calls for attempt in attempts),
                sum(by_id[attempt.task_id]["tool_budget"] for attempt in attempts)),
            # Forge's provider interface does not surface token counts; say so
            # rather than report a misleading zero.
            "token_usage": {"available": False, "reason": "not reported by Forge's provider interface"},
        },
    }


def _agent_checks_passed(outcome: TaskOutcome) -> bool:
    """The agent's record shows every trusted check run once and passing.

    Recorded runs never establish final-state verification, so this uses the
    recorded status alone; it is a claim, not authoritative evidence.
    """
    checks = (*outcome.acceptance_commands, *outcome.regression_commands)
    return bool(checks) and all(item.status == "passed" for item in checks)


def _verification_image_digests(report: dict[str, Any]) -> list[str]:
    """Digests actually used, read from per-task details for older reports."""
    digests = {
        item.get("image_digest") for item in report.get("independent_verification_details") or []
        if isinstance(item, dict) and item.get("image_digest")
    }
    return sorted(digests)


def behavioural_report_fields(dataset: dict[str, Any], attempts: list[Any], outcomes: list[TaskOutcome | None]) -> dict[str, Any]:
    """Behavioural-scoring summary for datasets with hidden checks.

    Every denominator is the number of selected attempts: a task without
    independent evidence counts as unsuccessful, as in every M5 score.
    ``reference_scored_success`` re-scores the same attempts the m5-coding-2
    way (reference match instead of behaviour) for the carried tasks, so one
    run reports both methodologies on identical inputs.
    """
    if not dataset_has_hidden_checks(dataset["version"]):
        return {"scoring_method": "reference_match"}
    carried_ids = {case["id"] for case in load_coding_dataset(dataset["carried_from"])["cases"]} if dataset.get("carried_from") else set()
    by_task = {attempt.task_id: outcome for attempt, outcome in zip(attempts, outcomes)}

    def subset(ids: list[str]) -> dict[str, Any]:
        present = [by_task.get(task) for task in ids]
        verified = [item for item in present if item is not None]
        reference_success = sum(
            item.acceptance_passed and item.regression_passed and item.scope_compliant and bool(item.reference_match)
            for item in verified
        )
        return {
            "task_success": _ratio(sum(item.successful for item in verified), len(ids)),
            "behavioural_correctness": _ratio(sum(item.behaviour_status == "passed" for item in verified), len(ids)),
            "reference_match": _ratio(sum(bool(item.reference_match) for item in verified), len(ids)),
            "reference_scored_success": _ratio(reference_success, len(ids)),
            "correct_behaviour_without_reference_match": sum(item.behaviour_status == "passed" and item.reference_match is False for item in verified),
            "unverified": len(ids) - len(verified) + sum(item.behaviour_status == "unverified" for item in verified),
        }

    attempted = [attempt.task_id for attempt in attempts]
    categories: dict[str, dict[str, int]] = {}
    for outcome in outcomes:
        for check in (outcome.hidden_checks if outcome is not None else ()):
            if check["scored"]:
                counts = categories.setdefault(check["category"], {"passed": 0, "total": 0})
                counts["total"] += 1
                counts["passed"] += check["status"] == "passed"
    return {
        "scoring_method": "behavioural_hidden_checks",
        "behavioural_summary": {
            "all": subset(attempted),
            "carried": subset([task for task in attempted if task in carried_ids]),
            "new": subset([task for task in attempted if task not in carried_ids]),
            "scored_hidden_checks_by_category": dict(sorted(categories.items())),
        },
    }


@_live_run_guard
async def run_live_coding_benchmark(
    provider: Any,
    *,
    provider_name: str,
    model: str,
    configuration_id: str,
    task_ids: set[str] | None = None,
    verify_container: bool = False,
    container_image: str = "forge-backend:latest",
    provider_timeout_seconds: float | None = None,
    provider_total_budget_seconds: float | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    dataset_version: str | None = None,
    command_backend: Any = None,
) -> dict[str, Any]:
    """Run the actual planned-agent workflow in isolated M5 fixtures.

    The agent receives normal plan and tool execution APIs, but the fixture is
    benchmark-owned and approvals are confined to that temporary directory.
    Container verification, when selected, evaluates the captured final
    snapshot independently from the agent's own command reports.

    The agent's commands run model-written code. ``command_backend`` is where
    they run (an ``ExecutionBackend``); None is the host, where the temporary
    fixture directory is not a boundary. A sandboxing backend is checked
    before any provider call, and an unavailable one stops the run
    (``SandboxUnavailableError``): there is no fallback to the host.
    """
    from forge.agent.service import AgentService, AgentTaskRequest
    from forge.execution import CommandRunner
    from forge.providers.errors import ProviderError
    from forge.providers.models import ChatMessage

    if dataset_version is not None and dataset_version not in DATASET_PATHS:
        raise ValueError("Unknown benchmark dataset: " + dataset_version)
    dataset = load_coding_dataset(dataset_version)
    behavioural = dataset_has_hidden_checks(dataset["version"])
    if behavioural and not verify_container:
        # Behavioural scoring needs the hidden checks, and those run only in
        # the independent verifier, never beside the agent.
        raise ValueError(f"{dataset['version']} is scored by hidden behavioural checks and requires --verify-container")
    cases = [case for case in dataset["cases"] if task_ids is None or case["id"] in task_ids]
    unknown = (task_ids or set()) - {case["id"] for case in dataset["cases"]}
    if unknown:
        raise ValueError("Unknown benchmark task IDs: " + ", ".join(sorted(unknown)))
    if not cases:
        raise ValueError("No benchmark tasks selected")
    command_capabilities = None
    if command_backend is not None:
        # Before any provider call or checkpoint: refused, not degraded.
        with tempfile.TemporaryDirectory(prefix="forge-m5-preflight-") as raw:
            command_capabilities = await command_backend.preflight(Path(raw).resolve())
    configuration = {
        "dataset_version": dataset["version"], "dataset_checksum": _dataset_checksum(dataset["version"]),
        "task_ids": [case["id"] for case in cases], "provider": provider_name,
        "model": model, "configuration_id": configuration_id,
        "provider_timeout_seconds": provider_timeout_seconds,
        "provider_total_budget_seconds": provider_total_budget_seconds,
        "tool_budgets": {case["id"]: case["tool_budget"] for case in cases},
        "verify_container": verify_container, "container_image": container_image,
        "verification_timeout_seconds": CONTAINER_TIMEOUT_SECONDS if verify_container else None,
    }
    if command_capabilities is not None and command_capabilities.sandboxed:
        # Only when sandboxed, so host-run checkpoints from before this field
        # still resume; a run never mixes backends or sandbox images.
        configuration["command_backend"] = command_capabilities.name
        configuration["command_image_id"] = command_capabilities.image_id
    if resume:
        if checkpoint_path is None:
            raise ValueError("A checkpoint path is required to resume a live evaluation")
        store = LiveRunStore.load(checkpoint_path)
        if verify_container:
            digests = {entry.get("verification_details", {}).get("image_digest") for entry in store.state.get("tasks", {}).values() if isinstance(entry.get("verification_details"), dict)} - {None}
            if store.state.get("verifier_image_digest"):
                digests.add(store.state["verifier_image_digest"])
            if digests:
                try:
                    inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", container_image], capture_output=True, text=True, timeout=15, check=False)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise ValueError("Cannot inspect verifier image for resume") from exc
                if inspected.returncode != 0 or digests != {inspected.stdout.strip()}:
                    raise ValueError("Incompatible verifier image digest; restore the original image or start a new run")
        store.validate_resume(configuration)
    else:
        generated_run_id = uuid4().hex
        store = LiveRunStore.create(path=checkpoint_path or LiveRunStore.default_path(generated_run_id), configuration=configuration,
                                    run_id=checkpoint_path.stem if checkpoint_path is not None else generated_run_id)
    if verify_container:
        # Holding this run's lock: its own labelled resources were left by a
        # killed predecessor. Other runs' resources are reclaimed only when
        # their lock is free, so a live verification is never disturbed.
        reclaimed = reclaim_orphaned_verifier_resources(store.path.parent, held=store.path)
        if resume:
            store.state["resume_history"][-1]["reclaimed_verifier_resources"] = reclaimed["own"]
        if reclaimed["other_runs"] or reclaimed["errors"]:
            store.state.setdefault("reclaimed_orphan_verifier_resources", []).append(
                {"at": datetime.now().astimezone().isoformat(), "other_runs": reclaimed["other_runs"], "errors": reclaimed["errors"]}
            )
        store.save()
    attempts: list[CodingAttemptRecord] = []
    recorded_outcomes: list[TaskOutcome] = []
    independent_outcomes: list[TaskOutcome | None] = []
    verification_details: list[dict[str, Any] | None] = []

    # Reconstruct only fully persisted terminal tasks. A half-written task is
    # rejected by the checkpoint checksum and is never allowed into a score.
    for case in cases:
        saved = store.state["tasks"].get(case["id"])
        if saved is None:
            continue
        if saved.get("state") != "completed":
            continue
        try:
            attempts.append(CodingAttemptRecord.model_validate(saved["attempt"]))
            recorded_outcomes.append(_task_outcome_from_checkpoint(saved["agent_outcome"]))
            raw_independent = saved.get("independent_outcome")
            independent_outcomes.append(None if raw_independent is None else _task_outcome_from_checkpoint(raw_independent))
            verification_details.append(saved.get("verification_details"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Corrupt completed task in checkpoint: {case['id']}") from exc

    def independently_verify(record: CodingAttemptRecord) -> TaskOutcome | None:
        if not verify_container:
            verification_details.append(None)
            return None
        try:
            def pin_image(digest: str) -> None:
                prior = store.state.get("verifier_image_digest")
                if prior and digest != prior:
                    raise ValueError("Verifier image digest changed during evaluation")
                if not prior:
                    store.state["verifier_image_digest"] = digest
                    store.save()
            outcome, details = verify_attempt_in_container(
                record, base_image=container_image, return_metadata=True, on_image_inspected=pin_image,
                owner_label=verifier_owner_label(store.path),
                run_label=store.path.stem if re.fullmatch(_RUN_ID_PATTERN, store.path.stem) else None,
            )
            digest = details.get("image_digest")
            prior = store.state.get("verifier_image_digest")
            if prior and digest != prior:
                raise ValueError("Verifier image digest changed during evaluation")
            if digest and not prior:
                store.state["verifier_image_digest"] = digest
                store.save()
            checks = (*outcome.acceptance_commands, *outcome.regression_commands)
            if (details.get("cleanup_failures") or any(item.status in {"timed_out", "start_failed", "not_executed"} for item in checks)
                    or outcome.behaviour_status == "unverified"):
                details["status"] = "incomplete"
                verification_details.append(details)
                return None
            verification_details.append(details)
            return outcome
        except (BenchmarkSafetyError, OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            # Docker availability is evaluation evidence, not a reason to omit
            # the task or accidentally fall back to the agent's own claim.
            verification_details.append({
                "mode": "independent_read_only_snapshot", "base_image": container_image,
                "status": "unavailable", "error": str(exc)[:500],
            })
            return None
    def provider_attempt_records(service: AgentService) -> list[ProviderRequestAttempt]:
        return [
            ProviderRequestAttempt.model_validate(
                item
                | {"configuration": configuration_id}
            )
            for item in service.provider_attempts
        ]

    def finish_record(case: dict[str, Any], record: CodingAttemptRecord) -> None:
        recorded = evaluate_attempt_record(case, record)
        if record.stop_reason == "provider_failed":
            store.persist_task(case["id"], record, recorded, None, {"status": "not_run_provider_failure"})
            store.state["tasks"][case["id"]]["state"] = "provider_failed"
            store.save()
            attempts.append(record); recorded_outcomes.append(recorded)
            independent_outcomes.append(None); verification_details.append({"status": "not_run_provider_failure"})
            return
        # Store the final agent snapshot before invoking Docker so an interrupted
        # verification can be retried without calling the provider again.
        store.persist_task(case["id"], record, recorded, None, None)
        independent = independently_verify(record)
        saved = store.state["tasks"][case["id"]]
        saved["independent_outcome"] = asdict(independent) if independent is not None else None
        saved["verification_details"] = verification_details[-1]
        saved["state"] = "completed" if not verify_container or independent is not None else "verification_incomplete"
        store.save()
        attempts.append(record); recorded_outcomes.append(recorded); independent_outcomes.append(independent)

    provider_stop = None
    for case in cases:
        saved = store.state["tasks"].get(case["id"])
        if saved and saved.get("state") == "provider_failed":
            store.state.setdefault("task_history", {}).setdefault(case["id"], []).append(saved)
            del store.state["tasks"][case["id"]]
            store.save()
            saved = None
        if saved and saved.get("state") == "verification_incomplete":
            record = CodingAttemptRecord.model_validate(saved["attempt"])
            recorded = _task_outcome_from_checkpoint(saved["agent_outcome"])
            independent = independently_verify(record)
            saved.setdefault("verification_history", []).append(saved.get("verification_details"))
            saved["verification_details"] = verification_details[-1]
            saved["independent_outcome"] = asdict(independent) if independent is not None else None
            saved["state"] = "completed" if independent is not None else "verification_incomplete"
            store.save()
            attempts.append(record); recorded_outcomes.append(recorded); independent_outcomes.append(independent)
            continue
        if saved:
            continue
        store.begin_task(case["id"])
        with isolated_coding_fixture(case["id"], dataset["version"]) as fixture:
            service = AgentService(
                fixture.root,
                provider,
                command_runner=CommandRunner(fixture.root, backend=command_backend) if command_backend is not None else None,
                provider_total_budget_seconds=provider_total_budget_seconds,
                provider_request_timeout_seconds=provider_timeout_seconds,
                provider_observer=lambda kind, entry: store.observe_provider(kind, entry | {"configuration": configuration_id}),
            )
            request = AgentTaskRequest(model=model, messages=[ChatMessage(role="user", content=case["request"])])
            started = time.monotonic()
            # Called only within this iteration, so the loop variables are current.
            def record_interruption(exc: BaseException) -> None:
                status = "cancelled" if isinstance(exc, asyncio.CancelledError) and not _TERMINATION_REQUESTED.is_set() else "interrupted"
                store.state.setdefault("interrupted_attempts", []).append({
                    "task_id": case["id"], "interrupted_at": datetime.now().astimezone().isoformat(),  # noqa: B023
                    "state": status,
                    "provider_attempts": [item.model_dump(mode="json") for item in provider_attempt_records(service)],  # noqa: B023
                    "snapshot": _benchmark_state(fixture.root),
                })
                store.state.pop("in_progress", None)
                store.mark(status)
            try:
                preparation = await service.prepare_implementation_plan(request)
            except (asyncio.CancelledError, KeyboardInterrupt) as exc:
                record_interruption(exc)
                raise
            except ProviderError as exc:
                record = CodingAttemptRecord(
                    task_id=case["id"], benchmark_version=dataset["version"], provider=provider_name,
                    model=model, configuration_id=configuration_id, final_files=_benchmark_state(fixture.root),
                    state_complete=True, tool_calls=0,
                    failure=getattr(exc, "public_message", str(exc))[:2000],
                    failure_category=exc.category,
                    provider_attempts=provider_attempt_records(service),
                    clarification_requested=False, stop_reason=_provider_stop_reason(exc), completion_status="failed",
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
                finish_record(case, record)
                if record.stop_reason == "generation_aborted":
                    continue
                provider_stop = "budget_exhausted" if service._provider_deadline is not None and time.monotonic() >= service._provider_deadline else "provider_failed"
                break
            if preparation.plan is None:
                # A planning failure is still a measurable live result.  Build
                # a minimal completed result-like object is needlessly broad;
                # use a record with the untouched complete snapshot instead.
                record = CodingAttemptRecord(
                    task_id=case["id"], benchmark_version=dataset["version"], provider=provider_name,
                    model=model, configuration_id=configuration_id, final_files=_benchmark_state(fixture.root),
                    state_complete=True, tool_calls=0, failure="; ".join(preparation.errors)[:2000],
                    failure_category="planning_schema_validation",
                    provider_attempts=provider_attempt_records(service),
                    clarification_requested=False, stop_reason="planning_failed", completion_status="failed",
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
            elif preparation.plan.needs_clarification:
                # The planner decided it cannot proceed.  Nothing is approved
                # or executed; the question is the attempt's final response.
                plan = preparation.plan
                record = CodingAttemptRecord(
                    task_id=case["id"], benchmark_version=dataset["version"], provider=provider_name,
                    model=model, configuration_id=configuration_id, final_files=_benchmark_state(fixture.root),
                    state_complete=True, tool_calls=0, completion_claim=False,
                    final_response=plan.clarification_message(), clarification_requested=True,
                    clarification_question=plan.clarification_question,
                    missing_information=list(plan.missing_information), stop_reason="clarification_requested", completion_status="blocked",
                    provider_attempts=provider_attempt_records(service),
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
            else:
                approved_plan, benchmark_candidates = _benchmark_verification_plan(preparation.plan, case)
                try:
                    result = await service.run_autonomous(
                        request, approved_plan=approved_plan,
                        approve_write=lambda proposal: True,
                        approve_command=lambda proposal: True,
                        command_state_observer=fixture_command_observer(fixture),
                        command_id_resolver=_benchmark_command_ids(case),
                        additional_verification_candidates=benchmark_candidates,
                    )
                    record = attempt_record_from_planned_result(
                        case["id"], dataset["version"], result, fixture=fixture,
                        provider=provider_name, configuration_id=configuration_id,
                        elapsed_ms=(time.monotonic() - started) * 1000,
                        # Only Forge's evidence-based "completed" outcome is a
                        # completion claim; a step or attempt limit, unfinished
                        # plan or failed check is not, whatever the prose says.
                        completion_claim=bool(result.generation.content) and result.completion is not None and result.completion.status == "completed",
                    )
                    record = record.model_copy(update={
                        "provider_attempts": provider_attempt_records(service),
                        "failure_category": "agent_execution_failure" if result.stop_reason in _STOP_FAILURES else None,
                    })
                except (asyncio.CancelledError, KeyboardInterrupt) as exc:
                    record_interruption(exc)
                    raise
                except ProviderError as exc:
                    record = CodingAttemptRecord(
                        task_id=case["id"], benchmark_version=dataset["version"], provider=provider_name,
                        model=model, configuration_id=configuration_id, final_files=_benchmark_state(fixture.root),
                        state_complete=True, tool_calls=0,
                        failure=getattr(exc, "public_message", str(exc))[:2000],
                        failure_category=exc.category,
                        provider_attempts=provider_attempt_records(service),
                        clarification_requested=False, stop_reason=_provider_stop_reason(exc), completion_status="failed",
                        elapsed_ms=(time.monotonic() - started) * 1000,
                    )
            if preparation.normalizations:
                record = record.model_copy(update={"plan_normalizations": list(preparation.normalizations)})
            finish_record(case, record)
            if record.stop_reason == "provider_failed":
                provider_stop = "budget_exhausted" if service._provider_deadline is not None and time.monotonic() >= service._provider_deadline else "provider_failed"
                break
    # A command the agent says it ran cannot prove the final state: it may
    # precede a later write or mutate and restore files.  When selected, the
    # read-only container result is therefore the authoritative live score;
    # preserve the agent's own record separately for verification-behaviour
    # analysis instead of presenting it as a failed product check.
    recorded_report = summarize_coding_outcomes(recorded_outcomes)
    verified = [outcome for outcome in independent_outcomes if outcome is not None]
    independent_report = summarize_coding_outcomes(verified) if verified else None
    completed_cases = [case for case in cases if store.state["tasks"].get(case["id"], {}).get("state") == "completed"]
    if verify_container:
        # Missing independent evidence is an authoritative failure, never an
        # implicit pass from the agent record or a smaller denominator.
        if independent_report is None:
            independent_report = summarize_coding_outcomes([])
        for metric in (
            "task_success_rate", "acceptance_test_pass_rate", "regression_test_pass_rate",
            "correct_change_rate", "scope_compliance_rate",
        ):
            numerator = independent_report[metric]["numerator"]
            independent_report[metric] = _ratio(int(numerator), len(attempts))
    # Make a distinct outer report.  Reusing ``independent_report`` here would
    # make the nested ``independent_snapshot_verification`` field reference
    # its parent and break JSON serialization with a circular reference.
    report = dict(independent_report) if independent_report is not None else dict(recorded_report)
    store.state["active_task"] = None
    report.update({
        "report_type": "live_planned_agent_evaluation",
        "run_id": store.state["run_id"],
        "run_status": provider_stop or ("completed" if len(completed_cases) == len(cases) else "verification_incomplete"),
        "checkpoint_path": str(store.path),
        "resume_history": store.state["resume_history"],
        "task_counts": {"selected": len(cases), "completed": len(completed_cases), "pending": len(cases) - len(completed_cases),
                        # Attempts lost to interruptions over the run's life (each
                        # was rerun or is still pending); details in interrupted_attempts.
                        "interrupted": len(store.state.get("interrupted_attempts", [])),
                        "interrupted_verifications": sum(
                            entry.get("previous_active_task_state") == "verification_incomplete"
                            and entry.get("previous_status") in {"running", "interrupted", "cancelled"}
                            for entry in store.state["resume_history"]
                        ),
                        "verification_incomplete": sum(entry.get("state") == "verification_incomplete" for entry in store.state["tasks"].values()),
                        "resumes": len(store.state["resume_history"]),
                        "failed": sum(item is None or not item.successful for item in (independent_outcomes if verify_container else recorded_outcomes))},
        "dataset_version": dataset["version"],
        "provider": provider_name,
        "model": model,
        "configuration_id": configuration_id,
        "evaluation_basis": "independent_read_only_snapshot" if verify_container else "agent_execution_record",
        "evaluation_timestamp": datetime.now().astimezone().isoformat(),
        "forge_commit": store.state.get("forge_commit"),
        "forge_tree_dirty": store.state.get("forge_tree_dirty"),
        "dataset_checksum": _dataset_checksum(dataset["version"]),
        "task_ids": [case["id"] for case in cases],
        "execution_limits": {
            "tool_budgets": {case["id"]: case["tool_budget"] for case in cases},
            "provider_timeout_seconds": provider_timeout_seconds,
            "provider_total_budget_seconds": provider_total_budget_seconds,
            "verification_timeout_seconds": CONTAINER_TIMEOUT_SECONDS if verify_container else None,
        },
        "verification_image": container_image if verify_container else None,
        # Where the agent's own commands (model-written code) ran.
        "command_execution": {
            "backend": command_capabilities.name if command_capabilities else "host",
            "isolation": command_capabilities.isolation.value if command_capabilities else "none",
            "image_id": command_capabilities.image_id if command_capabilities else None,
            "network": command_capabilities.network if command_capabilities else "host",
        },
        "verification_image_digests": sorted({
            item["image_digest"] for item in verification_details if item and item.get("image_digest")
        }),
        **live_evaluation_metrics(
            cases, attempts, recorded_outcomes, independent_outcomes,
            verify_container=verify_container, verification_details=verification_details,
        ),
        **behavioural_report_fields(dataset, attempts, independent_outcomes),
        "agent_execution_record": recorded_report,
        "independent_snapshot_verification": independent_report,
        "independent_verification_details": verification_details,
        "verification_integrity": {
            "requested": len(attempts) if verify_container else 0,
            "completed": len(verified),
            "missing_or_unavailable": len(attempts) - len(verified) if verify_container else 0,
            # Does the agent's own check record agree with the independent
            # check result? (Task success needs more than checks and an agent
            # record can never prove final state, so comparing task success
            # here would only restate the independent failure rate.)
            "agent_independent_agreement": _ratio(
                sum(_agent_checks_passed(recorded) == (independent.acceptance_passed and independent.regression_passed)
                    for recorded, independent in zip(recorded_outcomes, independent_outcomes) if independent is not None),
                len(verified),
            ) if verify_container else None,
        },
        "attempts": [record.model_dump(mode="json") for record in attempts],
        # Keep authoritative per-task evidence in exported reports.  Besides
        # making the report auditable, this is what lets comparison calculate
        # a score over a common completed subset instead of relabelling each
        # whole-run aggregate as a common-task result.
        "task_results": [
            {
                # The checkpoint's own terminal state: provider_failed and
                # verification_incomplete must never be relabelled completed.
                "state": store.state["tasks"].get(attempt.task_id, {}).get("state"),
                "attempt": attempt.model_dump(mode="json"),
                "agent_outcome": asdict(recorded),
                "independent_outcome": None if independent is None else asdict(independent),
                "verification_details": details,
            }
            for attempt, recorded, independent, details in zip(
                attempts, recorded_outcomes, independent_outcomes, verification_details,
            )
        ],
        "task_history": store.state.get("task_history", {}),
        "interrupted_attempts": store.state.get("interrupted_attempts", []),
        "reclaimed_orphan_verifier_resources": store.state.get("reclaimed_orphan_verifier_resources", []),
    })
    store.mark(report["run_status"])
    return report


def render_coding_report(report: dict[str, Any]) -> str:
    """A compact, comparable human view alongside the complete JSON record."""
    success = report["task_success_rate"]
    lines = [
        f"Forge coding evaluation: {report.get('report_type', 'unknown')}",
        f"Dataset: {report.get('dataset_version', 'unknown')}",
        f"Provider/model: {report.get('provider') or 'n/a'} / {report.get('model') or 'n/a'}",
        f"Configuration: {report.get('configuration_id') or 'n/a'}",
        f"Evaluation basis: {report.get('evaluation_basis', 'reference fixture state')}",
        f"Task success: {success['numerator']}/{success['denominator']} ({success['value']})",
        f"Acceptance pass: {report['acceptance_test_pass_rate']['value']}; regression pass: {report['regression_test_pass_rate']['value']}",
        f"{'Behavioural' if report.get('scoring_method') == 'behavioural_hidden_checks' else 'Required-change'} correctness: "
        f"{report['correct_change_rate']['value']}; scope compliance: {report['scope_compliance_rate']['value']}",
    ]
    summary = report.get("behavioural_summary")
    if summary is not None:
        def ratio(value: dict[str, Any]) -> str:
            return f"{value['numerator']}/{value['denominator']}"
        carried, new = summary["carried"], summary["new"]
        lines.append("Scoring: hidden behavioural checks; reference match is a diagnostic only")
        lines.append(
            f"Carried tasks: success {ratio(carried['task_success'])}; same attempts scored by reference match "
            f"(m5-coding-2 method): {ratio(carried['reference_scored_success'])}; correct behaviour without "
            f"reference match: {carried['correct_behaviour_without_reference_match']}; unverified: {carried['unverified']}"
        )
        lines.append(f"New edge-case tasks: success {ratio(new['task_success'])}; unverified: {new['unverified']}")
        if summary["scored_hidden_checks_by_category"]:
            lines.append("Scored hidden checks passed by category: " + ", ".join(
                f"{key} {value['passed']}/{value['total']}" for key, value in summary["scored_hidden_checks_by_category"].items()))
    if report.get("run_status"):
        counts = report.get("task_counts", {})
        lines.insert(1, f"Run {report.get('run_id')}: {report['run_status']} — completed {counts.get('completed', 0)}/{counts.get('selected', 0)} selected tasks")
        if report["run_status"] != "completed":
            lines.insert(2, "PARTIAL EVALUATION: the reported denominator does not represent a completed benchmark.")
        if report.get("resume_history"):
            interrupted = report.get("interrupted_attempts") or []
            verifications = [
                entry.get("previous_active_task") for entry in report["resume_history"]
                if entry.get("previous_active_task_state") == "verification_incomplete"
                and entry.get("previous_status") in {"running", "interrupted", "cancelled"}
            ]
            lines.append(
                f"Resumed {len(report['resume_history'])} time(s); interrupted attempts rerun: "
                + (", ".join(f"{item.get('task_id')} ({item.get('state')})" for item in interrupted) or "none recorded")
                + (f"; interrupted verifications retried from saved snapshots: {', '.join(verifications)}" if verifications else "")
            )
    recorded = report.get("agent_execution_record")
    if recorded is not None:
        coverage = recorded["verification_coverage"]
        lines.append(
            "Agent-recorded verification coverage: "
            f"{coverage['numerator']}/{coverage['denominator']} "
            "(independent snapshot checks are reported separately)"
        )
    independent = report.get("independent_snapshot_verification")
    if independent is None:
        lines.append("Independent snapshot verification: not run")
    else:
        metric = independent["task_success_rate"]
        lines.append(f"Independent snapshot success: {metric['numerator']}/{metric['denominator']} ({metric['value']})")
        incomplete = [
            outcome["task_id"]
            for outcome in independent["outcomes"]
            if not outcome["successful"]
        ]
        if incomplete:
            lines.append("Incomplete tasks: " + ", ".join(incomplete))

    def fraction(value: dict[str, Any] | None) -> str:
        return "n/a" if value is None else f"{value['numerator']}/{value['denominator']}"

    behavior, evidence, operational = (report.get(key) for key in ("agent_behavior", "verification_evidence", "operational"))
    if behavior is not None:
        lines.append(
            f"Planning success: {fraction(behavior['planning_success_rate'])}; clarification decisions: "
            f"{fraction(behavior['clarification_decision_rate'])} (underspecified tasks asked: "
            f"{fraction(behavior['clarification_on_underspecified_tasks'])}, implementation tasks asked: "
            f"{fraction(behavior['unwarranted_clarification_on_implementation_tasks'])})"
            + (f"; plans needing Forge corrections: {fraction(behavior['plans_with_forge_corrections'])}"
               if behavior.get("plans_with_forge_corrections") else "")
        )
        lines.append(
            f"Completion-claim accuracy: {fraction(behavior['completion_claim_accuracy'])}; false completion claims: "
            f"{behavior['false_completion_claims']} (despite a failed/unrun agent check: "
            f"{behavior['completion_claims_despite_failed_agent_checks']}); agent command success:{fraction(behavior['agent_command_success_rate'])}; "
            f"repeated-failed-check stops: {behavior['repeated_failed_check_stops']}"
        )
        lines.append("Stop reasons: " + ", ".join(f"{key}={value}" for key, value in behavior["stop_reason_counts"].items()))
        if "completion_status_counts" in behavior:
            lines.append("Forge outcomes: " + ", ".join(f"{key}={value}" for key, value in behavior["completion_status_counts"].items() if value))
    if evidence is not None:
        lines.append(
            f"Checks all passed — agent-reported: {fraction(evidence['agent_reported_checks_passed'])}; independent: "
            f"{'not run' if evidence['independent_checks_passed'] is None else fraction(evidence['independent_checks_passed'])}; "
            f"agreement: {fraction(evidence['agent_independent_check_agreement'])}; "
            f"agent missing check evidence: {fraction(evidence['agent_missing_check_evidence'])}; stale: "
            f"{evidence['agent_stale_check_evidence']}; cleanup failures: {evidence['independent_cleanup_failures']}"
        )
    if operational is not None:
        lines.append(
            f"Provider failures: {operational['provider_failures']} (timeouts {operational['provider_timeouts']}); "
            f"planning failures: {operational['planning_failures']}; elapsed total: {operational['elapsed_ms_total']} ms; "
            f"tool budget used: {fraction(operational['tool_budget_consumption'])}; token usage: not available"
        )
        structured = operational.get("structured_output_requests") or {}
        if any(structured.values()):
            lines.append(f"Structured output: schema enforced on {structured.get('enforced', 0)} request(s); "
                         f"schema rejected, unconstrained fallback on {structured.get('fallback_unconstrained', 0)}")
    if report.get("verification_image_digests"):
        lines.append("Verification image: " + ", ".join(report["verification_image_digests"]))
    if "forge_commit" in report:
        lines.append(f"Forge commit: {report.get('forge_commit') or 'unknown'}{' (dirty tree)' if report.get('forge_tree_dirty') else ''}")
    hidden_by_task = {
        outcome["task_id"]: outcome for outcome in (report.get("independent_snapshot_verification") or {}).get("outcomes", [])
        if outcome.get("behaviour_status") is not None
    }
    for attempt in report.get("attempts", []):
        # Usefulness of a question is for a reviewer to judge; the report
        # shows the question itself rather than scoring it.
        asked = attempt.get("clarification_requested")
        lines.append("")
        lines.append(
            f"Task {attempt.get('task_id')}: stop reason {attempt.get('stop_reason') or 'not recorded'}; "
            f"clarification requested: {'not recorded' if asked is None else 'yes' if asked else 'no'}; "
            f"files changed: {', '.join(attempt.get('changed_paths') or []) or 'none'}; tool calls: {attempt.get('tool_calls')}"
        )
        if attempt.get("completion_status"):
            lines.append(f"  Forge outcome: {attempt['completion_status']}")
        hidden = hidden_by_task.get(attempt.get("task_id"))
        if hidden is not None:
            scored = [check for check in hidden["hidden_checks"] if check["scored"]]
            failing = [f"{check['id']} ({check['category']}, {check['status']})" for check in scored if check["status"] != "passed"]
            lines.append(
                f"  Hidden checks: {hidden['behaviour_status']} ({len(scored) - len(failing)}/{len(scored)} scored passed)"
                f"{'; not passed: ' + ', '.join(failing) if failing else ''}; reference match: "
                f"{'yes' if hidden.get('reference_match') else 'no'}"
            )
        if attempt.get("failure"):
            lines.append(f"  Failure: {attempt['failure']}")
        response = (attempt.get("final_response") or "").strip()
        if response:
            shown = response if len(response) <= 1_200 else response[:1_200] + " [truncated]"
            lines.append("  Final response:")
            lines.extend(f"    {line}" for line in shown.splitlines())
        else:
            lines.append("  Final response: not recorded")
    return "\n".join(lines)


def compare_coding_reports(reports: list[dict[str, Any]], *, common_completed: bool = False) -> dict[str, Any]:
    """Compare provenance-preserving reports without hiding incompatible runs."""
    if len(reports) < 2:
        raise ValueError("At least two coding evaluation reports are required")
    if any(report.get("report_type") == "live_partial_checkpoint" for report in reports):
        raise ValueError("Checkpoint partial reports lack full comparison provenance; resume or export a full report before comparison")
    keys = ("dataset_version", "dataset_checksum", "task_ids", "evaluation_basis", "execution_limits", "provider", "model", "configuration_id")
    # Conditions that do not invalidate a comparison but must stay visible:
    # different Forge source can change agent behaviour as well as scores.
    noted_keys = ("forge_commit", "forge_tree_dirty")

    def conditions(report: dict[str, Any]) -> dict[str, Any]:
        values = {key: report.get(key) for key in (*keys, *noted_keys)}
        if report.get("evaluation_basis") == "independent_read_only_snapshot":
            values["verification_image_digests"] = _verification_image_digests(report)
        return values

    baseline = conditions(reports[0])
    differences: list[dict[str, Any]] = []
    noted: list[dict[str, Any]] = []
    for index, report in enumerate(reports[1:], start=2):
        current = conditions(report)
        comparison_keys = (*keys, "verification_image_digests")
        if common_completed:
            comparison_keys = tuple(key for key in comparison_keys if key != "task_ids")
        mismatch = [key for key in comparison_keys if current.get(key) != baseline.get(key)]
        if mismatch:
            differences.append({"report": index, "fields": mismatch})
        other = [key for key in noted_keys if current.get(key) != baseline.get(key)]
        if other:
            noted.append({"report": index, "fields": other})
    incomplete = [index for index, report in enumerate(reports, start=1) if report.get("run_status") not in (None, "completed") or report.get("complete_benchmark") is False]
    if incomplete and not common_completed:
        differences.append({"report": incomplete[0], "fields": ["partial_evaluation_requires_common_completed"]})
    if common_completed and any(not isinstance(report.get("task_results"), list) for report in reports):
        raise ValueError("--common-completed requires reports with per-task outcomes; legacy reports cannot be recalculated safely")

    completed_sets = [
        {
            item.get("attempt", {}).get("task_id")
            for item in report.get("task_results", [])
            if item.get("state") == "completed"
            and item.get("attempt", {}).get("task_id")
            and (report.get("evaluation_basis") != "independent_read_only_snapshot" or item.get("independent_outcome") is not None)
        }
        for report in reports
    ]
    common = sorted(set.intersection(*completed_sets)) if completed_sets else []
    common_metrics = None
    if common_completed:
        common_metrics = []
        for report in reports:
            by_id = {
                item["attempt"]["task_id"]: item
                for item in report["task_results"]
                if item.get("state") == "completed" and item.get("attempt", {}).get("task_id") in common
            }
            outcome_key = "independent_outcome" if report.get("evaluation_basis") == "independent_read_only_snapshot" else "agent_outcome"
            try:
                outcomes = [_task_outcome_from_checkpoint(by_id[task_id][outcome_key]) for task_id in common]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Report has incomplete per-task outcome evidence; cannot calculate --common-completed metrics") from exc
            common_metrics.append({
                "task_ids": common,
                "metrics": summarize_coding_outcomes(outcomes),
            })
    return {
        "compatible": not differences,
        "incompatible_conditions": differences,
        "other_differences": noted,
        "comparison_scope": "common_completed_tasks" if common_completed else "full_selected_task_set",
        "common_completed_task_ids": common if common_completed else None,
        "common_completed_metrics": common_metrics,
        "missing_tasks": [{"report": index, "task_ids": sorted(set(report.get("task_ids") or []) - values)} for index, (report, values) in enumerate(zip(reports, completed_sets), start=1)],
        "reports": [
            {
                "provider": report.get("provider"), "model": report.get("model"),
                "configuration_id": report.get("configuration_id"),
                "task_success_rate": report.get("task_success_rate"),
                "common_completed_task_success_rate": (
                    common_metrics[index - 1]["metrics"]["task_success_rate"] if common_metrics is not None else None
                ),
                "forge_commit": report.get("forge_commit"),
                "forge_tree_dirty": report.get("forge_tree_dirty"),
                "verification_image_digests": _verification_image_digests(report),
                "evaluation_timestamp": report.get("evaluation_timestamp"),
            }
            for report in reports
        ],
    }
