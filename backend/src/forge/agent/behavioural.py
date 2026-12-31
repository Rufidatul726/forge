"""M5.4 hidden behavioural checks: schema, loading, execution and verdicts.

Hidden checks are benchmark data that the coding agent must never see. They
live in a file of their own, are read only through ``load_hidden_checks`` and
are run only by the independent verifier, after an attempt has finished.
Nothing here is imported by the live agent loop.

Reports may carry a check's id, category, scored flag, status and exception
class name, never its arguments, expected values or raw output.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
from typing import Any, Literal
from uuid import uuid4

from forge.execution.contained import run_contained
from pydantic import BaseModel, ConfigDict, Field, model_validator

HARNESS_PATH = Path(__file__).with_name("behavioural_harness.py")
HIDDEN_RESULT_PREFIX = "FORGE-HIDDEN-RESULT"
HIDDEN_EXIT_PREFIX = "FORGE-HIDDEN-EXIT"
HIDDEN_TIMEOUT_SECONDS = 30.0
MAX_HARNESS_OUTPUT_BYTES = 64 * 1024

CheckStatus = Literal["passed", "failed", "timed_out", "not_executed"]
CATEGORIES = (
    "core", "empty_input", "whitespace_input", "falsy_value", "boundary",
    "invalid_input", "error_handling", "existing_behaviour", "structural", "test_adequacy",
)


class HiddenCheckError(ValueError):
    """The hidden check file is missing, altered or malformed."""


class _Expectation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    returns: Any = None
    raises: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    has_attribute: tuple[str, bool] | None = None

    @model_validator(mode="before")
    @classmethod
    def exactly_one(cls, value: Any) -> Any:
        if not isinstance(value, dict) or len(value) != 1 or next(iter(value)) not in {"returns", "raises", "has_attribute"}:
            raise ValueError("an expectation names exactly one of returns, raises, has_attribute")
        return value


_IDENT = r"^[A-Za-z_][A-Za-z0-9_]*$"


def _compiles(source: str, mode: str) -> None:
    try:
        compile(source, "<hidden>", mode)
    except SyntaxError as exc:
        raise ValueError("check source does not compile") from exc


class HiddenCheck(BaseModel):
    """One declarative check. Kind-specific fields are validated together."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[hp][0-9]{1,3}$")
    category: Literal[CATEGORIES]  # type: ignore[valid-type]
    requirement: str = Field(min_length=1, max_length=300)
    scored: bool
    kind: Literal["call", "module_attribute", "no_direct_return", "test_adequacy"]
    module: str | None = Field(default=None, pattern=_IDENT)
    function: str | None = Field(default=None, pattern=_IDENT)
    args: list[Any] | None = None
    kwargs: dict[str, Any] | None = None
    result_attribute: str | None = Field(default=None, pattern=_IDENT)
    name: str | None = Field(default=None, pattern=_IDENT)
    path: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_]+\.py$")
    expression: str | None = None
    test_module: str | None = Field(default=None, pattern=_IDENT)
    target_module: str | None = Field(default=None, pattern=_IDENT)
    implementation: str | None = None
    expect: Any = None

    @model_validator(mode="after")
    def kind_fields(self) -> "HiddenCheck":
        present = {name for name in type(self).model_fields if getattr(self, name) is not None}
        required = {
            "call": {"module", "function"},
            "module_attribute": {"module", "name"},
            "no_direct_return": {"path", "function", "expression"},
            "test_adequacy": {"test_module", "target_module", "implementation"},
        }[self.kind]
        allowed = required | {"id", "category", "requirement", "scored", "kind", "expect"} | (
            {"args", "kwargs", "result_attribute"} if self.kind == "call" else set())
        if not required <= present or present - allowed:
            raise ValueError(f"fields do not match kind {self.kind}")
        if self.id.startswith("p") == self.scored:
            raise ValueError("scored checks use h-ids and unscored probes use p-ids")
        if self.kind in {"call", "module_attribute"}:
            _Expectation.model_validate(self.expect)
        elif self.kind == "test_adequacy":
            if self.expect not in {"pass", "fail"}:
                raise ValueError("test_adequacy expects pass or fail")
            if self.implementation != "$snapshot":
                _compiles(self.implementation, "exec")
        elif self.expect is not None:
            raise ValueError("no_direct_return takes no expectation")
        if self.expression is not None:
            _compiles(self.expression, "eval")
        return self


class HiddenCheckFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str
    tasks: dict[str, list[HiddenCheck]]

    @model_validator(mode="after")
    def unique_ids(self) -> "HiddenCheckFile":
        for task, checks in self.tasks.items():
            ids = [check.id for check in checks]
            if len(ids) != len(set(ids)) or not any(check.scored for check in checks):
                raise ValueError(f"{task}: check ids must be unique and at least one check scored")
        return self


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_hidden_checks(dataset: dict[str, Any], hidden_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load and validate hidden checks bound to ``dataset`` by digest.

    Only the independent verifier and the benchmark's own tests may call this.
    """
    expected = dataset.get("hidden_checks_sha256")
    if not expected:
        raise HiddenCheckError(f"{dataset.get('version')} declares no hidden checks")
    try:
        raw = hidden_path.read_bytes()
    except OSError as exc:
        raise HiddenCheckError("hidden check file unavailable") from exc
    if hashlib.sha256(raw).hexdigest() != expected:
        raise HiddenCheckError("hidden check file does not match the dataset digest")
    try:
        parsed = HiddenCheckFile.model_validate_json(raw)
    except ValueError as exc:
        raise HiddenCheckError(f"hidden check file is invalid: {exc}") from exc
    if parsed.version != dataset["version"] or set(parsed.tasks) != {case["id"] for case in dataset["cases"]}:
        raise HiddenCheckError("hidden checks must cover exactly the dataset's tasks")
    return {task: [check.model_dump(exclude_unset=True) for check in checks] for task, checks in parsed.tasks.items()}


@dataclass(frozen=True)
class HiddenCheckOutcome:
    """What a report may say about one hidden check: no inputs, no expected values."""
    id: str
    category: str
    scored: bool
    status: CheckStatus
    exception_type: str | None = None


def parse_harness_output(stdout: str, nonce: str, checks: list[dict[str, Any]], *, timed_out: bool) -> tuple[HiddenCheckOutcome, ...]:
    """Map harness result lines to outcomes, in check order.

    Only lines carrying this run's nonce count, and only the first line for
    each id. The harness reports each check before starting the next, so if
    the process ended early the first unreported check is the one that was
    running: it timed out, or its code ended the process (a failure). Every
    check after it was never executed.
    """
    reported: dict[str, tuple[str, str | None]] = {}
    marker = f"{HIDDEN_RESULT_PREFIX} {nonce} "
    for line in stdout.splitlines():
        if not line.startswith(marker):
            continue
        try:
            value = json.loads(line[len(marker):])
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        status, exception_type = value.get("status"), value.get("exception_type")
        if status not in {"passed", "failed", "timed_out", "not_executed"}:
            continue
        if exception_type is not None and (not isinstance(exception_type, str) or not exception_type.isidentifier()):
            exception_type = "Unknown"
        reported.setdefault(str(value.get("id")), (status, exception_type))
    outcomes: list[HiddenCheckOutcome] = []
    interrupted = False
    for check in checks:
        if check["id"] in reported and not interrupted:
            status, exception_type = reported[check["id"]]
        elif not interrupted:
            interrupted = True
            status, exception_type = ("timed_out", None) if timed_out else ("failed", "ProcessExit")
        else:
            status, exception_type = "not_executed", None
        outcomes.append(HiddenCheckOutcome(check["id"], check["category"], check["scored"], status, exception_type))  # type: ignore[arg-type]
    return tuple(outcomes)


def _bounded_run(argv: list[str], *, timeout: float, cwd: Path | None = None, env: dict[str, str] | None = None,
                 limit: int = MAX_HARNESS_OUTPUT_BYTES) -> tuple[bool, str]:
    """Run with stdout kept up to ``limit`` bytes and stderr discarded.

    Every process the harness starts ends with it (``run_contained``).
    """
    result = run_contained(argv, timeout=timeout, max_output_bytes=limit, cwd=cwd, env=env, capture_stderr=False)
    return result.timed_out, result.stdout.decode("utf-8", errors="replace")


def run_hidden_checks_locally(files: dict[str, str], checks: list[dict[str, Any]], *, trusted_reference: bool = False,
                              timeout_seconds: float = HIDDEN_TIMEOUT_SECONDS) -> tuple[HiddenCheckOutcome, ...]:
    """Run hidden checks against a text snapshot in a local isolated interpreter.

    The checks file is written beside, not inside, the snapshot. Used where
    Docker is unavailable; ``run_hidden_checks_in_container`` is the verifier
    path and runs the same harness the same way.

    Not a sandbox: the harness imports the snapshot on the host, with the
    user's access ("-I" isolates the interpreter's paths, nothing else). So it
    runs only snapshots the caller vouches for, the dataset's own reference
    solutions, with ``trusted_reference=True``. Model-written snapshots go to
    the container verifier.
    """
    if trusted_reference is not True:
        raise ValueError(
            "Hidden checks run on the host only for trusted reference snapshots; "
            "verify model-written snapshots in the container (--verify-container)"
        )
    from forge.agent.coding_benchmark import _write_fixture_file

    with tempfile.TemporaryDirectory(prefix="forge-m5-hidden-") as raw:
        root = Path(raw)
        snapshot = root / "snapshot"
        snapshot.mkdir()
        for path, content in files.items():
            _write_fixture_file(snapshot, path, content)
        checks_path = root / "checks.json"
        checks_path.write_text(json.dumps(checks), encoding="utf-8")
        nonce = secrets.token_hex(16)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        timed_out, stdout = _bounded_run(
            [sys.executable, "-I", "-B", str(HARNESS_PATH), str(snapshot), str(checks_path), nonce],
            cwd=snapshot, env=env, timeout=timeout_seconds,
        )
    return parse_harness_output(stdout, nonce, checks, timed_out=timed_out)


def run_hidden_checks_in_container(
    files: dict[str, str], checks: list[dict[str, Any]], *, base_image: str = "forge-backend:latest",
    timeout_seconds: float = HIDDEN_TIMEOUT_SECONDS, owner_label: str | None = None, run_label: str | None = None,
) -> tuple[tuple[HiddenCheckOutcome, ...], dict[str, Any]]:
    """Run one snapshot's hidden checks in the verifier container (see the batch form)."""
    results, metadata = run_hidden_checks_in_container_batch(
        [(files, checks)], base_image=base_image, timeout_seconds=timeout_seconds,
        owner_label=owner_label, run_label=run_label,
    )
    return results[0], metadata


MAX_CONTAINER_BATCH = 32


def run_hidden_checks_in_container_batch(
    items: list[tuple[dict[str, str], list[dict[str, Any]]]], *, base_image: str = "forge-backend:latest",
    timeout_seconds: float = HIDDEN_TIMEOUT_SECONDS, owner_label: str | None = None, run_label: str | None = None,
) -> tuple[list[tuple[HiddenCheckOutcome, ...]], dict[str, Any]]:
    """Run hidden checks against text snapshots in a fresh, isolated container.

    Same isolation as the M5 trusted checks (``verify_attempt_in_container``):
    a dedicated image embeds snapshot *i* at ``/fixture/i`` and the harness and
    its checks at ``/verifier``. One read-only container with no network, no
    capabilities, an unprivileged user and resource limits runs a separate
    ``python -I -B`` harness process per snapshot, from that snapshot's
    directory, each bounded by ``timeout_seconds`` and with its own nonce, so
    snapshots never share interpreter state or result lines. Every resource
    carries the owner/run labels used for reclaiming.

    Raises ``RuntimeError`` when the image or snapshots cannot be prepared. A
    cleanup failure marks every check ``not_executed`` (unverified, never
    successful).
    """
    from forge.agent.coding_benchmark import (_RUN_ID_PATTERN, VERIFIER_OWNER_LABEL, VERIFIER_RUN_LABEL,
        _bounded_process, _safe_relative_path, _write_fixture_file)

    if not 0 < len(items) <= MAX_CONTAINER_BATCH:
        raise ValueError("Invalid batch size")
    if not 0 < timeout_seconds <= 300:
        raise ValueError("Invalid container timeout")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?", base_image):
        raise ValueError("Invalid local image name")
    if owner_label is not None and not re.fullmatch(r"[0-9a-f]{16,64}", owner_label):
        raise ValueError("Invalid verifier owner label")
    if run_label is not None and (owner_label is None or not re.fullmatch(_RUN_ID_PATTERN, run_label)):
        raise ValueError("Invalid verifier run label")
    for files, _ in items:
        for path in files:
            _safe_relative_path(path)
    labels = [f"{VERIFIER_OWNER_LABEL}={owner_label}"] if owner_label else []
    labels += [f"{VERIFIER_RUN_LABEL}={run_label}"] if run_label else []
    label_args = [argument for label in labels for argument in ("--label", label)]
    try:
        inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}|{{json .Config}}", base_image],
                                   capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Container runtime or local image unavailable") from exc
    image_id, _, config = inspected.stdout.strip().partition("|")
    if inspected.returncode != 0 or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise RuntimeError("A locally available container image is required")
    try:
        declares_volumes = bool((json.loads(config) or {}).get("Volumes"))
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Could not inspect the verification image") from exc
    if declares_volumes:
        raise RuntimeError("The verification image must not declare volumes")
    metadata: dict[str, Any] = {
        "mode": "independent_read_only_snapshot", "base_image": base_image, "image_digest": image_id,
        "network": "none", "read_only": True, "user": "65534:65534", "capabilities": "dropped",
        "no_new_privileges": True, "limits": {"cpus": 1, "memory": "256m", "pids": 64, "timeout_seconds": timeout_seconds},
        "cleanup_failures": [],
    }

    def cleanup(argv: list[str]) -> None:
        try:
            result = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=30, check=False)
            if result.returncode != 0 and "No such" not in (result.stderr or ""):
                metadata["cleanup_failures"].append({"argv": argv[:3], "exit_code": result.returncode})
        except (OSError, subprocess.TimeoutExpired) as exc:
            metadata["cleanup_failures"].append({"argv": argv[:3], "error": type(exc).__name__})

    def not_executed(checks: list[dict[str, Any]]) -> tuple[HiddenCheckOutcome, ...]:
        return tuple(HiddenCheckOutcome(c["id"], c["category"], c["scored"], "not_executed") for c in checks)

    image_tag = "forge-m5-snapshot-" + uuid4().hex
    staging_name = "forge-m5-stage-" + uuid4().hex
    check_name = "forge-m5-check-" + uuid4().hex
    nonces = [secrets.token_hex(16) for _ in items]
    seconds = int(timeout_seconds)
    # Only generated values (indices, hex nonces, an integer) reach the shell.
    script = "; ".join(
        f"cd /fixture/{index} && timeout -k 2 {seconds} python -I -B /verifier/{HARNESS_PATH.name} "
        f"/fixture/{index} /verifier/checks-{index}.json {nonce}; echo \"{HIDDEN_EXIT_PREFIX} {nonce} $?\""
        for index, nonce in enumerate(nonces)
    )
    results: list[tuple[HiddenCheckOutcome, ...]] = [not_executed(checks) for _, checks in items]
    with tempfile.TemporaryDirectory(prefix="forge-m5-hidden-image-") as raw:
        context = Path(raw)
        fixtures, verifier = context / "fixture", context / "verifier"
        fixtures.mkdir()
        verifier.mkdir()
        for index, (files, checks) in enumerate(items):
            snapshot = fixtures / str(index)
            snapshot.mkdir()
            for path, content in files.items():
                _write_fixture_file(snapshot, path, content)
            (verifier / f"checks-{index}.json").write_text(json.dumps(checks), encoding="utf-8")
        (verifier / HARNESS_PATH.name).write_bytes(HARNESS_PATH.read_bytes())
        try:
            for argv in (
                ["docker", "create", "--name", staging_name, *label_args, "--pull=never", "--network=none", image_id],
                ["docker", "cp", str(fixtures), f"{staging_name}:/fixture"],
                ["docker", "cp", str(verifier), f"{staging_name}:/verifier"],
                ["docker", "commit", "--change", "WORKDIR /fixture",
                 *(argument for label in labels for argument in ("--change", f"LABEL {label}")), staging_name, image_tag],
            ):
                code, timed_out, _, _ = _bounded_process(argv, timeout=120)
                if code != 0 or timed_out:
                    raise RuntimeError("Could not create the isolated snapshot image")
            argv = ["docker", "run", "--name", check_name, *label_args, "--pull=never", "--network=none", "--read-only",
                    "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user", "65534:65534", "--pids-limit", "64", "--no-healthcheck",
                    "--memory", "256m", "--cpus", "1", "--entrypoint", "sh", image_tag, "-c", script]
            try:
                outer_timed_out, stdout = _bounded_run(
                    argv, timeout=(timeout_seconds + 5) * len(items) + 30,
                    limit=MAX_HARNESS_OUTPUT_BYTES * len(items),
                )
                results = parse_batch_output(stdout, nonces, [checks for _, checks in items], outer_timed_out=outer_timed_out)
            except OSError:
                pass
            finally:
                cleanup(["docker", "rm", "-f", check_name])
        finally:
            cleanup(["docker", "rm", "-f", staging_name])
            cleanup(["docker", "image", "rm", image_tag])
    if metadata["cleanup_failures"]:
        results = [not_executed(checks) for _, checks in items]
    return results, metadata


def parse_batch_output(stdout: str, nonces: list[str], checks_per_item: list[list[dict[str, Any]]], *, outer_timed_out: bool) -> list[tuple[HiddenCheckOutcome, ...]]:
    """Split a batch run's output by nonce.

    Each harness process is followed by an exit line. Exit 124/137 is the
    per-snapshot ``timeout`` backstop. A snapshot with no exit line was
    running when the container itself stopped; snapshots after it never ran.
    """
    exits: dict[str, int] = {}
    for line in stdout.splitlines():
        parts = line.split(" ")
        if len(parts) == 3 and parts[0] == HIDDEN_EXIT_PREFIX and parts[2].isdigit():
            exits.setdefault(parts[1], int(parts[2]))
    results: list[tuple[HiddenCheckOutcome, ...]] = []
    stopped = False
    for nonce, checks in zip(nonces, checks_per_item):
        if stopped:
            results.append(tuple(HiddenCheckOutcome(c["id"], c["category"], c["scored"], "not_executed") for c in checks))
            continue
        if nonce not in exits:
            stopped = True
            results.append(parse_harness_output(stdout, nonce, checks, timed_out=outer_timed_out))
            continue
        results.append(parse_harness_output(stdout, nonce, checks, timed_out=exits[nonce] in {124, 137}))
    return results

BehaviourVerdict = Literal["passed", "failed", "unverified"]


def behaviour_verdict(outcomes: tuple[HiddenCheckOutcome, ...] | list[HiddenCheckOutcome]) -> BehaviourVerdict:
    """Scored checks only. A definite failure outranks an unverified check."""
    scored = [item for item in outcomes if item.scored]
    if any(item.status in {"failed", "timed_out"} for item in scored):
        return "failed"
    if any(item.status != "passed" for item in scored):
        return "unverified"
    return "passed"


def summarize_hidden_outcomes(outcomes: tuple[HiddenCheckOutcome, ...] | list[HiddenCheckOutcome]) -> dict[str, Any]:
    """Report-safe summary: per-check status and per-category counts."""
    categories: dict[str, dict[str, int]] = {}
    for item in outcomes:
        counts = categories.setdefault(item.category, {"passed": 0, "total": 0})
        if item.scored:
            counts["total"] += 1
            counts["passed"] += item.status == "passed"
    return {
        "verdict": behaviour_verdict(outcomes),
        "checks": [asdict(item) for item in outcomes],
        "scored_by_category": {key: value for key, value in sorted(categories.items()) if value["total"]},
    }
