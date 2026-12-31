"""Run approved commands in a hardened, network-less Docker container.

The boundary (docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.3-§4.7):
- The workspace is mounted read-write at /workspace. Its .git is mounted
  read-only over it, .forge is replaced by an empty tmpfs, and every file or
  directory the workspace rules treat as a credential is masked. Nothing
  else from the host is mounted: no home directory, caches or Docker socket.
- No network. The root filesystem is read-only; /tmp (also HOME) is a
  size-limited tmpfs that is discarded.
- All capabilities dropped, no-new-privileges, the default seccomp profile,
  a non-root user, and CPU, memory, process and open-file limits.
- The environment is built here, never copied from the host.
- The container is killed and removed on timeout, cancellation and when the
  docker client dies, and inside the container a watchdog kills the command
  shortly after its timeout in case Forge itself dies. A container left by a
  Forge process that died is removed by the next sandbox use (``reclaim``).

If any of this cannot be set up, the command is refused. There is no
fallback to the host.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PurePath, PurePosixPath
from uuid import uuid4

from forge.config import forge_directory
from forge.context.workspace import (
    is_ignored_directory_name,
    is_link,
    is_sensitive_directory_name,
    is_sensitive_file_name,
)
from forge.execution.commands import MAX_TIMEOUT_SECONDS, OUTPUT_DRAIN_SECONDS, _OutputSink, find_on_path
from forge.execution.models import (
    BackendCapabilities,
    CommandExecutionError,
    CommandProposal,
    CommandResult,
    IsolationLevel,
    ResourceLimits,
    SandboxUnavailableError,
)

logger = logging.getLogger("forge.execution")

DEFAULT_SANDBOX_IMAGE = "forge-sandbox:latest"
# A local image name[:tag][@digest]: starts with a letter or digit, so it
# can never be taken for a docker CLI option.
_IMAGE_REFERENCE = re.compile(r"[a-z0-9][a-z0-9._/-]{0,254}(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?(?:@sha256:[0-9a-f]{64})?")
_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")
_RUN_ID = re.compile(r"[0-9a-f]{32}")
SANDBOX_IMAGE_LABEL = "org.forge.sandbox"
MAX_MASKS = 256
MAX_MASK_SCAN_ENTRIES = 100_000
DEFAULT_MAX_CONCURRENT_RUNS = 2
# The timeout runs from `docker start`, which includes starting the container,
# as the host backend's includes starting the process. This only allows for
# attaching to it.
START_GRACE_SECONDS = 0.5
# Inside the container, the command is killed this long after its timeout,
# so it ends even if Forge dies and never removes the container.
WATCHDOG_MARGIN_SECONDS = 10
DOCKER_CALL_TIMEOUT_SECONDS = 30.0
EXIT_POLL_SECONDS = 0.05
CONTAINER_WORKSPACE = PurePosixPath("/workspace")
# Every sandbox container carries the owner label of the Forge installation
# that made it, so the sweep never touches another installation's (another
# user's) containers on a shared daemon.
OWNER_LABEL = "forge.exec.owner"
_OWNER_ID = re.compile(r"[0-9a-f]{32}")
_CONTAINER_NAME = re.compile(r"forge-exec-[0-9a-f]{32}")
# No run can last this long: the longest timeout, then the watchdog, with a
# wide margin. A container this old is left over, whichever Forge process
# on this installation made it, so concurrent processes never remove each
# other's live runs.
RECLAIM_MIN_AGE_SECONDS = MAX_TIMEOUT_SECONDS + WATCHDOG_MARGIN_SECONDS + 290
# Containers of runs in progress in this process, never reclaimed.
_LIVE_CONTAINERS: set[str] = set()
_WINDOWS_EXECUTABLE_SUFFIXES = {".exe", ".cmd", ".bat", ".com"}

# Constructed, never filtered from the host environment (§4.6).
SANDBOX_ENVIRONMENT: dict[str, str] = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/tmp",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "UV_OFFLINE": "1",
    "UV_CACHE_DIR": "/tmp/.cache/uv",
    "npm_config_offline": "true",
    "npm_config_update_notifier": "false",
    "CI": "1",
    "FORGE_SANDBOX": "1",
    "NO_COLOR": "1",
}


@dataclass(frozen=True)
class _ContainerState:
    running: bool
    oom_killed: bool
    exit_code: int | None
    start_error: str  # set when the runtime could not start the container


@dataclass(frozen=True)
class Mask:
    """A workspace path hidden from the container."""

    relative: PurePosixPath
    directory: bool


def sensitive_masks(workspace_root: Path) -> list[Mask]:
    """Every credential file or directory in the workspace, by Forge's rules.

    Generated and tool directories (node_modules, .venv, .git, ...) are not
    walked, and links are neither followed nor masked: a link to a masked
    path inside the workspace shows the mask, and one to a host path dangles
    in the container. Refuses rather than run with secrets exposed when there
    are too many to mask or the tree is too large to check.
    """
    masks: list[Mask] = []
    visited = 0
    stack = [workspace_root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                children = sorted(entries, key=lambda entry: entry.name)
        except OSError as exc:
            raise SandboxUnavailableError(
                f"Sandbox refused: the workspace could not be checked for credential files ({type(exc).__name__})"
            ) from exc
        for entry in children:
            visited += 1
            if visited > MAX_MASK_SCAN_ENTRIES:
                raise SandboxUnavailableError(
                    "Sandbox refused: the workspace is too large to check for credential files "
                    f"(more than {MAX_MASK_SCAN_ENTRIES} entries outside ignored directories)"
                )
            path = Path(entry.path)
            if is_link(path):
                continue
            relative = PurePosixPath(path.relative_to(workspace_root).as_posix())
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_directory:
                if is_sensitive_directory_name(entry.name):
                    masks.append(Mask(relative, directory=True))
                elif not is_ignored_directory_name(entry.name):
                    stack.append(path)
            elif is_sensitive_file_name(entry.name):
                masks.append(Mask(relative, directory=False))
            if len(masks) > MAX_MASKS:
                raise SandboxUnavailableError(
                    f"Sandbox refused: the workspace has more than {MAX_MASKS} credential files to hide"
                )
    return sorted(masks, key=lambda mask: mask.relative.as_posix())


def container_user() -> str:
    """The uid:gid the command runs as. Never root.

    On Linux, the invoking user's, so files it creates are theirs. Docker
    Desktop (Windows, macOS) does not enforce uids on bind mounts, so there
    it is nobody; the mount mode, not the uid, is what protects .git.
    """
    if os.name == "nt" or sys.platform == "darwin":
        return "65534:65534"
    uid, gid = os.getuid(), os.getgid()
    return "65534:65534" if uid == 0 else f"{uid}:{gid}"


def _mount_value(path: Path | str) -> str:
    text = str(path)
    # --mount takes comma-separated key=value fields; quoting is fragile.
    if any(character in text for character in ',"\n\r'):
        raise SandboxUnavailableError(
            "Sandbox refused: a path to mount contains a comma, quote or line break"
        )
    return text


def docker_create_arguments(
    *,
    name: str,
    run_id: str,
    image_id: str,
    workspace_root: Path,
    working_directory: Path,
    argv: tuple[str, ...],
    timeout_seconds: float,
    limits: ResourceLimits,
    masks: list[Mask],
    empty_file: Path,
    user: str,
    owner: str,
) -> list[str]:
    """The complete `docker create` argument list, after the docker executable."""
    git = workspace_root / ".git"
    relative_cwd = working_directory.relative_to(workspace_root).as_posix()
    container_cwd = CONTAINER_WORKSPACE if relative_cwd in {"", "."} else CONTAINER_WORKSPACE / relative_cwd
    arguments = [
        "create",
        "--name", name,
        "--label", "forge.exec=1",
        "--label", f"forge.exec.run={run_id}",
        "--label", f"{OWNER_LABEL}={owner}",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--init",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user", user,
        "--pids-limit", str(limits.pids),
        "--memory", str(limits.memory_bytes),
        "--memory-swap", str(limits.memory_bytes),
        "--cpus", f"{limits.cpus:g}",
        "--ulimit", f"nofile={limits.open_files}:{limits.open_files}",
        "--ulimit", "core=0",
        "--tmpfs", f"/tmp:rw,nosuid,nodev,size={limits.tmp_bytes},mode=1777",
        "--no-healthcheck",
        "--stop-timeout", "1",
        "--mount", f"type=bind,src={_mount_value(workspace_root)},dst={CONTAINER_WORKSPACE}",
    ]
    if git.exists():
        arguments += ["--mount", f"type=bind,src={_mount_value(git)},dst={CONTAINER_WORKSPACE}/.git,readonly"]
    arguments += ["--mount", f"type=tmpfs,dst={CONTAINER_WORKSPACE}/.forge,tmpfs-size=1048576,tmpfs-mode=1777"]
    for mask in masks:
        destination = _mount_value(CONTAINER_WORKSPACE / mask.relative)
        if mask.directory:
            arguments += ["--mount", f"type=tmpfs,dst={destination},readonly"]
        else:
            arguments += ["--mount", f"type=bind,src={_mount_value(empty_file)},dst={destination},readonly"]
    for key, value in SANDBOX_ENVIRONMENT.items():
        arguments += ["--env", f"{key}={value}"]
    watchdog = math.ceil(timeout_seconds) + WATCHDOG_MARGIN_SECONDS
    arguments += [
        "--workdir", str(container_cwd),
        "--entrypoint", "timeout",
        image_id,
        "-s", "KILL", str(watchdog),
        _container_executable(argv[0]),
        *argv[1:],
    ]
    return arguments


def _container_executable(name: str) -> str:
    path = PurePath(name)
    return path.stem if path.suffix.casefold() in _WINDOWS_EXECUTABLE_SUFFIXES else name


def check_image_settings(image: str, image_id: str | None) -> None:
    """Raise ValueError unless the image reference and pin are well formed."""
    # The reference is a docker CLI argument: never let it read as a flag.
    if not _IMAGE_REFERENCE.fullmatch(image):
        raise ValueError(f"Not a local Docker image reference: {image!r}")
    if image_id is not None and not _IMAGE_ID.fullmatch(image_id):
        raise ValueError("A sandbox image pin must be a full image ID: sha256: and 64 hex digits")


class DockerSandboxBackend:
    """One hardened container per approved command (§4.7)."""

    name = "docker"

    def __init__(
        self,
        *,
        image: str = DEFAULT_SANDBOX_IMAGE,
        image_id: str | None = None,
        limits: ResourceLimits | None = None,
        max_concurrent_runs: int = DEFAULT_MAX_CONCURRENT_RUNS,
    ) -> None:
        if max_concurrent_runs < 1:
            raise ValueError("At least one concurrent sandbox run is required")
        check_image_settings(image, image_id)
        self.image = image
        self.pinned_image_id = image_id
        self.limits = limits or ResourceLimits()
        self._slots = asyncio.Semaphore(max_concurrent_runs)
        # Test seam: called with the docker client's PID once it has started.
        self._client_started: Callable[[int], None] | None = None
        self.owner = installation_owner()
        # The sweep runs once, on the first preflight that reaches Docker.
        self.last_reclaim: ReclaimReport | None = None

    # --- ExecutionBackend ---------------------------------------------------------

    def locate(self, name: str, workspace_root: Path) -> PurePath:
        # The command is looked up on the image's PATH, not the host's.
        return PurePosixPath(_container_executable(name))

    async def preflight(self, workspace_root: Path) -> BackendCapabilities:
        docker = self._docker(workspace_root)
        if os.name == "nt" and str(workspace_root).startswith("\\\\"):
            raise SandboxUnavailableError("Sandbox refused: network and \\\\wsl$ workspaces are not supported")
        for name in (".git", ".forge"):
            if is_link(workspace_root / name):
                raise SandboxUnavailableError(f"Sandbox refused: the workspace's {name} is a link")
        _mount_value(workspace_root)
        code, stdout, stderr = await _call(
            docker,
            "image", "inspect", "--format",
            "{{.Id}}|{{.Os}}|{{index .Config.Labels \"" + SANDBOX_IMAGE_LABEL + "\"}}",
            self.image,
        )
        if code != 0:
            raise SandboxUnavailableError(_explain_docker_failure(stderr, self.image))
        image_id, image_os, label = (stdout.strip().split("|") + ["", "", ""])[:3]
        if image_os != "linux" or label != "1" or not image_id.startswith("sha256:"):
            raise SandboxUnavailableError(
                f"Sandbox refused: {self.image} is not a Forge sandbox image (label {SANDBOX_IMAGE_LABEL}=1); "
                "build it with: docker build -f deploy/sandbox/Dockerfile -t forge-sandbox:latest ."
            )
        if self.pinned_image_id is not None and image_id != self.pinned_image_id:
            raise SandboxUnavailableError(
                f"Sandbox refused: {self.image} is {image_id}, not the configured {self.pinned_image_id}"
            )
        if self.last_reclaim is None:
            self.last_reclaim = await self.reclaim(docker)
        return BackendCapabilities(
            name="docker",
            isolation=IsolationLevel.CONTAINER,
            network="none",
            filesystem_isolated=True,
            process_tree_contained=True,
            image=self.image,
            image_id=image_id,
            limits=self.limits,
        )

    async def execute(self, proposal: CommandProposal, *, max_output_bytes: int) -> CommandResult:
        image_id = proposal.backend.image_id
        if proposal.backend.name != "docker" or not image_id:
            raise SandboxUnavailableError("Sandbox refused: the proposal was not prepared for the Docker sandbox")
        # The run ID names the container and labels it: only the runner's hex form.
        if not _RUN_ID.fullmatch(proposal.run_id):
            raise CommandExecutionError("Sandbox refused: malformed run id")
        async with self._slots:
            return await self._run(proposal, image_id, max_output_bytes)

    # --- one run ------------------------------------------------------------------

    async def _run(self, proposal: CommandProposal, image_id: str, max_output_bytes: int) -> CommandResult:
        root = proposal.workspace_root
        docker = self._docker(root)
        masks = sensitive_masks(root)
        # Forge creates .forge itself, so the container runtime never creates
        # the mount point (on Linux it would be root-owned).
        forge_directory(root).mkdir(exist_ok=True)
        run_id = proposal.run_id
        name = f"forge-exec-{run_id}"
        cleanup_errors: list[str] = []
        with tempfile.TemporaryDirectory(prefix="forge-sandbox-") as scratch:
            empty_file = Path(scratch) / "masked"
            empty_file.write_bytes(b"")
            empty_file.chmod(0o444)
            arguments = docker_create_arguments(
                name=name,
                run_id=run_id,
                image_id=image_id,
                workspace_root=root,
                working_directory=proposal.working_directory,
                argv=proposal.argv,
                timeout_seconds=proposal.timeout_seconds,
                limits=self.limits,
                masks=masks,
                empty_file=empty_file,
                user=container_user(),
                owner=self.owner,
            )
            _LIVE_CONTAINERS.add(name)
            try:
                return await self._create_and_start(
                    proposal, docker, name, run_id, arguments, max_output_bytes, cleanup_errors
                )
            finally:
                _LIVE_CONTAINERS.discard(name)
                # Every path, including cancellation and errors: never leave
                # a container behind, and never hide a failure to remove one.
                await asyncio.shield(self._remove(docker, name, cleanup_errors))
                if cleanup_errors:
                    logger.warning("sandbox_cleanup_failed run_id=%s errors=%d", run_id, len(cleanup_errors))

    async def _create_and_start(
        self,
        proposal: CommandProposal,
        docker: str,
        name: str,
        run_id: str,
        arguments: list[str],
        max_output_bytes: int,
        cleanup_errors: list[str],
    ) -> CommandResult:
        code, _, stderr = await _call(docker, *arguments)
        if code != 0:
            raise CommandExecutionError("The sandbox container could not be created" + _detail(stderr))
        logger.info(
            "sandbox_run_started run_id=%s image_id=%s executable=%s",
            run_id, proposal.backend.image_id, proposal.executable,
        )
        started_at = time.perf_counter()
        try:
            process = await asyncio.create_subprocess_exec(
                docker, "start", "--attach", name,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise CommandExecutionError("Approved command could not be started: the Docker CLI did not run") from exc
        if self._client_started is not None:
            self._client_started(process.pid)

        stdout, stderr_sink = _OutputSink(), _OutputSink()
        readers = [
            asyncio.create_task(_capture(process.stdout, stdout, max_output_bytes)),
            asyncio.create_task(_capture(process.stderr, stderr_sink, max_output_bytes)),
        ]
        try:
            timed_out = not await _exited(process, proposal.timeout_seconds + START_GRACE_SECONDS)
            if timed_out:
                # Killing the client never stops a container: remove it by name.
                await self._remove(docker, name, cleanup_errors)
            state = await self._container_state(docker, name)
            if state.running:
                # The client died, not the command. End the command.
                await self._remove(docker, name, cleanup_errors)
            await _end_client(process)
            await _drain(readers, stdout, stderr_sink)
        except asyncio.CancelledError:
            await asyncio.shield(self._remove(docker, name, cleanup_errors))
            await asyncio.shield(_end_client(process))
            await asyncio.shield(_drain(readers, stdout, stderr_sink))
            logger.warning("sandbox_run_cancelled run_id=%s", run_id)
            raise
        duration_ms = (time.perf_counter() - started_at) * 1000

        if not timed_out and state.running:
            raise CommandExecutionError(
                "The Docker client exited while the sandboxed command was still running; the container was removed"
            )
        if not timed_out and state.start_error:
            raise CommandExecutionError("The sandbox container could not be started" + _detail(state.start_error))
        result = CommandResult(
            executable=proposal.executable,
            working_directory=proposal.working_directory.relative_to(proposal.workspace_root).as_posix() or ".",
            exit_code=None if timed_out else state.exit_code,
            stdout=stdout.content().decode("utf-8", errors="replace"),
            stderr=stderr_sink.content().decode("utf-8", errors="replace"),
            stdout_truncated=stdout.truncated,
            stderr_truncated=stderr_sink.truncated,
            timed_out=timed_out,
            duration_ms=duration_ms,
            backend="docker",
            oom_killed=not timed_out and state.oom_killed,
            cleanup_errors=tuple(cleanup_errors),
        )
        logger.info(
            "sandbox_run_completed run_id=%s exit_code=%s timed_out=%s oom_killed=%s stdout_bytes=%d "
            "stderr_bytes=%d output_truncated=%s duration_ms=%.2f",
            run_id, result.exit_code, timed_out, result.oom_killed, stdout.size, stderr_sink.size,
            stdout.truncated or stderr_sink.truncated, duration_ms,
        )
        return result

    async def reclaim(self, docker: str) -> "ReclaimReport":
        """Remove this installation's sandbox containers that no run can still own.

        Only containers named and labelled as Forge sandbox runs, with this
        installation's owner label, older than RECLAIM_MIN_AGE_SECONDS by the
        daemon's own clock, and not running in this process. Containers
        without an owner label (made before the label existed) are counted,
        never removed: on a shared daemon they may be another user's.
        Never raises: a failure is reported and the run goes ahead.
        """
        report = ReclaimReport()
        try:
            await self._reclaim(docker, report)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - housekeeping must not block a run
            report.errors.append(f"sweep: {type(exc).__name__}")
        if report.removed:
            logger.info("sandbox_reclaimed count=%d names=%s", len(report.removed), ",".join(report.removed))
        if report.errors:
            logger.info("sandbox_reclaim_failed errors=%s", "; ".join(report.errors))
        return report

    async def _reclaim(self, docker: str, report: "ReclaimReport") -> None:
        code, stdout, _ = await _call(
            docker, "ps", "--all", "--no-trunc", "--filter", "label=forge.exec=1",
            "--format", '{{.Names}}|{{.Label "' + OWNER_LABEL + '"}}',
        )
        if code != 0:
            report.errors.append(f"docker ps: exit {code}")
            return
        candidates = []
        for line in stdout.splitlines():
            name, _, owner = line.strip().partition("|")
            if not name:
                continue
            if not owner:
                report.unowned += 1
            elif owner == self.owner and _CONTAINER_NAME.fullmatch(name) and name not in _LIVE_CONTAINERS:
                candidates.append(name)
        if not candidates:
            return
        code, stdout, _ = await _call(docker, "info", "--format", "{{.SystemTime}}")
        now = _parse_docker_time(stdout) if code == 0 else None
        if now is None:
            report.errors.append("docker info: the daemon time could not be read")
            return
        code, stdout, _ = await _call(
            docker, "inspect", "--format",
            '{{.Name}}|{{.Created}}|{{index .Config.Labels "' + OWNER_LABEL + '"}}', *candidates,
        )
        # A container removed since listing makes inspect fail; parse the rest.
        for line in stdout.splitlines():
            name, created_text, owner = (line.strip().split("|") + ["", "", ""])[:3]
            name = name.lstrip("/")
            created = _parse_docker_time(created_text)
            if name not in candidates or owner != self.owner or created is None:
                continue
            if now - created < timedelta(seconds=RECLAIM_MIN_AGE_SECONDS):
                report.recent += 1
                continue
            errors: list[str] = []
            await self._remove(docker, name, errors)
            if errors:
                report.errors.extend(errors)
            else:
                report.removed.append(name)

    async def _container_state(self, docker: str, name: str) -> "_ContainerState":
        code, stdout, _ = await _call(
            docker, "inspect", "--format",
            "{{.State.Running}}|{{.State.OOMKilled}}|{{.State.ExitCode}}|{{.State.Error}}", name,
        )
        if code != 0:
            return _ContainerState(running=False, oom_killed=False, exit_code=None, start_error="")
        running, oom, exit_code, error = (stdout.strip().split("|", 3) + ["", "", "", ""])[:4]
        return _ContainerState(
            running=running == "true",
            oom_killed=oom == "true",
            exit_code=int(exit_code) if exit_code.lstrip("-").isdigit() else None,
            start_error=error.strip(),
        )

    @staticmethod
    async def _remove(docker: str, name: str, errors: list[str]) -> None:
        try:
            code, _, stderr = await _call(docker, "rm", "--force", name)
        except (OSError, asyncio.TimeoutError) as exc:
            errors.append(f"docker rm {name}: {type(exc).__name__}")
            return
        if code != 0 and "No such container" not in stderr:
            errors.append(f"docker rm {name}: exit {code}")
            logger.warning("sandbox_cleanup_failed name=%s exit_code=%d", name, code)

    @staticmethod
    def _docker(workspace_root: Path) -> str:
        docker = find_on_path("docker", exclude=(Path.cwd(), workspace_root))
        if docker is None:
            raise SandboxUnavailableError("Sandbox refused: the Docker CLI was not found on PATH")
        return str(docker)


@dataclass
class ReclaimReport:
    removed: list[str] = field(default_factory=list)
    recent: int = 0  # this installation's, too young to be certainly left over
    unowned: int = 0  # no owner label: made before it existed, or elsewhere
    errors: list[str] = field(default_factory=list)


def default_owner_path() -> Path:
    return Path.home() / ".forge" / "sandbox-owner"


def installation_owner(path: Path | None = None) -> str:
    """This Forge installation's sandbox owner ID, created on first use.

    When the file cannot be read or written, or holds something else, a
    per-process ID is used instead and nothing is overwritten: containers
    left behind then are not reclaimed by later runs, which is logged.
    """
    path = path or default_owner_path()
    for _ in range(2):
        try:
            text = path.read_text(encoding="ascii").strip()
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError) as exc:
            return _ephemeral_owner(f"{path} could not be read ({type(exc).__name__})")
        else:
            if _OWNER_ID.fullmatch(text):
                return text
            return _ephemeral_owner(f"{path} does not hold an owner ID")
        owner = uuid4().hex
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive: two processes creating it at once agree on one ID.
            with path.open("x", encoding="ascii") as handle:
                handle.write(owner + "\n")
            return owner
        except FileExistsError:
            continue
        except OSError as exc:
            return _ephemeral_owner(f"{path} could not be written ({type(exc).__name__})")
    return _ephemeral_owner(f"{path} could not be read")


def _ephemeral_owner(reason: str) -> str:
    logger.warning(
        "sandbox_owner_ephemeral reason=%s: containers left by this process will not be reclaimed later", reason
    )
    return uuid4().hex


def _parse_docker_time(text: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _detail(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return f": {lines[-1][:300]}" if lines else ""


def _explain_docker_failure(stderr: str, image: str) -> str:
    text = stderr.strip()
    lowered = text.casefold()
    if "no such image" in lowered or "no such object" in lowered:
        return (
            f"Sandbox refused: the image {image} is not built; "
            "build it with: docker build -f deploy/sandbox/Dockerfile -t forge-sandbox:latest ."
        )
    if "cannot connect" in lowered or "error during connect" in lowered or "daemon" in lowered:
        return "Sandbox refused: the Docker daemon is not running"
    first_line = text.splitlines()[0][:300] if text else "no detail"
    return f"Sandbox refused: Docker could not be queried ({first_line})"


async def _call(docker: str, *arguments: str) -> tuple[int, str, str]:
    """A short docker CLI call with a bounded wait."""
    try:
        process = await asyncio.create_subprocess_exec(
            docker,
            *arguments,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise SandboxUnavailableError("Sandbox refused: the Docker CLI could not be started") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), DOCKER_CALL_TIMEOUT_SECONDS)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    return process.returncode or 0, stdout.decode("utf-8", errors="replace"), stderr.decode("utf-8", errors="replace")


async def _exited(process: asyncio.subprocess.Process, timeout: float) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while process.returncode is None:
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(EXIT_POLL_SECONDS, remaining))
    return True


async def _end_client(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    await _exited(process, 5.0)


async def _capture(stream: asyncio.StreamReader | None, sink: _OutputSink, limit: int) -> None:
    if stream is None:
        return
    while chunk := await stream.read(64 * 1024):
        sink.add(chunk, limit)


async def _drain(readers: list[asyncio.Task[None]], stdout: _OutputSink, stderr: _OutputSink) -> None:
    _, pending = await asyncio.wait(readers, timeout=OUTPUT_DRAIN_SECONDS)
    for task, sink in zip(readers, (stdout, stderr)):
        if task in pending:
            task.cancel()
            sink.truncated = True
    await asyncio.gather(*readers, return_exceptions=True)
