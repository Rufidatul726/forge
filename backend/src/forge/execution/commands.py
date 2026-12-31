import asyncio
import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath, PureWindowsPath
from typing import Protocol

from forge.execution import audit, changes
from forge.execution.models import (
    HOST_CAPABILITIES,
    BackendCapabilities,
    CommandError,
    CommandExecutionError,
    CommandPermissionDeniedError,
    CommandPolicyError,
    CommandProposal,
    CommandResult,
    ChangeSummary,
    CommandValidationError,
    SandboxUnavailableError,
)
from forge.execution.windows_job import CREATE_SUSPENDED, WindowsJob

__all__ = [
    "CommandError",
    "CommandExecutionError",
    "CommandPermissionDeniedError",
    "CommandPolicyError",
    "CommandProposal",
    "CommandResult",
    "CommandRunner",
    "CommandValidationError",
    "ExecutionBackend",
    "HostBackend",
    "find_on_path",
]

DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_OUTPUT_BYTES = 1024 * 1024
MAX_ARGUMENTS = 64
MAX_ARGUMENT_BYTES = 16 * 1024
MAX_TOTAL_ARGUMENT_BYTES = 64 * 1024
TERMINATION_GRACE_SECONDS = 1.0
# How long to keep reading output after the command has ended or been killed.
OUTPUT_DRAIN_SECONDS = 5.0
EXIT_POLL_SECONDS = 0.05

_DEFAULT_ALLOWED_EXECUTABLES = frozenset(
    {"git", "npm", "node", "python", "python3", "pytest", "ruff", "uv"}
)
_ENVIRONMENT_ALLOWLIST = (
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "WINDIR",
)
logger = logging.getLogger("forge.execution")


@dataclass
class _OutputSink:
    """Output read so far, kept even if reading is abandoned."""

    chunks: list[bytes] = field(default_factory=list)
    size: int = 0
    truncated: bool = False

    def add(self, chunk: bytes, limit: int) -> None:
        remaining = limit - self.size
        if remaining > 0:
            self.chunks.append(chunk[:remaining])
            self.size += min(len(chunk), remaining)
        if len(chunk) > remaining:
            self.truncated = True

    def content(self) -> bytes:
        return b"".join(self.chunks)


class ExecutionBackend(Protocol):
    """Where an approved command runs. The runner's checks apply to every backend."""

    def locate(self, name: str, workspace_root: Path) -> PurePath:
        """The executable that will run for an allowed command name."""
        ...

    async def preflight(self, workspace_root: Path) -> BackendCapabilities:
        """Confirm the backend can run here, before the user is asked.

        Raises SandboxUnavailableError when it cannot. Returns what will
        enforce the run, which the approval prompt shows.
        """
        ...

    async def execute(self, proposal: CommandProposal, *, max_output_bytes: int) -> CommandResult:
        """Run an approved proposal exactly as it was shown."""
        ...


class CommandRunner:
    """Run explicitly approved development commands without invoking a shell."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        allowed_executables: frozenset[str] = _DEFAULT_ALLOWED_EXECUTABLES,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        backend: ExecutionBackend | None = None,
    ) -> None:
        try:
            root = workspace_root.expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise CommandValidationError("Workspace root cannot be resolved") from exc
        if not root.is_dir():
            raise CommandValidationError("Workspace root must be a directory")
        if max_output_bytes <= 0:
            raise ValueError("Command output limit must be positive")
        self.workspace_root = root
        self.allowed_executables = frozenset(
            name.casefold() for name in allowed_executables
        )
        self.max_output_bytes = max_output_bytes
        self.backend: ExecutionBackend = backend or HostBackend()

    async def run(
        self,
        argv: Sequence[str],
        *,
        approve: Callable[[CommandProposal], bool],
        cwd: str | Path = ".",
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> CommandResult:
        arguments = self._validate_arguments(argv)
        if not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
            raise CommandValidationError(
                "Command timeout must be greater than 0 and at most "
                f"{MAX_TIMEOUT_SECONDS:g} seconds"
            )
        self._check_executable_name(arguments[0])
        executable = self.backend.locate(arguments[0], self.workspace_root)
        working_directory = self._resolve_working_directory(cwd)
        context = audit.current_context()
        # Before approval: a backend that cannot run the command is refused
        # without asking, and the prompt shows what will enforce the run.
        try:
            capabilities = await self.backend.preflight(self.workspace_root)
        except SandboxUnavailableError:
            audit.command_refused(
                getattr(self.backend, "name", None), "sandbox_unavailable", context.task_id
            )
            raise
        proposal = CommandProposal(
            argv=tuple(arguments),
            executable=executable.name,
            executable_path=executable,
            workspace_root=self.workspace_root,
            working_directory=working_directory,
            timeout_seconds=timeout_seconds,
            backend=capabilities,
        )
        if approve(proposal) is not True:
            logger.warning(
                "command_denied root=%s executable=%s cwd=%s backend=%s task_id=%s",
                self.workspace_root,
                proposal.executable,
                working_directory.relative_to(self.workspace_root),
                proposal.backend.name,
                context.task_id,
            )
            raise CommandPermissionDeniedError("Command was not approved")

        # Before the start event: if this is cancelled, nothing ran.
        before = await self._snapshot()
        audit.command_started(proposal, context)
        started_at = time.perf_counter()

        def elapsed_ms() -> float:
            return (time.perf_counter() - started_at) * 1000

        # Every path out of the backend has an end event, so a start event
        # without one means Forge itself stopped during the run.
        try:
            result = await self.backend.execute(proposal, max_output_bytes=self.max_output_bytes)
        except asyncio.CancelledError:
            audit.command_finished(proposal, context, status="cancelled", duration_ms=elapsed_ms())
            raise
        except CommandError as exc:
            audit.command_finished(
                proposal, context, status="start_failed", duration_ms=elapsed_ms(),
                error_type=type(exc).__name__,
            )
            raise
        except Exception as exc:
            audit.command_finished(
                proposal, context, status="failed", duration_ms=elapsed_ms(),
                error_type=type(exc).__name__,
            )
            raise
        result = replace(
            result,
            backend=proposal.backend.name,
            run_id=proposal.run_id,
            isolation=proposal.backend.isolation.value,
            image_id=proposal.backend.image_id,
        )
        try:
            summary = await self._summarize(before)
        except asyncio.CancelledError:
            # The command has run; its end event must still be written.
            result = replace(result, changes=ChangeSummary.unavailable("cancelled before the workspace was checked"))
            audit.command_finished(
                proposal, context, status=audit.finish_status(result), duration_ms=result.duration_ms,
                result=result,
            )
            raise
        result = replace(result, changes=summary)
        audit.command_finished(
            proposal, context, status=audit.finish_status(result), duration_ms=result.duration_ms,
            result=result,
        )
        return result

    async def _snapshot(self) -> "changes.Snapshot | str":
        """A workspace snapshot, or why one could not be taken.

        Never stops a run: without a snapshot, the change summary says the
        changes are unknown.
        """
        try:
            return await asyncio.to_thread(changes.snapshot, self.workspace_root)
        except changes.SnapshotError as exc:
            # INFO: the CLI and the model are already told the changes are unknown.
            logger.info("command_snapshot_failed root=%s reason=%s", self.workspace_root, exc)
            return str(exc)

    async def _summarize(self, before: "changes.Snapshot | str") -> ChangeSummary:
        if isinstance(before, str):
            return ChangeSummary.unavailable(before)
        after = await self._snapshot()
        if isinstance(after, str):
            return ChangeSummary.unavailable(after)
        return changes.compare(before, after)

    @staticmethod
    def _validate_arguments(argv: Sequence[str]) -> list[str]:
        if isinstance(argv, (str, bytes)) or not argv or len(argv) > MAX_ARGUMENTS:
            raise CommandValidationError(
                f"Command must contain between 1 and {MAX_ARGUMENTS} separate arguments"
            )
        arguments = list(argv)
        if any(
            not isinstance(argument, str) or "\x00" in argument
            for argument in arguments
        ):
            raise CommandValidationError("Command arguments must be valid strings")
        try:
            argument_sizes = [len(argument.encode("utf-8")) for argument in arguments]
        except UnicodeEncodeError as exc:
            raise CommandValidationError(
                "Command arguments must be valid UTF-8 strings"
            ) from exc
        if any(size > MAX_ARGUMENT_BYTES for size in argument_sizes):
            raise CommandValidationError("A command argument exceeds the size limit")
        if sum(argument_sizes) > MAX_TOTAL_ARGUMENT_BYTES:
            raise CommandValidationError(
                "Command arguments exceed the total size limit"
            )
        if not arguments[0].strip() or arguments[0] != arguments[0].strip():
            raise CommandValidationError(
                "Command executable must not be empty or contain surrounding whitespace"
            )
        return arguments

    def _check_executable_name(self, name: str) -> None:
        path = PureWindowsPath(name)
        if "/" in name or "\\" in name or path.drive or path.is_absolute():
            raise CommandPolicyError(
                "Executable paths are not permitted; use an allowed command name"
            )
        if Path(name).stem.casefold() not in self.allowed_executables:
            raise CommandPolicyError(
                "Executable is not allowed by the workspace command policy"
            )

    def _resolve_working_directory(self, cwd: str | Path) -> Path:
        path_text = str(cwd)
        relative = Path(path_text)
        windows_path = PureWindowsPath(path_text)
        if (
            not path_text
            or "\x00" in path_text
            or relative.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or any(part == ".." for part in relative.parts)
        ):
            raise CommandValidationError(
                "Working directory must be relative to the workspace"
            )
        try:
            resolved = (self.workspace_root / relative).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise CommandValidationError("Working directory does not exist") from exc
        if not resolved.is_dir():
            raise CommandValidationError("Working directory must be a directory")
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise CommandPolicyError(
                "Working directory must remain inside the workspace"
            ) from exc
        return resolved



class HostBackend:
    """Runs the command as a host process, with the user's own access.

    Application policy, not a sandbox: the command can read and write
    anything the user can, use the network, and start other programs. The
    process tree is contained (a Windows job, or the POSIX process group)
    so nothing it starts outlives it, except what leaves the group on POSIX.
    """

    name = "host"

    def locate(self, name: str, workspace_root: Path) -> PurePath:
        executable = find_on_path(name, exclude=(Path.cwd(), workspace_root))
        if executable is None:
            raise CommandExecutionError("Allowed executable was not found on PATH")
        return executable.resolve()

    async def preflight(self, workspace_root: Path) -> BackendCapabilities:
        return HOST_CAPABILITIES

    async def execute(self, proposal: CommandProposal, *, max_output_bytes: int) -> CommandResult:
        run = _HostRun(proposal.workspace_root, max_output_bytes)
        return await run._execute(proposal, str(proposal.executable_path))


class _HostRun:
    """One host execution: start, contain, supervise and end the process tree."""

    def __init__(self, workspace_root: Path, max_output_bytes: int) -> None:
        self.workspace_root = workspace_root
        self.max_output_bytes = max_output_bytes

    async def _execute(
        self, proposal: CommandProposal, executable: str
    ) -> CommandResult:
        started_at = time.perf_counter()
        environment = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in _ENVIRONMENT_ALLOWLIST
        }
        environment["PYTHONIOENCODING"] = "utf-8"
        # Verification commands must not leave generated bytecode in a
        # benchmark fixture.  Besides being disposable noise, .pyc files are
        # binary and cannot be represented by the independent text-snapshot
        # verifier.
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["UV_OFFLINE"] = "1"
        creation_options: dict[str, object] = {}
        job: WindowsJob | None = None
        if os.name == "nt":
            # Started suspended, so the command is inside its job before it
            # can start any process of its own.
            creation_options["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
            )
            try:
                job = WindowsJob()
            except OSError as exc:
                self._log_containment_failure(proposal, exc)
                raise CommandExecutionError(
                    "Approved command was not started: a Windows job to contain it could not be created"
                ) from exc
        else:
            creation_options["start_new_session"] = True

        try:
            try:
                process = await asyncio.create_subprocess_exec(
                    executable,
                    *proposal.argv[1:],
                    cwd=proposal.working_directory,
                    env=environment,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    **creation_options,
                )
            except OSError as exc:
                logger.warning(
                    "command_start_failed root=%s executable=%s error_type=%s",
                    self.workspace_root,
                    proposal.executable,
                    type(exc).__name__,
                )
                raise CommandExecutionError(
                    "Approved command could not be started"
                ) from exc
            if job is not None:
                try:
                    job.assign(process.pid)
                    job.resume(process.pid)
                except OSError as exc:
                    # Still suspended: it has run no code. End it unrun.
                    if process.returncode is None:
                        process.kill()
                    await process.wait()
                    self._log_containment_failure(proposal, exc)
                    raise CommandExecutionError(
                        "Approved command was not run: it could not be placed in a Windows job"
                    ) from exc
            return await self._supervise(proposal, process, job, started_at)
        finally:
            if job is not None:
                # KILL_ON_JOB_CLOSE: anything still in the job ends here.
                job.close()

    async def _supervise(
        self,
        proposal: CommandProposal,
        process: asyncio.subprocess.Process,
        job: WindowsJob | None,
        started_at: float,
    ) -> CommandResult:
        stdout = _OutputSink()
        stderr = _OutputSink()
        process_wait_task = asyncio.create_task(process.wait())
        stdout_task = asyncio.create_task(self._capture(process.stdout, stdout))
        stderr_task = asyncio.create_task(self._capture(process.stderr, stderr))
        try:
            # The command ends when its own process exits. Whatever it left
            # behind is then ended too: the job on Windows, the process group
            # on POSIX. Process.wait() cannot detect that exit, because it
            # also waits for both pipes to close, which a leftover process
            # holding them can delay indefinitely.
            timed_out = not await self._exited(process, proposal.timeout_seconds)
            await self._terminate(process, job)
            await self._finish(process, process_wait_task, stdout_task, stderr_task, stdout, stderr)
        except asyncio.CancelledError:
            await asyncio.shield(self._terminate(process, job))
            await asyncio.shield(
                self._finish(process, process_wait_task, stdout_task, stderr_task, stdout, stderr)
            )
            duration_ms = (time.perf_counter() - started_at) * 1000
            logger.warning(
                "command_cancelled root=%s executable=%s cwd=%s duration_ms=%.2f",
                self.workspace_root,
                proposal.executable,
                proposal.working_directory.relative_to(self.workspace_root),
                duration_ms,
            )
            raise

        duration_ms = (time.perf_counter() - started_at) * 1000
        stdout_content, stderr_content = stdout.content(), stderr.content()
        result = CommandResult(
            executable=proposal.executable,
            working_directory=proposal.working_directory.relative_to(self.workspace_root).as_posix()
            or ".",
            exit_code=process.returncode,
            stdout=stdout_content.decode("utf-8", errors="replace"),
            stderr=stderr_content.decode("utf-8", errors="replace"),
            stdout_truncated=stdout.truncated,
            stderr_truncated=stderr.truncated,
            timed_out=timed_out,
            duration_ms=duration_ms,
        )
        logger.info(
            "command_completed root=%s executable=%s cwd=%s exit_code=%s timed_out=%s "
            "stdout_bytes=%d stderr_bytes=%d output_truncated=%s duration_ms=%.2f",
            self.workspace_root,
            result.executable,
            result.working_directory,
            result.exit_code,
            result.timed_out,
            len(stdout_content),
            len(stderr_content),
            stdout.truncated or stderr.truncated,
            result.duration_ms,
        )
        return result

    @staticmethod
    async def _exited(process: asyncio.subprocess.Process, timeout: float) -> bool:
        """Whether the process itself exits within ``timeout``, pipes aside.

        ``returncode`` is set as soon as the process ends, before its pipes
        close.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while process.returncode is None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(EXIT_POLL_SECONDS, remaining))
        return True

    async def _capture(self, stream: asyncio.StreamReader | None, sink: _OutputSink) -> None:
        if stream is None:
            return
        while chunk := await stream.read(64 * 1024):
            sink.add(chunk, self.max_output_bytes)

    async def _drain(
        self,
        stdout_task: "asyncio.Task[None]",
        stderr_task: "asyncio.Task[None]",
        stdout: _OutputSink,
        stderr: _OutputSink,
    ) -> None:
        """Wait a bounded time for both pipes to close after the command ended.

        A process that outlived the command and kept the pipes open (on
        POSIX, one that left the process group) would otherwise hold the
        runner until it exits. What was read is kept and marked truncated.
        """
        _, pending = await asyncio.wait(
            {stdout_task, stderr_task}, timeout=OUTPUT_DRAIN_SECONDS
        )
        if not pending:
            return
        logger.warning(
            "command_output_left_open root=%s streams=%d",
            self.workspace_root,
            len(pending),
        )
        for task, sink in ((stdout_task, stdout), (stderr_task, stderr)):
            if task in pending:
                task.cancel()
                sink.truncated = True
        await asyncio.gather(*pending, return_exceptions=True)

    async def _finish(
        self,
        process: asyncio.subprocess.Process,
        process_wait_task: "asyncio.Task[int]",
        stdout_task: "asyncio.Task[None]",
        stderr_task: "asyncio.Task[None]",
        stdout: _OutputSink,
        stderr: _OutputSink,
    ) -> None:
        """Collect output and close the pipes, each within a bounded time."""
        await self._drain(stdout_task, stderr_task, stdout, stderr)
        if not process_wait_task.done():
            # A process outside our reach still holds a pipe. Close our end
            # so asyncio can finish the transport; there is no public API.
            transport = getattr(process, "_transport", None)
            if transport is not None:
                transport.close()
        _, pending = await asyncio.wait({process_wait_task}, timeout=OUTPUT_DRAIN_SECONDS)
        if pending:
            process_wait_task.cancel()
            await asyncio.gather(process_wait_task, return_exceptions=True)

    async def _terminate(
        self, process: asyncio.subprocess.Process, job: WindowsJob | None
    ) -> None:
        """End the command and everything it started that is still reachable.

        Called once the command's own process has exited or timed out, and on
        cancellation. Never waits for the pipes, only for the process itself.
        """
        if job is not None:
            try:
                job.terminate()
            except OSError as exc:
                logger.warning(
                    "command_job_termination_failed pid=%d error_type=%s",
                    process.pid,
                    type(exc).__name__,
                )
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await self._exited(process, TERMINATION_GRACE_SECONDS * 5)
            return

        # POSIX: the command leads its own process group (start_new_session),
        # so the group ID is its PID. Processes that called setsid() have left
        # the group and are not reached; containing them needs the sandbox.
        if process.returncode is not None:
            # The leader has exited; end anything it left in its group.
            self._kill_group(process.pid, signal.SIGKILL)
            return

        if not self._kill_group(process.pid, signal.SIGTERM):
            return
        await self._exited(process, TERMINATION_GRACE_SECONDS)
        self._kill_group(process.pid, signal.SIGKILL)
        await self._exited(process, TERMINATION_GRACE_SECONDS * 5)

    @staticmethod
    def _kill_group(process_group: int, signal_number: int) -> bool:
        """Signal a process group; False when it no longer exists."""
        try:
            os.killpg(process_group, signal_number)
        except ProcessLookupError:
            return False
        except PermissionError:
            logger.warning("command_group_signal_denied pgid=%d", process_group)
            return False
        return True

    def _log_containment_failure(self, proposal: CommandProposal, exc: OSError) -> None:
        logger.warning(
            "command_containment_failed root=%s executable=%s error_type=%s winerror=%s",
            self.workspace_root,
            proposal.executable,
            type(exc).__name__,
            getattr(exc, "winerror", None) or exc.errno,
        )


def find_on_path(name: str, *, exclude: Sequence[Path] = ()) -> Path | None:
    """Find an executable in the absolute directories on PATH.

    shutil.which on Windows searches the current directory first, even with
    an explicit path, and relative PATH entries such as "." resolve against
    the current directory everywhere. Running the CLI inside an untrusted
    repository could then start a planted git.bat or python.exe. Only
    absolute PATH entries are searched, and the excluded directories (the
    current folder and the workspace) are skipped.
    """
    excluded = {_normalized_directory(path) for path in exclude}
    if os.name == "nt":
        extensions = [ext for ext in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if ext]
        has_extension = any(name.casefold().endswith(ext.casefold()) for ext in extensions)
        candidates = [name] if has_extension else [name + ext for ext in extensions]
    else:
        candidates = [name]
    for entry in os.environ.get("PATH", os.defpath).split(os.pathsep):
        entry = entry.strip().strip('"')
        if not entry or not os.path.isabs(entry):
            continue
        directory = Path(entry)
        if _normalized_directory(directory) in excluded:
            continue
        for candidate in candidates:
            path = directory / candidate
            if path.is_file() and os.access(path, os.X_OK):
                return path
    return None


def _normalized_directory(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    return os.path.normcase(str(resolved))
