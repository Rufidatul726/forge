"""Provider-neutral models shared by the command runner and its backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePath
from uuid import uuid4


class CommandError(Exception):
    """Base exception for controlled command execution."""


class CommandValidationError(CommandError):
    """The command request is malformed or exceeds configured limits."""


class CommandPolicyError(CommandError):
    """The requested executable is not permitted by the command policy."""


class CommandExecutionError(CommandError):
    """An approved command could not be started."""


class CommandPermissionDeniedError(CommandError):
    """The requested command was not explicitly approved."""


class SandboxUnavailableError(CommandExecutionError):
    """The selected sandbox cannot run the command, so it is refused.

    There is never a fallback to running on the host: that is the user's
    decision, made by selecting the host backend.
    """


class IsolationLevel(str, Enum):
    NONE = "none"  # host backend: application policy only
    CONTAINER = "container"  # namespaces, cgroups and seccomp (Docker)


@dataclass(frozen=True)
class ResourceLimits:
    cpus: float = 1.0
    memory_bytes: int = 1 << 30  # swap is set equal, so no extra swap
    pids: int = 256
    tmp_bytes: int = 256 << 20  # /tmp, which is also HOME
    open_files: int = 1024

    def describe(self) -> str:
        return (
            f"{self.cpus:g} CPU, {self.memory_bytes >> 20} MiB memory, {self.pids} processes, "
            f"{self.tmp_bytes >> 20} MiB /tmp"
        )


@dataclass(frozen=True)
class BackendCapabilities:
    """What a backend actually enforces. A backend must not claim more."""

    name: str
    isolation: IsolationLevel
    network: str  # "host" (unrestricted) or "none"
    filesystem_isolated: bool
    process_tree_contained: bool
    image: str | None = None
    image_id: str | None = None  # the exact image that runs, checked before each run
    limits: ResourceLimits | None = None

    @property
    def sandboxed(self) -> bool:
        return self.isolation is not IsolationLevel.NONE


HOST_CAPABILITIES = BackendCapabilities(
    name="host",
    isolation=IsolationLevel.NONE,
    network="host",
    filesystem_isolated=False,
    # Windows: a Job Object; POSIX: the process group, which setsid() leaves.
    process_tree_contained=False,
)


@dataclass(frozen=True)
class CommandProposal:
    argv: tuple[str, ...] = field(repr=False)
    executable: str
    executable_path: PurePath  # a host path, or the name inside a sandbox image
    workspace_root: Path
    working_directory: Path
    timeout_seconds: float
    backend: BackendCapabilities = HOST_CAPABILITIES
    # Identifies this run in the session record, the logs and (for a
    # container backend) the container's name and label.
    run_id: str = field(default_factory=lambda: uuid4().hex)


@dataclass(frozen=True)
class ChangeSummary:
    """What a command changed in the workspace, from a snapshot before and after.

    Compares path, size and modification time of files outside ignored and
    credential directories. Not a rollback: command changes are not
    checkpointed. ``available`` is False, with ``reason``, when a snapshot
    could not be taken; nothing is known about changes then.
    """

    available: bool = True
    reason: str | None = None
    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    # Full counts; the path lists above are capped together.
    added_count: int = 0
    modified_count: int = 0
    deleted_count: int = 0
    truncated: bool = False
    # New or retargeted symlinks or junctions whose target resolves outside
    # the workspace or cannot be checked (on Windows, a link a Docker Desktop
    # container made). Capped separately at the same limit.
    outside_links: tuple[str, ...] = ()

    @property
    def changed_count(self) -> int:
        return self.added_count + self.modified_count + self.deleted_count

    @classmethod
    def unavailable(cls, reason: str) -> "ChangeSummary":
        return cls(available=False, reason=reason)


@dataclass(frozen=True)
class CommandResult:
    executable: str
    working_directory: str
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    timed_out: bool
    duration_ms: float
    backend: str = "host"
    oom_killed: bool = False
    # Cleanup that failed, such as a container that could not be removed.
    # Never ignored silently: callers can show it, and it is logged.
    cleanup_errors: tuple[str, ...] = ()
    # Stamped by CommandRunner from the approved proposal, so the result says
    # what ran it whichever backend built it.
    run_id: str | None = None
    isolation: str = "none"
    image_id: str | None = None
    # Set by CommandRunner for every run that returned a result.
    changes: ChangeSummary | None = None
