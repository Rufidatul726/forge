"""Structured audit events for every command execution (design §4.8).

One ``command_started`` event after approval and one ``command_finished``
event on every path out of the backend (completion, timeout, out-of-memory
kill, start failure, cancellation), on the ``forge.execution`` logger. A
refusal before approval (an unavailable sandbox) is ``command_refused``;
a denial keeps the existing ``command_denied`` event.

Never logged: the arguments and the output. The arguments are identified by
``argc`` and ``argv_sha256`` only. The hash correlates runs; it does not hide
a short, guessable command line from someone who can read the log.

Each event carries its fields twice: as ``key=value`` text in the message,
and as a dict in the record's ``execution`` attribute, which the JSON log
formatter emits as a JSON object. The CLI installs no log handler, so the
events are only written where the host application configures logging.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal

from forge.execution.models import BackendCapabilities, CommandProposal, CommandResult

logger = logging.getLogger("forge.execution")

# How the run was allowed. interactive_approved: the approval callback said
# yes. autonomous_grant: the execution policy did not require approval.
ApprovalKind = Literal["interactive_approved", "autonomous_grant"]
FinishStatus = Literal["completed", "timed_out", "oom_killed", "start_failed", "cancelled", "failed"]


@dataclass(frozen=True)
class AuditContext:
    """Who asked for a run, which the runner cannot see from its arguments."""

    approval: ApprovalKind = "interactive_approved"
    task_id: str | None = None  # the session ID when the agent has one


_NO_CONTEXT = AuditContext()  # frozen, so safe to share as the default
_context: contextvars.ContextVar[AuditContext] = contextvars.ContextVar(
    "forge_execution_audit_context", default=_NO_CONTEXT
)


@contextmanager
def audit_context(*, approval: ApprovalKind, task_id: str | None) -> Iterator[None]:
    """Attach the approval kind and task to runs started inside the block.

    A context variable rather than a run() argument, so command runners
    injected into the agent keep their existing call signature.
    """
    token = _context.set(AuditContext(approval=approval, task_id=task_id))
    try:
        yield
    finally:
        _context.reset(token)


def current_context() -> AuditContext:
    return _context.get()


def argv_digest(argv: tuple[str, ...]) -> str:
    encoded = json.dumps(list(argv), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _backend_fields(backend: BackendCapabilities) -> dict[str, Any]:
    return {
        "backend": backend.name,
        "isolation": backend.isolation.value,
        "image_id": backend.image_id,
        "network": backend.network,
        "limits": asdict(backend.limits) if backend.limits is not None else None,
    }


def _emit(level: int, event: str, fields: dict[str, Any]) -> None:
    text = " ".join(f"{key}={_text(value)}" for key, value in fields.items())
    logger.log(level, "%s %s", event, text, extra={"execution": {"event": event, **fields}})


def _text(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"), default=str)
    return str(value)


def command_refused(backend_name: str | None, reason: str, task_id: str | None) -> None:
    _emit(logging.INFO, "command_refused", {"backend": backend_name, "reason": reason, "task_id": task_id})


def command_started(proposal: CommandProposal, context: AuditContext) -> None:
    _emit(
        logging.INFO,
        "command_started",
        {
            "run_id": proposal.run_id,
            "task_id": context.task_id,
            **_backend_fields(proposal.backend),
            "executable": proposal.executable,
            "argc": len(proposal.argv),
            "argv_sha256": argv_digest(proposal.argv),
            "cwd": proposal.working_directory.relative_to(proposal.workspace_root).as_posix() or ".",
            "timeout_seconds": proposal.timeout_seconds,
            "approval": context.approval,
        },
    )


def finish_status(result: CommandResult) -> FinishStatus:
    if result.timed_out:
        return "timed_out"
    if result.oom_killed:
        return "oom_killed"
    return "completed"


def command_finished(
    proposal: CommandProposal,
    context: AuditContext,
    *,
    status: FinishStatus,
    duration_ms: float,
    result: CommandResult | None = None,
    error_type: str | None = None,
) -> None:
    fields: dict[str, Any] = {
        "run_id": proposal.run_id,
        "task_id": context.task_id,
        "backend": proposal.backend.name,
        "isolation": proposal.backend.isolation.value,
        "status": status,
        "duration_ms": round(duration_ms, 2),
    }
    if result is not None:
        fields.update(
            exit_code=result.exit_code,
            oom_killed=result.oom_killed,
            stdout_bytes=len(result.stdout.encode("utf-8")),
            stderr_bytes=len(result.stderr.encode("utf-8")),
            output_truncated=result.stdout_truncated or result.stderr_truncated,
            cleanup_ok=not result.cleanup_errors,
            cleanup_errors=list(result.cleanup_errors),
        )
        changes = result.changes
        known = changes is not None and changes.available
        # None: the change summary is unavailable, not "no changes".
        fields.update(
            changed_path_count=changes.changed_count if known else None,
            outside_link_count=len(changes.outside_links) if known else None,
        )
    if error_type is not None:
        fields["error_type"] = error_type
    _emit(logging.INFO, "command_finished", fields)
