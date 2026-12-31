"""M6.3: one audit start event and one end event per command execution.

Design: docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.8. The runner emits
`command_started` after approval and `command_finished` on every path out of
the backend, on the `forge.execution` logger. A refusal before approval is
`command_refused`; a denial keeps `command_denied` and has no start event.
Arguments and output never reach the log.
"""

import asyncio
import hashlib
import json
import logging
from pathlib import PurePosixPath

import pytest

from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
from forge.agent.registry import ToolExecutionContext, _handle_run_command
from forge.agent.schemas import RunCommandArgs
from forge.api.observability import JsonLogFormatter
from forge.context import Workspace
from forge.execution import CommandRunner
from forge.execution.audit import audit_context, current_context
from forge.execution.models import (
    BackendCapabilities,
    CommandExecutionError,
    CommandPermissionDeniedError,
    CommandResult,
    IsolationLevel,
    ResourceLimits,
    SandboxUnavailableError,
)

SECRET_ARG = "FORGE_AUDIT_PRIVATE_ARGUMENT"
SECRET_OUT = "FORGE_AUDIT_PRIVATE_OUTPUT"
IMAGE_ID = "sha256:" + "ab" * 32
SANDBOX = BackendCapabilities(
    name="docker", isolation=IsolationLevel.CONTAINER, network="none", filesystem_isolated=True,
    process_tree_contained=True, image="forge-sandbox:latest", image_id=IMAGE_ID, limits=ResourceLimits(),
)


class FakeSandbox:
    name = "docker"

    def __init__(self, *, unavailable=False, start_fails=False, hangs=False, **result_fields):
        self.unavailable, self.start_fails, self.hangs = unavailable, start_fails, hangs
        self.result_fields = result_fields
        self.started = asyncio.Event() if hangs else None

    def locate(self, name, workspace_root):
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        if self.unavailable:
            raise SandboxUnavailableError("Sandbox refused: the Docker daemon is not running")
        return SANDBOX

    async def execute(self, proposal, *, max_output_bytes):
        if self.start_fails:
            raise CommandExecutionError("The sandbox container could not be created")
        if self.hangs:
            self.started.set()
            await asyncio.sleep(3600)
        fields = dict(
            executable=proposal.executable, working_directory=".", exit_code=0, stdout=SECRET_OUT + "\n",
            stderr="", stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=12.5,
        )
        fields.update(self.result_fields)
        return CommandResult(**fields)


def _events(caplog):
    return [r.execution for r in caplog.records if hasattr(r, "execution")]


def _run(tmp_path, backend, approve=lambda p: True, argv=("pytest", SECRET_ARG)):
    return asyncio.run(CommandRunner(tmp_path, backend=backend).run(list(argv), approve=approve))


@pytest.fixture
def audit_log(caplog):
    caplog.set_level(logging.INFO, logger="forge.execution")
    return caplog


def test_a_run_has_one_start_and_one_end_event_with_the_design_fields(tmp_path, audit_log):
    result = _run(tmp_path, FakeSandbox())
    started, finished = _events(audit_log)

    assert started["event"] == "command_started"
    assert started["run_id"] == finished["run_id"] == result.run_id
    assert (started["backend"], started["isolation"], started["image_id"], started["network"]) == (
        "docker", "container", IMAGE_ID, "none",
    )
    assert started["limits"]["memory_bytes"] == ResourceLimits().memory_bytes
    assert started["executable"] == "pytest"
    assert started["argc"] == 2
    expected = hashlib.sha256(json.dumps(["pytest", SECRET_ARG], separators=(",", ":")).encode()).hexdigest()
    assert started["argv_sha256"] == expected
    assert started["cwd"] == "."
    assert started["approval"] == "interactive_approved"

    assert finished["event"] == "command_finished"
    assert finished["status"] == "completed"
    assert finished["exit_code"] == 0
    assert finished["stdout_bytes"] == len(SECRET_OUT) + 1
    assert (finished["oom_killed"], finished["output_truncated"], finished["cleanup_ok"]) == (False, False, True)
    assert finished["duration_ms"] == 12.5


def test_arguments_and_output_never_reach_the_log(tmp_path, audit_log):
    _run(tmp_path, FakeSandbox())
    assert SECRET_ARG not in audit_log.text
    assert SECRET_OUT not in audit_log.text
    formatter = JsonLogFormatter()
    for record in audit_log.records:
        line = formatter.format(record)
        assert SECRET_ARG not in line and SECRET_OUT not in line


def test_a_real_host_run_is_audited_without_its_arguments_or_output(tmp_path, audit_log):
    result = _run(tmp_path, None, argv=("python", "-c", f"print({SECRET_OUT!r}) # {SECRET_ARG}"))
    assert result.stdout.strip() == SECRET_OUT
    started, finished = _events(audit_log)
    assert (started["backend"], started["isolation"], started["network"], started["limits"]) == (
        "host", "none", "host", None,
    )
    assert finished["status"] == "completed"
    assert SECRET_ARG not in audit_log.text and SECRET_OUT not in audit_log.text


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"timed_out": True, "exit_code": None}, "timed_out"),
        ({"oom_killed": True, "exit_code": 137}, "oom_killed"),
        ({"exit_code": 3}, "completed"),
    ],
)
def test_the_end_status_follows_the_result(tmp_path, audit_log, fields, status):
    _run(tmp_path, FakeSandbox(**fields))
    [_, finished] = _events(audit_log)
    assert finished["status"] == status
    assert finished["exit_code"] == fields["exit_code"]


def test_failed_cleanup_is_in_the_end_event(tmp_path, audit_log):
    _run(tmp_path, FakeSandbox(cleanup_errors=("docker rm forge-exec-x: exit 1",)))
    [_, finished] = _events(audit_log)
    assert finished["cleanup_ok"] is False
    assert finished["cleanup_errors"] == ["docker rm forge-exec-x: exit 1"]


def test_truncated_output_is_flagged(tmp_path, audit_log):
    _run(tmp_path, FakeSandbox(stderr_truncated=True))
    assert _events(audit_log)[1]["output_truncated"] is True


def test_a_start_failure_ends_with_start_failed(tmp_path, audit_log):
    with pytest.raises(CommandExecutionError):
        _run(tmp_path, FakeSandbox(start_fails=True))
    started, finished = _events(audit_log)
    assert finished["run_id"] == started["run_id"]
    assert finished["status"] == "start_failed"
    assert finished["error_type"] == "CommandExecutionError"
    assert "exit_code" not in finished


def test_cancellation_ends_with_cancelled(tmp_path, audit_log):
    backend = FakeSandbox(hangs=True)

    async def scenario():
        task = asyncio.create_task(CommandRunner(tmp_path, backend=backend).run(["pytest"], approve=lambda p: True))
        await backend.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    started, finished = _events(audit_log)
    assert finished["run_id"] == started["run_id"]
    assert finished["status"] == "cancelled"


def test_a_denial_has_no_start_event(tmp_path, audit_log):
    with pytest.raises(CommandPermissionDeniedError):
        _run(tmp_path, FakeSandbox(), approve=lambda p: False)
    assert _events(audit_log) == []
    assert "command_denied" in audit_log.text
    assert "backend=docker" in audit_log.text


def test_an_unavailable_sandbox_is_a_refusal_with_no_start_event(tmp_path, audit_log):
    with pytest.raises(SandboxUnavailableError):
        _run(tmp_path, FakeSandbox(unavailable=True))
    [refused] = _events(audit_log)
    assert refused == {"event": "command_refused", "backend": "docker", "reason": "sandbox_unavailable", "task_id": None}


# --- The run_command tool says how the run was allowed, and for which task ----------


def _tool(tmp_path, *, policy, approve=lambda p: True, backend=None):
    ctx = ToolExecutionContext(
        workspace=Workspace(tmp_path),
        command_runner=CommandRunner(tmp_path, backend=backend or FakeSandbox()),
        approve_write=lambda proposal: True,
        approve_command=approve,
        policy_config=ExecutionPolicyConfig(policy=policy, allowed_autonomous_tools={"run_command"}),
        task_id="f" * 32,
    )
    return asyncio.run(_handle_run_command(RunCommandArgs(argv=["pytest"]), ctx))


def test_tool_run_with_a_prompt_is_interactive_approved(tmp_path, audit_log):
    result = _tool(tmp_path, policy=ExecutionPolicy.NORMAL)
    started, finished = _events(audit_log)
    assert started["approval"] == "interactive_approved"
    assert started["task_id"] == finished["task_id"] == "f" * 32
    assert started["run_id"] == result.command_run_id


def test_tool_run_without_a_prompt_is_an_autonomous_grant(tmp_path, audit_log):
    # The callback would deny; autonomous mode never consults it.
    _tool(tmp_path, policy=ExecutionPolicy.AUTONOMOUS, approve=lambda p: False)
    assert _events(audit_log)[0]["approval"] == "autonomous_grant"


def test_tool_refusal_names_the_task(tmp_path, audit_log):
    _tool(tmp_path, policy=ExecutionPolicy.NORMAL, backend=FakeSandbox(unavailable=True))
    assert _events(audit_log)[0]["task_id"] == "f" * 32


def test_audit_context_is_restored_after_the_block():
    before = current_context()
    with audit_context(approval="autonomous_grant", task_id="t"):
        assert current_context().approval == "autonomous_grant"
    assert current_context() == before


def test_json_formatter_emits_the_event_as_an_object(tmp_path, audit_log):
    _run(tmp_path, FakeSandbox())
    record = next(r for r in audit_log.records if getattr(r, "execution", None))
    payload = json.loads(JsonLogFormatter().format(record))
    assert payload["logger"] == "forge.execution"
    assert payload["execution"]["event"] == "command_started"
    assert payload["message"].startswith("command_started run_id=")
