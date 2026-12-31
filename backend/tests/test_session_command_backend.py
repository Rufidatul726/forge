"""M6.3: session history records where each agent command ran.

Design: docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.8, last paragraph. The
session outcome of a `run_command` call gains its status, backend,
isolation, image ID and run ID, so a stored session says whether a command
ran sandboxed. Arguments and output stay out of the record, as before.
"""

import asyncio
import re
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
from forge.agent.registry import ToolExecutionContext, _handle_run_command
from forge.agent.schemas import RunCommandArgs
from forge.cli import _describe_command_record, app
from forge.context import Workspace
from forge.execution import CommandRunner
from forge.execution.commands import HostBackend
from forge.execution.docker_sandbox import DockerSandboxBackend
from forge.execution.models import (
    BackendCapabilities,
    CommandExecutionError,
    CommandProposal,
    CommandResult,
    IsolationLevel,
    ResourceLimits,
    SandboxUnavailableError,
)
from forge.sessions import SessionStore

IMAGE_ID = "sha256:" + "cd" * 32
RUN_ID = re.compile(r"[0-9a-f]{32}")
SANDBOX = BackendCapabilities(
    name="docker", isolation=IsolationLevel.CONTAINER, network="none", filesystem_isolated=True,
    process_tree_contained=True, image="forge-sandbox:latest", image_id=IMAGE_ID, limits=ResourceLimits(),
)
cli = CliRunner()


@pytest.fixture(autouse=True)
def configured_ollama_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")


class FakeSandbox:
    """Reports what a real Docker preflight would; runs nothing."""

    name = "docker"

    def __init__(self, *, unavailable=False, start_fails=False):
        self.unavailable, self.start_fails = unavailable, start_fails
        self.executed: list[CommandProposal] = []

    def locate(self, name, workspace_root):
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        if self.unavailable:
            raise SandboxUnavailableError("Sandbox refused: the Docker daemon is not running")
        return SANDBOX

    async def execute(self, proposal, *, max_output_bytes):
        self.executed.append(proposal)
        if self.start_fails:
            raise CommandExecutionError("The sandbox container could not be created")
        # A backend's own fields are overwritten by the runner from the proposal.
        return CommandResult(
            executable=proposal.executable, working_directory=".", exit_code=0, stdout="ok\n", stderr="",
            stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1.0,
        )


# --- The runner stamps every result from the approved proposal -------------------


def test_host_result_carries_its_run_id_and_no_isolation(tmp_path):
    proposals = []

    def approve(proposal):
        proposals.append(proposal)
        return True

    result = asyncio.run(CommandRunner(tmp_path).run(["python", "-c", "pass"], approve=approve))
    assert RUN_ID.fullmatch(result.run_id)
    assert result.run_id == proposals[0].run_id
    assert (result.backend, result.isolation, result.image_id) == ("host", "none", None)


def test_sandbox_result_is_stamped_from_the_proposal(tmp_path):
    backend = FakeSandbox()
    result = asyncio.run(CommandRunner(tmp_path, backend=backend).run(["pytest"], approve=lambda p: True))
    assert result.run_id == backend.executed[0].run_id
    assert (result.backend, result.isolation, result.image_id) == ("docker", "container", IMAGE_ID)


def test_every_proposal_gets_its_own_run_id(tmp_path):
    seen = []
    runner = CommandRunner(tmp_path, backend=FakeSandbox())
    for _ in range(3):
        asyncio.run(runner.run(["pytest"], approve=lambda p: seen.append(p.run_id) or True))
    assert len(set(seen)) == 3


def test_docker_backend_refuses_a_malformed_run_id_before_any_docker_call(tmp_path, monkeypatch):
    async def no_process(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_process)
    proposal = CommandProposal(
        ("pytest",), "pytest", PurePosixPath("pytest"), tmp_path, tmp_path, 5.0, SANDBOX, run_id="x,label=evil"
    )
    with pytest.raises(CommandExecutionError, match="malformed run id"):
        asyncio.run(DockerSandboxBackend().execute(proposal, max_output_bytes=1024))


# --- The run_command tool reports where the command ran ---------------------------


def _run_tool(tmp_path: Path, backend, approve=lambda p: True, policy=ExecutionPolicy.NORMAL):
    ctx = ToolExecutionContext(
        workspace=Workspace(tmp_path),
        command_runner=CommandRunner(tmp_path, backend=backend),
        approve_write=lambda proposal: True,
        approve_command=approve,
        policy_config=ExecutionPolicyConfig(policy=policy, allowed_autonomous_tools={"run_command"}),
    )
    return asyncio.run(_handle_run_command(RunCommandArgs(argv=["pytest"]), ctx))


def test_tool_records_a_sandboxed_run(tmp_path):
    backend = FakeSandbox()
    result = _run_tool(tmp_path, backend)
    assert result.command_status == "passed"
    assert (result.command_backend, result.command_isolation, result.command_image_id) == ("docker", "container", IMAGE_ID)
    assert result.command_run_id == backend.executed[0].run_id


def test_tool_records_an_autonomous_sandboxed_run(tmp_path):
    result = _run_tool(tmp_path, FakeSandbox(), approve=lambda p: False, policy=ExecutionPolicy.AUTONOMOUS)
    # Granted without a prompt: the user's callback is not consulted.
    assert result.command_status == "passed"
    assert RUN_ID.fullmatch(result.command_run_id)


def test_tool_records_a_host_run(tmp_path):
    ctx_result = _run_tool(tmp_path, HostBackend(), approve=lambda p: True)
    # pytest may be missing on PATH in some environments; either way the backend is named.
    assert ctx_result.command_backend == "host"
    if ctx_result.command_status in {"passed", "nonzero_exit"}:
        assert ctx_result.command_isolation == "none"
        assert RUN_ID.fullmatch(ctx_result.command_run_id)


def test_tool_records_a_denial_with_its_backend_but_no_run(tmp_path):
    backend = FakeSandbox()
    result = _run_tool(tmp_path, backend, approve=lambda p: False)
    assert result.command_status == "approval_denied"
    assert (result.command_backend, result.command_isolation, result.command_image_id) == ("docker", "container", IMAGE_ID)
    assert result.command_run_id is None
    assert backend.executed == []


def test_tool_records_an_unavailable_sandbox_as_selected_not_run(tmp_path):
    result = _run_tool(tmp_path, FakeSandbox(unavailable=True))
    assert result.command_status == "sandbox_unavailable"
    assert (result.command_backend, result.command_isolation, result.command_run_id) == ("docker", None, None)


def test_tool_keeps_the_run_id_of_an_approved_command_that_failed_to_start(tmp_path):
    backend = FakeSandbox(start_fails=True)
    result = _run_tool(tmp_path, backend)
    assert result.command_status == "start_failed"
    # The logs and the container label carry this ID.
    assert result.command_run_id == backend.executed[0].run_id


# --- The CLI stores it in the session and shows it --------------------------------


class CommandOnceProvider:
    def __init__(self):
        self.calls = 0

    async def generate(self, payload):
        from forge.providers.models import ProviderResponse, ToolCall

        self.calls += 1
        if self.calls == 1:
            return ProviderResponse(
                model=payload.model, content="", done=True,
                tool_calls=[ToolCall(name="run_command", arguments={"argv": ["python", "-c", "print('secret-output')"]})],
            )
        return ProviderResponse(model=payload.model, content="Done.", done=True)


def _agent(tmp_path, monkeypatch, args, answer):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: CommandOnceProvider())
    result = cli.invoke(app, ["-p", "Run the check", "--agent", *args], input=answer)
    assert result.exit_code == 0, result.stdout
    [summary] = SessionStore(tmp_path).list()
    session = SessionStore(tmp_path).get(summary.id)
    records = [o.payload for o in session.outcomes if o.kind == "agent_tool" and o.payload.get("name") == "run_command"]
    return summary.id, records


def test_session_records_a_host_command(tmp_path, monkeypatch):
    session_id, [record] = _agent(tmp_path, monkeypatch, [], "y\n")
    assert record["status"] == "passed"
    assert (record["backend"], record["isolation"], record["image_id"]) == ("host", "none", None)
    assert RUN_ID.fullmatch(record["run_id"])
    # Arguments and output never go into the record.
    assert set(record) == {
        "name", "ok", "status", "backend", "isolation", "image_id", "run_id",
        "changed_path_count", "outside_link_count",
    }
    # The command only printed; Forge's own .forge directory is not walked.
    assert (record["changed_path_count"], record["outside_link_count"]) == (0, 0)
    assert "secret-output" not in repr(record)

    shown = cli.invoke(app, ["sessions", "show", session_id, "--workspace", str(tmp_path)])
    assert (
        f"passed: host (not sandboxed), run {record['run_id']}, 0 workspace file(s) changed"
        in shown.stdout.replace("\n", "")
    )


def test_session_records_a_sandboxed_command(tmp_path, monkeypatch):
    backend = FakeSandbox()
    monkeypatch.setattr("forge.cli.create_backend", lambda config: backend)
    session_id, [record] = _agent(tmp_path, monkeypatch, ["--sandbox", "docker"], "y\n")
    assert (record["status"], record["backend"], record["isolation"], record["image_id"]) == ("passed", "docker", "container", IMAGE_ID)
    assert record["run_id"] == backend.executed[0].run_id

    shown = cli.invoke(app, ["sessions", "show", session_id, "--workspace", str(tmp_path)])
    assert f"passed: docker (container, image {IMAGE_ID}), run {record['run_id']}" in shown.stdout.replace("\n", "")


def test_session_records_a_denied_command_without_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.cli.create_backend", lambda config: FakeSandbox())
    _, [record] = _agent(tmp_path, monkeypatch, ["--sandbox", "docker"], "n\n")
    assert (record["status"], record["backend"], record["isolation"], record["run_id"]) == ("approval_denied", "docker", "container", None)


def test_other_tools_keep_their_record(tmp_path):
    from forge.agent.service import AgentToolOutcome
    from forge.cli import _tool_outcome_record

    assert _tool_outcome_record(AgentToolOutcome(name="read_file", ok=True, result="x")) == {"name": "read_file", "ok": True}


@pytest.mark.parametrize(
    ("record", "shown"),
    [
        ({"name": "run_command", "ok": True}, "ok: backend not recorded"),  # a session from before M6.3
        ({"name": "run_command", "ok": False, "status": "sandbox_unavailable", "backend": "docker", "isolation": None}, "sandbox_unavailable: docker selected"),
        ({"name": "run_command", "ok": False, "status": "nonzero_exit", "backend": "host", "isolation": "none", "run_id": "ab" * 16}, f"nonzero_exit: host (not sandboxed), run {'ab' * 16}"),
    ],
)
def test_session_display_covers_old_and_refused_records(record, shown):
    assert _describe_command_record(record) == shown
