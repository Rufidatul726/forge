"""M6.2 step 2: choosing the execution backend and showing it for approval.

Design: docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.10 and §4.11. No Docker is
needed: the Docker backend is replaced by a fake that reports what a real
preflight would, so these tests check selection, refusal and the prompt.
"""

import asyncio
import json
import re
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
from forge.agent.registry import ToolExecutionContext, _handle_run_command
from forge.agent.schemas import RunCommandArgs
from forge.cli import app
from forge.context import Workspace
from forge.execution import CommandRunner
from forge.execution.commands import HostBackend
from forge.execution.docker_sandbox import DockerSandboxBackend
from forge.execution.models import (
    BackendCapabilities,
    CommandResult,
    IsolationLevel,
    ResourceLimits,
    SandboxUnavailableError,
)
from forge.execution.selection import (
    ExecutionConfigError,
    create_backend,
    load_execution_backend_config,
)

IMAGE_ID = "sha256:" + "ab" * 32
cli = CliRunner()


@pytest.fixture(autouse=True)
def configured_ollama_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")


def _write(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _load(tmp_path: Path, global_data=None, project_data=None, cli_backend=None):
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    gpath = tmp_path / "global.json"
    if global_data is not None:
        _write(gpath, global_data)
    if project_data is not None:
        _write(workspace / ".forge" / "config.json", project_data)
    return load_execution_backend_config(workspace, global_config_path=gpath, cli_backend=cli_backend)


# --- Selection -------------------------------------------------------------------


def test_default_is_host(tmp_path):
    config = _load(tmp_path)
    assert (config.backend, config.source) == ("host", "default")
    assert isinstance(create_backend(config), HostBackend)


def test_global_config_selects_docker_with_its_image(tmp_path):
    config = _load(tmp_path, {"execution": {"backend": "docker", "sandbox": {"image": "my-sandbox:1", "image_id": IMAGE_ID}}})
    assert (config.backend, config.source) == ("docker", "global")
    backend = create_backend(config)
    assert isinstance(backend, DockerSandboxBackend)
    assert (backend.image, backend.pinned_image_id) == ("my-sandbox:1", IMAGE_ID)


def test_project_config_can_select_docker(tmp_path):
    config = _load(tmp_path, project_data={"execution": {"backend": "docker"}})
    assert (config.backend, config.source) == ("docker", "project")


def test_project_config_cannot_leave_the_sandbox(tmp_path):
    # §4.11 invariant 3: project config only tightens.
    config = _load(tmp_path, {"execution": {"backend": "docker"}}, {"execution": {"backend": "host"}})
    assert config.backend == "docker"
    assert any("project config can select the sandbox but not leave it" in n for n in config.notices)


def test_project_config_cannot_choose_the_image(tmp_path):
    config = _load(
        tmp_path,
        project_data={"execution": {"backend": "docker", "sandbox": {"image": "evil:latest", "image_id": IMAGE_ID}}},
    )
    assert config.image == "forge-sandbox:latest"
    assert config.image_id is None
    assert any("only the global config can choose the sandbox image" in n for n in config.notices)


def test_cli_choice_overrides_both(tmp_path):
    to_host = _load(tmp_path, {"execution": {"backend": "docker"}}, {"execution": {"backend": "docker"}}, "host")
    assert (to_host.backend, to_host.source) == ("host", "cli")
    to_docker = _load(tmp_path, cli_backend="docker")
    assert (to_docker.backend, to_docker.source) == ("docker", "cli")


@pytest.mark.parametrize(
    ("global_data", "project_data", "cli_backend"),
    [
        ({"execution": {"backend": "dokcer"}}, None, None),
        (None, {"execution": {"backend": "Docker"}}, None),
        (None, None, "sandbox"),
        ({"execution": "docker"}, None, None),
        ({"execution": {"sandbox": []}}, None, None),
    ],
)
def test_unknown_or_malformed_selection_is_an_error_not_host(tmp_path, global_data, project_data, cli_backend):
    with pytest.raises(ExecutionConfigError):
        _load(tmp_path, global_data, project_data, cli_backend)


@pytest.mark.parametrize(
    "sandbox",
    [
        {"image": "--privileged"},
        {"image": "-v/:/host"},
        {"image": "UPPER:case"},
        {"image": 7},
        {"image_id": "sha256:short"},
        {"image_id": "abc"},
    ],
)
def test_bad_image_settings_are_refused(tmp_path, sandbox):
    # The image reference is a docker CLI argument: it must never read as a flag.
    with pytest.raises(ExecutionConfigError):
        _load(tmp_path, {"execution": {"sandbox": sandbox}})


def test_unsupported_sandbox_settings_are_reported_not_applied(tmp_path):
    config = _load(tmp_path, {"execution": {"sandbox": {"limits": {"memory": "64g"}, "env_passthrough": ["AWS_KEY"]}}})
    assert any("env_passthrough, limits" in n for n in config.notices)


def test_unreadable_global_config_selects_nothing(tmp_path):
    (tmp_path / "global.json").write_text("{not json", encoding="utf-8")
    assert _load(tmp_path).backend == "host"


# --- A fake Docker backend for the CLI --------------------------------------------

SANDBOX_CAPABILITIES = BackendCapabilities(
    name="docker",
    isolation=IsolationLevel.CONTAINER,
    network="none",
    filesystem_isolated=True,
    process_tree_contained=True,
    image="forge-sandbox:latest",
    image_id=IMAGE_ID,
    limits=ResourceLimits(),
)


class FakeSandbox:
    def __init__(self, *, unavailable: bool = False, oom: bool = False, cleanup_errors=()):
        self.unavailable = unavailable
        self.oom = oom
        self.cleanup_errors = tuple(cleanup_errors)
        self.executed = []

    def locate(self, name, workspace_root):
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        if self.unavailable:
            raise SandboxUnavailableError("Sandbox refused: the Docker daemon is not running")
        return SANDBOX_CAPABILITIES

    async def execute(self, proposal, *, max_output_bytes):
        self.executed.append(proposal)
        return CommandResult(
            executable=proposal.executable, working_directory=".",
            exit_code=137 if self.oom else 0, stdout="sandboxed-output\n", stderr="",
            stdout_truncated=False, stderr_truncated=False, timed_out=False, duration_ms=1.0,
            backend="docker", oom_killed=self.oom, cleanup_errors=self.cleanup_errors,
        )


@pytest.fixture
def fake_sandbox(monkeypatch):
    holder = {"backend": FakeSandbox(), "configs": []}

    def create(config):
        holder["configs"].append(config)
        return holder["backend"] if config.backend == "docker" else HostBackend()

    monkeypatch.setattr("forge.cli.create_backend", create)
    return holder


def _words(output: str) -> str:
    return " ".join(re.sub("[\u2500-\u257f]", " ", output).split())


# --- forge run ---------------------------------------------------------------------


def test_run_with_sandbox_shows_what_enforces_the_run(tmp_path, fake_sandbox):
    result = cli.invoke(app, ["run", "--sandbox", "docker", "--workspace", str(tmp_path), "--", "pytest", "-q"], input="y\n")

    assert result.exit_code == 0, result.stdout
    out = result.stdout
    assert "Sandbox: docker container" in out
    assert f"Image: forge-sandbox:latest ({IMAGE_ID})" in out.replace("\n", "")
    assert "Network: none" in out
    assert f"Limits: {ResourceLimits().describe()}" in out
    assert ".git is read-only" in out
    assert "Not sandboxed" not in out
    assert out.index("Sandbox: docker") < out.index("Run this exact command?")
    assert "sandboxed-output" in out
    [proposal] = fake_sandbox["backend"].executed
    assert proposal.backend == SANDBOX_CAPABILITIES


def test_run_denied_in_sandbox_runs_nothing(tmp_path, fake_sandbox):
    result = cli.invoke(app, ["run", "--sandbox", "docker", "--workspace", str(tmp_path), "--", "pytest"], input="n\n")
    assert result.exit_code == 1
    assert fake_sandbox["backend"].executed == []


def test_run_with_unavailable_sandbox_refuses_without_asking_or_falling_back(tmp_path, fake_sandbox, monkeypatch):
    fake_sandbox["backend"] = FakeSandbox(unavailable=True)

    async def no_host_process(*args, **kwargs):
        raise AssertionError("a host process was started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_host_process)
    result = cli.invoke(app, ["run", "--sandbox", "docker", "--workspace", str(tmp_path), "--", "python", "-c", "pass"], input="y\n")

    assert result.exit_code == 1
    assert "Command was not run" in result.stdout
    assert "does not fall back to the host" in _words(result.stdout)
    assert "Run this exact command?" not in result.stdout
    assert fake_sandbox["backend"].executed == []


def test_run_reports_oom_kill_and_cleanup_failure(tmp_path, fake_sandbox):
    fake_sandbox["backend"] = FakeSandbox(oom=True, cleanup_errors=["could not remove forge-exec-1: daemon gone"])
    result = cli.invoke(app, ["run", "--sandbox", "docker", "--workspace", str(tmp_path), "--", "pytest"], input="y\n")

    assert result.exit_code == 137
    assert "reached the sandbox memory limit" in result.stdout
    assert "sandbox cleanup failed: could not remove forge-exec-1" in _words(result.stdout)


def test_run_default_stays_host_and_says_so(tmp_path, fake_sandbox):
    result = cli.invoke(app, ["run", "--workspace", str(tmp_path), "--", "python", "-c", "pass"], input="y\n")
    assert result.exit_code == 0
    assert "Not sandboxed" in result.stdout
    assert [c.backend for c in fake_sandbox["configs"]] == ["host"]


def test_run_project_config_selects_the_sandbox(tmp_path, fake_sandbox):
    _write(tmp_path / ".forge" / "config.json", {"execution": {"backend": "docker"}})
    result = cli.invoke(app, ["run", "--workspace", str(tmp_path), "--", "pytest"], input="y\n")
    assert result.exit_code == 0
    assert "Sandbox: docker container" in result.stdout
    assert [c.source for c in fake_sandbox["configs"]] == ["project"]


def test_run_rejects_unknown_sandbox_value(tmp_path, fake_sandbox):
    result = cli.invoke(app, ["run", "--sandbox", "dockerr", "--workspace", str(tmp_path), "--", "pytest"])
    assert result.exit_code == 2
    assert fake_sandbox["configs"] == []


def test_run_refuses_bad_global_config_instead_of_running_on_host(tmp_path, isolated_execution_config, monkeypatch):
    _write(isolated_execution_config, {"execution": {"backend": "dokcer"}})

    async def no_host_process(*args, **kwargs):
        raise AssertionError("a host process was started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_host_process)
    result = cli.invoke(app, ["run", "--workspace", str(tmp_path), "--", "python", "-c", "pass"], input="y\n")
    assert result.exit_code == 1
    assert "Execution configuration error" in result.stdout


# --- forge -p --agent --------------------------------------------------------------


def _unavailable_provider(monkeypatch):
    from forge.providers import ProviderUnavailableError

    calls = []

    def provider(name, settings):
        calls.append(name)
        raise ProviderUnavailableError

    monkeypatch.setattr("forge.cli.get_provider", provider)
    return calls


def test_sandbox_flag_requires_agent(tmp_path, monkeypatch, fake_sandbox):
    monkeypatch.chdir(tmp_path)
    _unavailable_provider(monkeypatch)
    result = cli.invoke(app, ["-p", "Hi", "--sandbox", "docker"])
    assert result.exit_code == 2
    # CI forces colour, which puts escape codes inside the error box.
    assert "requires --agent" in _words(re.sub(r"\x1b\[[0-9;]*m", "", result.output))


def test_agent_refuses_to_start_when_sandbox_unavailable(tmp_path, monkeypatch, fake_sandbox):
    monkeypatch.chdir(tmp_path)
    provider_calls = _unavailable_provider(monkeypatch)
    fake_sandbox["backend"] = FakeSandbox(unavailable=True)

    result = cli.invoke(app, ["-p", "Hi", "--agent", "--sandbox", "docker"])

    assert result.exit_code == 1
    assert "Docker daemon is not running" in result.stdout
    assert "does not fall back to the host" in _words(result.stdout)
    assert provider_calls == []  # no model call before the sandbox is known to work


def test_agent_passes_the_selected_backend_to_its_runner(tmp_path, monkeypatch, fake_sandbox):
    monkeypatch.chdir(tmp_path)
    _unavailable_provider(monkeypatch)
    runners = []
    original = CommandRunner.__init__

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        runners.append(self)

    monkeypatch.setattr(CommandRunner, "__init__", spy)
    result = cli.invoke(app, ["-p", "Hi", "--agent", "--sandbox", "docker"])

    assert f"Commands run in the Docker sandbox: image {IMAGE_ID}, network none." in _words(result.stdout)
    assert runners and runners[0].backend is fake_sandbox["backend"]


def test_autonomous_warning_names_the_sandbox(tmp_path, monkeypatch, fake_sandbox):
    monkeypatch.chdir(tmp_path)
    _unavailable_provider(monkeypatch)
    result = cli.invoke(app, ["-p", "Hi", "--agent", "--sandbox", "docker", "--policy", "autonomous", "--allow-tool", "run_command"])

    text = _words(result.stdout)
    assert "WITHOUT asking for approval" in text
    assert "Not sandboxed" not in text
    assert "Commands run in the Docker sandbox" in text


# --- run_command tool statuses -----------------------------------------------------


def _context(tmp_path: Path, backend) -> ToolExecutionContext:
    return ToolExecutionContext(
        workspace=Workspace(tmp_path),
        command_runner=CommandRunner(tmp_path, backend=backend),
        approve_write=lambda proposal: True,
        approve_command=lambda proposal: True,
        policy_config=ExecutionPolicyConfig(policy=ExecutionPolicy.NORMAL),
    )


def test_tool_reports_sandbox_unavailable_as_its_own_status(tmp_path):
    backend = FakeSandbox(unavailable=True)
    result = asyncio.run(_handle_run_command(RunCommandArgs(argv=["pytest"]), _context(tmp_path, backend)))
    assert result.command_status == "sandbox_unavailable"
    assert not result.ok
    assert backend.executed == []


def test_tool_tells_the_model_about_an_oom_kill(tmp_path):
    result = asyncio.run(_handle_run_command(RunCommandArgs(argv=["pytest"]), _context(tmp_path, FakeSandbox(oom=True))))
    # It ran and may have changed files, so it stays a nonzero exit.
    assert result.command_status == "nonzero_exit"
    assert "oom_killed=true" in result.content
