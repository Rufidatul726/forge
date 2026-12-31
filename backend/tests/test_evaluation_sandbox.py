"""M6.3: model-written code in evaluations runs in the sandbox, or not at all.

Design: docs/M6_EXECUTION_ISOLATION_DESIGN.md §7 (closes A-3).
- EP-6: the agent's own commands in a live run go to the selected command
  backend. `forge evaluate-coding --live --verify-container` selects the
  Docker sandbox unless `--sandbox host` is given. A sandbox is checked
  before any provider call; an unavailable one stops the run.
- EP-8: hidden checks run on the host only for snapshots the caller vouches
  for (the dataset's reference solutions); model-written snapshots go to
  the container verifier.
"""

import asyncio
import os
import re
from pathlib import PurePosixPath

import pytest
from typer.testing import CliRunner

from forge.agent import behavioural
from forge.agent.coding_benchmark import (
    LiveRunStore,
    isolated_coding_fixture,
    load_coding_dataset,
    run_live_coding_benchmark,
    run_reference_coding_benchmark,
)
from forge.cli import app
from forge.execution import CommandRunner
from forge.execution.commands import HostBackend
from forge.execution.docker_sandbox import DockerSandboxBackend
from forge.execution.models import BackendCapabilities, IsolationLevel, ResourceLimits, SandboxUnavailableError
from forge.providers.models import GenerationResult

IMAGE_ID = "sha256:" + "f" * 64
CLARIFY = ('{"task_summary":"Ask","missing_information":["target"],"decision":"clarify",'
           '"clarification_question":"Which target should change?","requirements":[],"acceptance_criteria":[],'
           '"repository_findings":[],"steps":[],"risks":[],"assumptions":[],"uncertainties":[]}')
requires_sandbox = pytest.mark.skipif(
    os.environ.get("FORGE_SANDBOX_TEST") != "1",
    reason="set FORGE_SANDBOX_TEST=1 with Docker and the forge-sandbox image to run the acceptance suite",
)
cli = CliRunner()


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    from forge.config import ForgeSettings

    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.setattr("forge.agent.service.get_settings", lambda: ForgeSettings(_env_file=None, agent_research_max_calls=0))


class Clarifier:
    def __init__(self):
        self.calls = 0

    async def generate(self, request):
        self.calls += 1
        return GenerationResult(model=request.model, content=CLARIFY)


class FakeSandbox:
    name = "docker"

    def __init__(self, unavailable=False):
        self.unavailable = unavailable
        self.preflights = 0

    def locate(self, name, workspace_root):
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        self.preflights += 1
        if self.unavailable:
            raise SandboxUnavailableError("Sandbox refused: the Docker daemon is not running")
        return BackendCapabilities("docker", IsolationLevel.CONTAINER, "none", True, True,
                                   image="forge-sandbox:latest", image_id=IMAGE_ID, limits=ResourceLimits())

    async def execute(self, proposal, *, max_output_bytes):
        raise AssertionError("not reached in a planning-only run")


def _live(provider, path, **kwargs):
    return asyncio.run(run_live_coding_benchmark(
        provider, provider_name="test", model="test", configuration_id="test",
        task_ids={"ambiguous_requirement"}, checkpoint_path=path, **kwargs,
    ))


@pytest.fixture
def agent_runners(monkeypatch):
    """The command runner each live task's agent was given."""
    from forge.agent import service

    seen = []
    original = service.AgentService.__init__

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("command_runner"))
        original(self, *args, **kwargs)

    monkeypatch.setattr(service.AgentService, "__init__", spy)
    return seen


# --- EP-6: the agent's commands go to the selected backend -----------------------------


def test_the_agents_commands_run_on_the_selected_sandbox_and_the_report_says_so(tmp_path, agent_runners):
    backend = FakeSandbox()
    report = _live(Clarifier(), tmp_path / "run.json", command_backend=backend)
    [runner] = agent_runners
    assert isinstance(runner, CommandRunner) and runner.backend is backend
    assert report["command_execution"] == {"backend": "docker", "isolation": "container", "image_id": IMAGE_ID,
                                           "network": "none"}
    configuration = LiveRunStore.load(tmp_path / "run.json").state["configuration"]
    assert (configuration["command_backend"], configuration["command_image_id"]) == ("docker", IMAGE_ID)


def test_an_unavailable_sandbox_stops_the_run_before_any_provider_call(tmp_path, agent_runners):
    provider = Clarifier()
    with pytest.raises(SandboxUnavailableError):
        _live(provider, tmp_path / "run.json", command_backend=FakeSandbox(unavailable=True))
    assert provider.calls == 0
    assert agent_runners == []
    assert not (tmp_path / "run.json").exists()


def test_the_host_default_is_reported_and_keeps_old_checkpoints_resumable(tmp_path, agent_runners):
    report = _live(Clarifier(), tmp_path / "run.json")
    assert agent_runners == [None]  # AgentService builds its default host runner
    assert report["command_execution"]["backend"] == "host"
    assert report["command_execution"]["isolation"] == "none"
    configuration = LiveRunStore.load(tmp_path / "run.json").state["configuration"]
    assert "command_backend" not in configuration and "command_image_id" not in configuration

    explicit = _live(Clarifier(), tmp_path / "explicit.json", command_backend=HostBackend())
    assert explicit["command_execution"]["backend"] == "host"
    assert "command_backend" not in LiveRunStore.load(tmp_path / "explicit.json").state["configuration"]


def test_resuming_on_another_backend_is_refused(tmp_path):
    path = tmp_path / "run.json"
    provider = Clarifier()

    class Interrupting(Clarifier):
        async def generate(self, request):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_live_coding_benchmark(
            Interrupting(), provider_name="test", model="test", configuration_id="test",
            task_ids={"ambiguous_requirement", "small_feature"}, checkpoint_path=path,
        ))
    # Started on the host; the sandbox would make the results incomparable.
    with pytest.raises(ValueError, match="command_backend"):
        asyncio.run(run_live_coding_benchmark(
            provider, provider_name="test", model="test", configuration_id="test",
            task_ids={"ambiguous_requirement", "small_feature"}, checkpoint_path=path, resume=True,
            command_backend=FakeSandbox(),
        ))
    assert provider.calls == 0


# --- The CLI's choice ---------------------------------------------------------------------


@pytest.fixture
def captured_live(monkeypatch):
    captured = {}

    async def fake_live(provider, **kwargs):
        captured.update(kwargs)
        if isinstance(kwargs["command_backend"], FakeSandbox) and kwargs["command_backend"].unavailable:
            raise SandboxUnavailableError("Sandbox refused: the Docker daemon is not running")
        return {"run_status": "completed"}

    async def model_name(*args):
        return "test"

    monkeypatch.setattr("forge.agent.coding_benchmark.run_live_coding_benchmark", fake_live)
    monkeypatch.setattr("forge.cli.get_provider", lambda *args, **kwargs: object())
    monkeypatch.setattr("forge.cli._resolve_cli_model_name", model_name)
    monkeypatch.setattr("forge.agent.coding_benchmark.render_coding_report", lambda report: "report")
    return captured


@pytest.mark.parametrize(
    ("args", "backend"),
    [
        (["--verify-container"], "docker"),
        (["--verify-container", "--sandbox", "host"], "host"),
        ([], "host"),
        (["--sandbox", "docker"], "docker"),
    ],
)
def test_the_cli_selects_the_sandbox_with_verify_container_unless_host_is_chosen(
    captured_live, tmp_path, monkeypatch, args, backend
):
    monkeypatch.chdir(tmp_path)
    shown = cli.invoke(app, ["evaluate-coding", "--live", *args])
    assert shown.exit_code == 0, shown.stdout
    chosen = captured_live["command_backend"]
    assert chosen.name == backend
    assert isinstance(chosen, DockerSandboxBackend if backend == "docker" else HostBackend)
    if backend == "host":
        assert "The agent's commands run on the host" in shown.stdout
    else:
        assert "run in the Docker sandbox" in shown.stdout


def test_the_cli_refuses_an_unavailable_sandbox_without_falling_back(captured_live, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.create_backend", lambda config: FakeSandbox(unavailable=True))
    shown = cli.invoke(app, ["evaluate-coding", "--live", "--verify-container"])
    assert shown.exit_code == 1
    text = " ".join(shown.stdout.split())
    assert "daemon is not running" in text
    assert "does not fall back to the host" in text


def test_sandbox_needs_a_live_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shown = cli.invoke(app, ["evaluate-coding", "--sandbox", "docker"])
    assert shown.exit_code == 2
    # CI forces colour, which puts escape codes inside the error box.
    assert "requires --live" in re.sub(r"\x1b\[[0-9;]*m", "", shown.output)


def test_a_resume_refused_for_another_backend_says_how_to_resume(captured_live, tmp_path, monkeypatch):
    async def refused(provider, **kwargs):
        raise ValueError("Incompatible live evaluation checkpoint; changed: command_backend, command_image_id")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.agent.coding_benchmark.run_live_coding_benchmark", refused)
    shown = cli.invoke(app, ["evaluate-coding", "--live", "--verify-container", "--resume", "r1"])
    assert shown.exit_code == 1
    assert "Resume with the --sandbox it started with" in " ".join(shown.stdout.split())


# --- EP-8: no model-written snapshot runs on the host -------------------------------------


def test_local_hidden_checks_refuse_an_unvouched_snapshot_and_start_nothing(monkeypatch):
    def no_process(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(behavioural, "run_contained", no_process)
    checks = [{"id": "c1", "category": "behaviour", "scored": True, "code": "pass"}]
    with pytest.raises(ValueError, match="trusted reference snapshots"):
        behavioural.run_hidden_checks_locally({"greet.py": "import os"}, checks)
    with pytest.raises(ValueError, match="trusted reference snapshots"):
        behavioural.run_hidden_checks_locally({"greet.py": "import os"}, checks, trusted_reference="yes")


def test_the_reference_suite_still_scores_hidden_checks_locally():
    report = run_reference_coding_benchmark("m5-coding-3")
    assert report["behaviour_runner"] == "local_interpreter"
    assert report["task_success_rate"]["numerator"] == report["task_success_rate"]["denominator"]


# --- Real sandbox: the evaluation fixtures run in the sandbox image -----------------------


@requires_sandbox
@pytest.mark.parametrize("version", ["m5-coding-2", "m5-coding-3"])
def test_every_fixture_check_passes_in_the_sandbox_with_its_reference_solution(version):
    """The sandbox image can run what live agents run: the dataset's own checks."""
    dataset = load_coding_dataset(version)
    backend = DockerSandboxBackend()
    for case in dataset["cases"]:
        with isolated_coding_fixture(case["id"], version) as fixture:
            for path, content in case["reference_candidate"]["changes"].items():
                target = fixture.root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content.encode("utf-8"))
            for path in case["reference_candidate"].get("deleted_paths", []):
                (fixture.root / path).unlink()
            runner = CommandRunner(fixture.root, backend=backend)
            for argv in (*case["acceptance_commands"], *case["regression_commands"]):
                command = ["python" if item == "{python}" else item for item in argv]
                result = asyncio.run(runner.run(command, approve=lambda p: True, timeout_seconds=60))
                assert result.backend == "docker"
                assert result.exit_code == 0, (case["id"], command, result.stdout[-2000:], result.stderr[-2000:])


@requires_sandbox
def test_a_model_written_command_in_a_fixture_cannot_reach_the_host(tmp_path):
    """EP-6's threat: code in the fixture reading host files or the network."""
    canary = tmp_path / "host-canary.txt"
    canary.write_text("FORGE-HOST-CANARY", encoding="utf-8")
    with isolated_coding_fixture("bug_fix") as fixture:
        (fixture.root / "probe.py").write_text(
            "import pathlib, socket, sys\n"
            f"target = {canary.as_posix()!r}\n"
            "try: print(pathlib.Path(target).read_text())\n"
            "except OSError as e: print('read', type(e).__name__)\n"
            "try: socket.create_connection(('1.1.1.1', 53), timeout=3); print('net ok')\n"
            "except OSError as e: print('net', type(e).__name__)\n",
            encoding="utf-8",
        )
        result = asyncio.run(CommandRunner(fixture.root, backend=DockerSandboxBackend()).run(
            ["python", "probe.py"], approve=lambda p: True, timeout_seconds=60,
        ))
    assert result.exit_code == 0, result.stderr
    assert "FORGE-HOST-CANARY" not in result.stdout
    assert "read FileNotFoundError" in result.stdout
    assert "net ok" not in result.stdout
