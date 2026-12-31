"""M6.3: the sandbox removes containers a dead Forge process left behind.

Design: docs/M6_EXECUTION_ISOLATION_DESIGN.md §4.7 item 6. Every sandbox
container is labelled with this installation's owner ID (kept in
~/.forge/sandbox-owner). The first preflight of a Docker backend removes
this installation's sandbox containers that are older than any run can
last, by the daemon's clock, and not running in this process. Another
owner's containers and unlabelled ones are never removed.
"""

import asyncio
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge.cli import _report_reclaim, app
from forge.execution import docker_sandbox
from forge.execution.docker_sandbox import (
    OWNER_LABEL,
    RECLAIM_MIN_AGE_SECONDS,
    DockerSandboxBackend,
    ReclaimReport,
    installation_owner,
)

IMAGE_ID = "sha256:" + "a" * 64
NOW = "2026-12-31T12:00:00.123456789Z"
OLD = "2026-12-31T11:00:00.000000001Z"  # an hour before NOW
RECENT = "2026-12-31T11:59:00Z"  # a minute before NOW
requires_sandbox = pytest.mark.skipif(
    os.environ.get("FORGE_SANDBOX_TEST") != "1",
    reason="set FORGE_SANDBOX_TEST=1 with Docker and the forge-sandbox image to run the acceptance suite",
)


def _name(n: int) -> str:
    return "forge-exec-" + f"{n:032x}"


# --- The installation's owner ID ---------------------------------------------------------


def test_the_owner_id_is_created_once_and_reused(isolated_sandbox_owner):
    first = installation_owner()
    assert isolated_sandbox_owner.read_text(encoding="ascii").strip() == first
    assert len(first) == 32 and int(first, 16) >= 0
    assert installation_owner() == first
    assert DockerSandboxBackend().owner == first


def test_an_owner_file_created_by_another_process_wins(isolated_sandbox_owner, monkeypatch):
    real_open = Path.open

    def raced(self, mode="r", *args, **kwargs):
        if mode == "x":
            # Another process wrote it between our read and our create.
            self.write_text("b" * 32 + "\n", encoding="ascii")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", raced)
    assert installation_owner() == "b" * 32


def test_an_unexpected_owner_file_is_left_alone_and_an_ephemeral_id_is_used(isolated_sandbox_owner, caplog):
    isolated_sandbox_owner.write_text("not an id", encoding="ascii")
    owner = installation_owner()
    assert len(owner) == 32
    assert isolated_sandbox_owner.read_text(encoding="ascii") == "not an id"
    assert installation_owner() != owner
    assert "sandbox_owner_ephemeral" in caplog.text


def test_an_unwritable_owner_location_uses_an_ephemeral_id(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="ascii")
    monkeypatch.setattr(docker_sandbox, "default_owner_path", lambda: blocker / "sandbox-owner")
    assert len(installation_owner()) == 32


def test_every_container_carries_the_owner_label(tmp_path):
    (tmp_path / ".git").mkdir()
    arguments = docker_sandbox.docker_create_arguments(
        name=_name(1), run_id=f"{1:032x}", image_id=IMAGE_ID, workspace_root=tmp_path, working_directory=tmp_path,
        argv=("python",), timeout_seconds=5.0, limits=docker_sandbox.ResourceLimits(), masks=[],
        empty_file=tmp_path / "e", user="1000:1000", owner="c" * 32,
    )
    assert arguments[arguments.index(f"{OWNER_LABEL}={'c' * 32}") - 1] == "--label"


# --- The sweep, with a fake docker CLI ---------------------------------------------------


class FakeDocker:
    def __init__(self, owner: str, containers: dict[str, tuple[str, str]], **failures):
        # name -> (owner label, created)
        self.owner, self.containers, self.failures = owner, containers, failures
        self.removed: list[str] = []
        self.calls: list[tuple[str, ...]] = []

    async def __call__(self, docker, *arguments):
        self.calls.append(arguments)
        command = arguments[0]
        if command in self.failures:
            return self.failures[command]
        if command == "ps":
            lines = [f"{name}|{owner}" for name, (owner, _) in self.containers.items()]
            return 0, "\n".join(lines) + "\n", ""
        if command == "info":
            return 0, NOW + "\n", ""
        if command == "inspect":
            names = arguments[3:]
            lines = [f"/{n}|{self.containers[n][1]}|{self.containers[n][0]}" for n in names if n in self.containers]
            return (0 if len(lines) == len(names) else 1), "\n".join(lines), ""
        if command == "rm":
            name = arguments[-1]
            if "rm-fails" in self.failures and name == self.failures["rm-fails"]:
                return 1, "", "permission denied"
            self.removed.append(name)
            self.containers.pop(name, None)
            return 0, "", ""
        if command == "image":
            return 0, f"{IMAGE_ID}|linux|1\n", ""
        raise AssertionError(arguments)


def _sweep(monkeypatch, containers, **failures):
    backend = DockerSandboxBackend()
    fake = FakeDocker(backend.owner, containers, **failures)
    monkeypatch.setattr(docker_sandbox, "_call", fake)
    return backend, fake, asyncio.run(backend.reclaim("docker"))


def test_only_this_installations_old_containers_are_removed(monkeypatch, isolated_sandbox_owner):
    owner = installation_owner()
    backend, fake, report = _sweep(monkeypatch, {
        _name(1): (owner, OLD),              # left over: removed
        _name(2): (owner, RECENT),           # may be another live Forge process's run
        _name(3): ("d" * 32, OLD),           # another installation (another user)
        _name(4): ("", OLD),                 # made before owner labels existed
        "someone-else": (owner, OLD),        # labelled like ours but not named like a run
    })
    assert fake.removed == [_name(1)]
    assert (report.removed, report.recent, report.unowned, report.errors) == ([_name(1)], 1, 1, [])


def test_a_run_in_progress_in_this_process_is_never_removed(monkeypatch):
    owner = installation_owner()
    docker_sandbox._LIVE_CONTAINERS.add(_name(5))
    try:
        _, fake, report = _sweep(monkeypatch, {_name(5): (owner, OLD)})
    finally:
        docker_sandbox._LIVE_CONTAINERS.discard(_name(5))
    assert fake.removed == [] and report.removed == []


def test_age_is_measured_by_the_daemon_clock_not_the_host_clock(monkeypatch):
    owner = installation_owner()
    # The host clock is far ahead; the daemon says the container is a minute old.
    monkeypatch.setattr(time, "time", lambda: 4_000_000_000.0)
    _, fake, report = _sweep(monkeypatch, {_name(1): (owner, RECENT)})
    assert fake.removed == [] and report.recent == 1


def test_the_age_threshold_outlasts_any_run():
    assert RECLAIM_MIN_AGE_SECONDS >= 300 + docker_sandbox.WATCHDOG_MARGIN_SECONDS + 60


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ({"ps": (1, "", "daemon down")}, "docker ps: exit 1"),
        ({"info": (1, "", "daemon down")}, "daemon time could not be read"),
        ({"info": (0, "yesterday", "")}, "daemon time could not be read"),
    ],
)
def test_a_failed_listing_removes_nothing_and_is_reported(monkeypatch, failure, message):
    owner = installation_owner()
    _, fake, report = _sweep(monkeypatch, {_name(1): (owner, OLD)}, **failure)
    assert fake.removed == []
    assert any(message in error for error in report.errors)


def test_a_failed_removal_is_reported_and_the_rest_go_ahead(monkeypatch):
    owner = installation_owner()
    _, fake, report = _sweep(
        monkeypatch, {_name(1): (owner, OLD), _name(2): (owner, OLD)}, **{"rm-fails": _name(1)}
    )
    assert fake.removed == [_name(2)]
    assert report.removed == [_name(2)]
    assert report.errors == [f"docker rm {_name(1)}: exit 1"]


def test_a_container_gone_before_inspection_is_skipped(monkeypatch):
    owner = installation_owner()
    backend = DockerSandboxBackend()
    containers = {_name(1): (owner, OLD), _name(2): (owner, OLD)}
    fake = FakeDocker(owner, containers)
    real = fake.__call__

    async def vanishing(docker, *arguments):
        if arguments[0] == "inspect":
            containers.pop(_name(1), None)
        return await real(docker, *arguments)

    monkeypatch.setattr(docker_sandbox, "_call", vanishing)
    report = asyncio.run(backend.reclaim("docker"))
    assert report.removed == [_name(2)]


def test_an_unexpected_error_never_stops_the_sweep_caller(monkeypatch):
    async def broken(docker, *arguments):
        raise RuntimeError("boom")

    monkeypatch.setattr(docker_sandbox, "_call", broken)
    report = asyncio.run(DockerSandboxBackend().reclaim("docker"))
    assert report.errors == ["sweep: RuntimeError"]


def test_the_sweep_runs_once_on_the_first_preflight(monkeypatch, tmp_path):
    owner = installation_owner()
    backend = DockerSandboxBackend()
    fake = FakeDocker(owner, {_name(1): (owner, OLD)})
    monkeypatch.setattr(docker_sandbox, "_call", fake)
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))
    asyncio.run(backend.preflight(tmp_path))
    asyncio.run(backend.preflight(tmp_path))
    assert [call[0] for call in fake.calls].count("ps") == 1
    assert backend.last_reclaim.removed == [_name(1)]


def test_a_failing_sweep_does_not_refuse_the_run(monkeypatch, tmp_path):
    backend = DockerSandboxBackend()
    monkeypatch.setattr(docker_sandbox, "_call", FakeDocker(backend.owner, {}, ps=(1, "", "boom")))
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))
    capabilities = asyncio.run(backend.preflight(tmp_path))
    assert capabilities.image_id == IMAGE_ID
    assert backend.last_reclaim.errors == ["docker ps: exit 1"]


def test_an_unavailable_image_refuses_before_any_sweep(monkeypatch, tmp_path):
    backend = DockerSandboxBackend()
    fake = FakeDocker(backend.owner, {}, image=(1, "", "Error: No such image: forge-sandbox:latest"))
    monkeypatch.setattr(docker_sandbox, "_call", fake)
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))
    with pytest.raises(docker_sandbox.SandboxUnavailableError):
        asyncio.run(backend.preflight(tmp_path))
    assert backend.last_reclaim is None
    assert [call[0] for call in fake.calls] == ["image"]


# --- The CLI says what happened -----------------------------------------------------------


class _Backend:
    def __init__(self, report):
        self.last_reclaim = report


def test_the_cli_reports_removed_failed_and_unowned_containers(capsys):
    _report_reclaim(_Backend(ReclaimReport(removed=[_name(1)], unowned=2, errors=["docker rm x: exit 1"])))
    shown = " ".join(capsys.readouterr().out.split())
    assert "Removed 1 sandbox container(s) left by an earlier Forge run." in shown
    assert "could not be checked or removed: docker rm x: exit 1" in shown
    assert "2 sandbox container(s) without an owner label were left alone" in shown


def test_the_cli_says_nothing_for_a_clean_sweep_or_the_host_backend(capsys):
    _report_reclaim(_Backend(ReclaimReport()))
    _report_reclaim(object())
    assert capsys.readouterr().out == ""


def test_forge_run_reports_the_sweep(monkeypatch, tmp_path):
    from forge.execution.commands import HostBackend

    class SweptHost(HostBackend):
        last_reclaim = ReclaimReport(removed=[_name(9)])

    monkeypatch.setattr("forge.cli.create_backend", lambda config: SweptHost())
    shown = CliRunner().invoke(app, ["run", "--workspace", str(tmp_path), "--", "python", "-c", "pass"], input="y\n")
    assert "Removed 1 sandbox container(s)" in shown.stdout


# --- Real containers ----------------------------------------------------------------------


def _forge_containers() -> dict[str, str]:
    listed = subprocess.run(
        ["docker", "ps", "-a", "--filter", "label=forge.exec=1", "--format", '{{.Names}}|{{.Label "' + OWNER_LABEL + '"}}'],
        capture_output=True, text=True, timeout=30, check=True,
    )
    return dict(line.split("|", 1) for line in listed.stdout.split())


def _create(name: str, owner: str | None) -> None:
    labels = ["--label", "forge.exec=1"] + (["--label", f"{OWNER_LABEL}={owner}"] if owner else [])
    subprocess.run(
        ["docker", "create", "--name", name, *labels, "--network=none", "--entrypoint", "true", "forge-sandbox:latest"],
        capture_output=True, check=True, timeout=60,
    )


@requires_sandbox
def test_the_real_sweep_removes_only_this_installations_leftovers(monkeypatch, tmp_path):
    monkeypatch.setattr(docker_sandbox, "RECLAIM_MIN_AGE_SECONDS", 0)
    owner = installation_owner()
    ours, live, theirs, unowned = _name(0xA1), _name(0xA2), _name(0xA3), _name(0xA4)
    try:
        _create(ours, owner)
        _create(live, owner)
        _create(theirs, "e" * 32)
        _create(unowned, None)
        docker_sandbox._LIVE_CONTAINERS.add(live)
        backend = DockerSandboxBackend()
        report = asyncio.run(backend.reclaim(backend._docker(tmp_path)))
        remaining = _forge_containers()
        assert report.removed == [ours]
        assert ours not in remaining
        assert {live, theirs, unowned} <= remaining.keys()
        assert report.unowned >= 1
    finally:
        docker_sandbox._LIVE_CONTAINERS.discard(live)
        subprocess.run(["docker", "rm", "-f", ours, live, theirs, unowned], capture_output=True, timeout=60)


@requires_sandbox
def test_t_pr_05_a_container_left_by_a_killed_forge_is_removed_by_the_next_use(monkeypatch, tmp_path, isolated_sandbox_owner):
    # A separate Forge process starts a long sandboxed command and is killed.
    workspace = tmp_path / "ws"
    workspace.mkdir()
    marker = tmp_path / "started"
    script = textwrap.dedent(f"""
        import asyncio, pathlib
        from forge.execution import docker_sandbox
        from forge.execution.commands import CommandRunner
        docker_sandbox.default_owner_path = lambda: pathlib.Path({str(isolated_sandbox_owner)!r})
        backend = docker_sandbox.DockerSandboxBackend()
        backend._client_started = lambda pid: pathlib.Path({str(marker)!r}).write_text("x")
        runner = CommandRunner(pathlib.Path({str(workspace)!r}), backend=backend)
        asyncio.run(runner.run(["python", "-c", "import time; time.sleep(120)"], approve=lambda p: True,
                               timeout_seconds=120))
    """)
    owner = installation_owner()
    process = subprocess.Popen([sys.executable, "-c", script])
    try:
        deadline = time.monotonic() + 60
        while not marker.exists():
            assert process.poll() is None, "the Forge process ended before the command started"
            assert time.monotonic() < deadline, "the sandboxed command did not start"
            time.sleep(0.2)
        orphans = [name for name, label in _forge_containers().items() if label == owner]
        assert len(orphans) == 1
        process.kill()
        process.wait(timeout=30)
        # Killed without cleanup: the container is still there.
        assert orphans[0] in _forge_containers()

        monkeypatch.setattr(docker_sandbox, "RECLAIM_MIN_AGE_SECONDS", 0)
        backend = DockerSandboxBackend()
        asyncio.run(backend.preflight(workspace))
        assert backend.last_reclaim.removed == orphans
        assert orphans[0] not in _forge_containers()
    finally:
        if process.poll() is None:
            process.kill()
        for name, label in _forge_containers().items():
            if label == owner:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)
