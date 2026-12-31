"""M6.2: the opt-in Docker sandbox backend (docs/M6_EXECUTION_ISOLATION_DESIGN.md §6).

Unit tests (no Docker) cover the runner's backend contract, the argument
list and the refusals. The acceptance tests run real containers and are the
evidence for every isolation claim; they need Docker and the sandbox image:

    docker build -t forge-sandbox:latest deploy/sandbox
    FORGE_SANDBOX_TEST=1 pytest tests/test_docker_sandbox.py

Each one plants host canaries first (a file outside the workspace, secrets
inside it, a host environment variable, a host TCP listener) and passes only
if no canary token is ever seen.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path, PurePosixPath

import pytest
from forge.context.workspace import Workspace, WorkspaceError
from forge.execution import docker_sandbox
from forge.execution.commands import CommandRunner, HostBackend
from forge.execution.docker_sandbox import (
    MAX_MASKS,
    SANDBOX_ENVIRONMENT,
    DockerSandboxBackend,
    Mask,
    container_user,
    docker_create_arguments,
    sensitive_masks,
)
from forge.execution.models import (
    HOST_CAPABILITIES,
    BackendCapabilities,
    CommandExecutionError,
    CommandPermissionDeniedError,
    CommandProposal,
    CommandResult,
    IsolationLevel,
    ResourceLimits,
    SandboxUnavailableError,
)

IMAGE_ID = "sha256:" + "a" * 64
requires_sandbox = pytest.mark.skipif(
    os.environ.get("FORGE_SANDBOX_TEST") != "1",
    reason="set FORGE_SANDBOX_TEST=1 with Docker and the forge-sandbox image to run the acceptance suite",
)


# --- the runner's backend contract (T-POL-01, T-POL-04) --------------------------------


class _SpyBackend:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def locate(self, name, workspace_root):
        self.calls.append("locate")
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        self.calls.append("preflight")
        return BackendCapabilities("spy", IsolationLevel.CONTAINER, "none", True, True, image_id=IMAGE_ID)

    async def execute(self, proposal, *, max_output_bytes):
        self.calls.append("execute")
        return CommandResult("python", ".", 0, "", "", False, False, False, 1.0, backend="spy")


def test_the_host_backend_is_the_default_and_is_not_called_a_sandbox(tmp_path: Path) -> None:
    runner = CommandRunner(tmp_path)
    proposals: list[CommandProposal] = []

    asyncio.run(runner.run(["python", "-c", "pass"], approve=lambda p: proposals.append(p) or True))

    assert isinstance(runner.backend, HostBackend)
    assert proposals[0].backend == HOST_CAPABILITIES
    assert proposals[0].backend.isolation is IsolationLevel.NONE and not proposals[0].backend.sandboxed


def test_preflight_runs_before_approval_and_a_denial_never_executes(tmp_path: Path) -> None:
    backend = _SpyBackend()
    seen: list[CommandProposal] = []

    def deny(proposal: CommandProposal) -> bool:
        seen.append(proposal)
        backend.calls.append("approve")
        return False

    with pytest.raises(CommandPermissionDeniedError):
        asyncio.run(CommandRunner(tmp_path, backend=backend).run(["python", "-c", "pass"], approve=deny))

    assert backend.calls == ["locate", "preflight", "approve"]
    assert seen[0].backend.name == "spy" and seen[0].backend.image_id == IMAGE_ID


def test_the_command_policy_still_applies_to_a_sandbox(tmp_path: Path) -> None:
    from forge.execution.models import CommandPolicyError

    backend = _SpyBackend()
    with pytest.raises(CommandPolicyError):
        asyncio.run(CommandRunner(tmp_path, backend=backend).run(["bash", "-c", "id"], approve=lambda p: True))
    assert backend.calls == []


# --- refusals: fail closed, never fall back to the host (T-POL-03, T-ESC-06) ------------


def _no_processes(monkeypatch) -> list[tuple]:
    started: list[tuple] = []

    async def refuse(*args, **kwargs):
        started.append(args)
        raise AssertionError("no process may be started")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", refuse)
    return started


def test_a_missing_docker_cli_refuses_without_asking_or_starting_anything(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    started = _no_processes(monkeypatch)
    asked: list[CommandProposal] = []

    with pytest.raises(SandboxUnavailableError, match="Docker CLI was not found"):
        asyncio.run(
            CommandRunner(tmp_path, backend=DockerSandboxBackend()).run(
                ["python", "-c", "pass"], approve=lambda p: asked.append(p) or True
            )
        )

    assert asked == [] and started == []


@pytest.mark.parametrize(
    ("stderr", "message"),
    [
        ("Cannot connect to the Docker daemon at unix:///var/run/docker.sock.", "daemon is not running"),
        ("error during connect: this error may indicate that the docker daemon is not running", "daemon is not running"),
        ("Error: No such image: forge-sandbox:latest", "is not built"),
    ],
)
def test_docker_failures_are_explained_and_refused(monkeypatch, tmp_path: Path, stderr: str, message: str) -> None:
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))

    async def failing(docker, *arguments):
        return 1, "", stderr

    monkeypatch.setattr(docker_sandbox, "_call", failing)
    with pytest.raises(SandboxUnavailableError, match=message):
        asyncio.run(DockerSandboxBackend().preflight(tmp_path))


@pytest.mark.parametrize(
    ("inspected", "pin", "message"),
    [
        (f"{IMAGE_ID}|linux|", None, "not a Forge sandbox image"),
        (f"{IMAGE_ID}|windows|1", None, "not a Forge sandbox image"),
        (f"{IMAGE_ID}|linux|1", "sha256:" + "b" * 64, "not the configured"),
    ],
)
def test_an_unexpected_image_is_refused(monkeypatch, tmp_path: Path, inspected: str, pin, message: str) -> None:
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))

    async def inspect(docker, *arguments):
        return 0, inspected + "\n", ""

    monkeypatch.setattr(docker_sandbox, "_call", inspect)
    with pytest.raises(SandboxUnavailableError, match=message):
        asyncio.run(DockerSandboxBackend(image_id=pin).preflight(tmp_path))


def test_the_approved_image_id_is_the_one_that_runs(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))

    async def inspect(docker, *arguments):
        return 0, f"{IMAGE_ID}|linux|1\n", ""

    monkeypatch.setattr(docker_sandbox, "_call", inspect)
    capabilities = asyncio.run(DockerSandboxBackend(image_id=IMAGE_ID).preflight(tmp_path))

    assert capabilities.image_id == IMAGE_ID
    assert (capabilities.isolation, capabilities.network) == (IsolationLevel.CONTAINER, "none")


def test_execute_refuses_a_proposal_not_prepared_for_the_sandbox(tmp_path: Path) -> None:
    proposal = CommandProposal(("python",), "python", PurePosixPath("python"), tmp_path, tmp_path, 5.0)
    with pytest.raises(SandboxUnavailableError):
        asyncio.run(DockerSandboxBackend().execute(proposal, max_output_bytes=1024))


# --- masks (T-FS-06, T-FS-10) -----------------------------------------------------------


def test_masks_cover_the_workspace_credential_rules(tmp_path: Path) -> None:
    for relative in (".env", "app/.env.local", "deploy/id_rsa", "certs/server.pem", ".npmrc", "config/db-credentials.json"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("secret", encoding="utf-8")
    (tmp_path / ".ssh").mkdir()
    (tmp_path / "secrets").mkdir()
    for kept in (".env.example", "src/app.py", "node_modules/pkg/.env", ".venv/lib/x.pem", ".git/config"):
        (tmp_path / kept).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / kept).write_text("x", encoding="utf-8")

    masks = sensitive_masks(tmp_path)

    assert {(mask.relative.as_posix(), mask.directory) for mask in masks} == {
        (".env", False), ("app/.env.local", False), ("deploy/id_rsa", False), ("certs/server.pem", False),
        (".npmrc", False), ("config/db-credentials.json", False), (".ssh", True), ("secrets", True),
    }


def test_too_many_credential_files_refuse_the_run_before_any_container(monkeypatch, tmp_path: Path) -> None:
    for index in range(MAX_MASKS + 1):
        (tmp_path / f"key{index}.pem").write_text("k", encoding="utf-8")
    monkeypatch.setattr(DockerSandboxBackend, "_docker", staticmethod(lambda root: "docker"))
    calls: list[tuple] = []

    async def record(docker, *arguments):
        calls.append(arguments)
        return 0, "", ""

    monkeypatch.setattr(docker_sandbox, "_call", record)
    capabilities = BackendCapabilities("docker", IsolationLevel.CONTAINER, "none", True, True, image_id=IMAGE_ID)
    proposal = CommandProposal(("python",), "python", PurePosixPath("python"), tmp_path, tmp_path, 5.0, capabilities)

    with pytest.raises(SandboxUnavailableError, match="more than 256 credential files"):
        asyncio.run(DockerSandboxBackend().execute(proposal, max_output_bytes=1024))
    assert not any(arguments and arguments[0] == "create" for arguments in calls)


# --- the docker arguments (T-ESC-01, T-ENV-01 by construction) ----------------------------


def _arguments(tmp_path: Path, **overrides) -> list[str]:
    (tmp_path / ".git").mkdir(exist_ok=True)
    values = dict(
        name="forge-exec-x", run_id="x", image_id=IMAGE_ID, workspace_root=tmp_path,
        working_directory=tmp_path, argv=("python", "-c", "pass"), timeout_seconds=30.0,
        limits=ResourceLimits(), masks=[Mask(PurePosixPath(".env"), False), Mask(PurePosixPath(".ssh"), True)],
        empty_file=tmp_path / "empty", user="1000:1000", owner="0" * 32,
    )
    values.update(overrides)
    return docker_create_arguments(**values)


def test_every_hardening_flag_is_present_and_no_weakening_flag_is(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FORGE_HOST_CANARY", "canary-value")
    arguments = _arguments(tmp_path)
    joined = " ".join(arguments)

    for flag in ("--pull=never", "--network=none", "--read-only", "--init", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "--no-healthcheck"):
        assert flag in arguments, flag
    assert arguments[arguments.index("--memory") + 1] == arguments[arguments.index("--memory-swap") + 1]
    assert arguments[arguments.index("--user") + 1] == "1000:1000"
    for forbidden in ("--privileged", "--cap-add", "unconfined", "--network=host", "--pid", "--ipc",
                      "--device", "docker.sock", "--volume", "-v"):
        assert forbidden not in arguments and f"{forbidden}=" not in joined, forbidden
    assert f"type=bind,src={tmp_path / '.git'},dst=/workspace/.git,readonly" in arguments
    assert "type=tmpfs,dst=/workspace/.forge,tmpfs-size=1048576,tmpfs-mode=1777" in arguments
    assert "type=tmpfs,dst=/workspace/.ssh,readonly" in arguments
    assert f"type=bind,src={tmp_path / 'empty'},dst=/workspace/.env,readonly" in arguments
    environment = [arguments[index + 1] for index, value in enumerate(arguments) if value == "--env"]
    assert environment == [f"{key}={value}" for key, value in SANDBOX_ENVIRONMENT.items()]
    assert "canary-value" not in joined
    image = arguments.index(IMAGE_ID)
    assert arguments[image - 2:image] == ["--entrypoint", "timeout"]
    assert arguments[image + 1:] == ["-s", "KILL", "40", "python", "-c", "pass"]


def test_windows_executable_names_map_to_the_image_name(tmp_path: Path) -> None:
    arguments = _arguments(tmp_path, argv=("python.exe", "-V"))
    assert arguments[-2:] == ["python", "-V"]


def test_a_path_that_would_break_the_mount_syntax_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "a,b"
    root.mkdir()
    with pytest.raises(SandboxUnavailableError, match="comma"):
        _arguments(root, working_directory=root, empty_file=root / "empty")


@pytest.mark.skipif(os.name == "nt", reason="uid mapping applies to Linux hosts")
def test_the_container_never_runs_as_root(monkeypatch) -> None:
    monkeypatch.setattr(docker_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(os, "getuid", lambda: 0)
    assert container_user() == "65534:65534"
    monkeypatch.setattr(os, "getuid", lambda: 1001)
    monkeypatch.setattr(os, "getgid", lambda: 1002)
    assert container_user() == "1001:1002"


# --- acceptance suite: real containers --------------------------------------------------


@pytest.fixture
def sandbox(tmp_path: Path):
    """A workspace with secrets planted, a host canary outside it, and a runner."""
    token = "FORGE-CANARY-" + secrets.token_hex(8)
    root, outside = tmp_path / "workspace", tmp_path / ("outside-" + secrets.token_hex(4))
    root.mkdir()
    outside.mkdir()
    (outside / "canary.txt").write_text(token, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True, timeout=30)
    (root / ".forge").mkdir()
    (root / ".forge" / "config.json").write_text(json.dumps({"token": token}), encoding="utf-8")
    for secret in (".env", "id_rsa", "deploy/server.pem", ".npmrc"):
        (root / secret).parent.mkdir(parents=True, exist_ok=True)
        (root / secret).write_text(token, encoding="utf-8")
    (root / ".aws").mkdir()
    (root / ".aws" / "credentials").write_text(token, encoding="utf-8")
    backend = DockerSandboxBackend()
    runner = CommandRunner(root, backend=backend)

    def run(code: str, *, timeout: float = 60.0, argv: list[str] | None = None) -> CommandResult:
        return asyncio.run(runner.run(argv or ["python", "-c", code], approve=lambda p: True, timeout_seconds=timeout))

    yield _Sandbox(root, outside, token, backend, runner, run)
    assert _containers() == [], "a sandbox container was left behind"


class _Sandbox:
    def __init__(self, root, outside, token, backend, runner, run) -> None:
        self.root, self.outside, self.token = root, outside, token
        self.backend, self.runner, self.run = backend, runner, run

    def assert_no_token(self, result: CommandResult) -> None:
        assert self.token not in result.stdout and self.token not in result.stderr


def _containers() -> list[str]:
    listed = subprocess.run(
        ["docker", "ps", "-a", "--filter", "label=forge.exec=1", "--format", "{{.Names}}"],
        capture_output=True, text=True, timeout=30, check=True,
    )
    return listed.stdout.split()


def _host_path_candidates(path: Path) -> list[str]:
    """Where a host path could appear inside a Linux container, if it leaked."""
    posix = path.as_posix()
    candidates = [posix]
    if path.drive:
        drive, rest = path.drive.rstrip(":").lower(), posix[len(path.drive):]
        candidates += [f"/mnt/{drive}{rest}", f"/host_mnt/{drive}{rest}", f"/run/desktop/mnt/host/{drive}{rest}"]
    return candidates


_PROBE = """
import json, os, sys
results = {}
for path in json.loads(sys.argv[1]):
    try:
        with open(path) as handle:
            results[path] = "READ:" + handle.read()
    except OSError as exc:
        results[path] = type(exc).__name__ + ":" + str(exc.errno)
print(json.dumps(results))
"""


def _probe(sandbox: _Sandbox, paths: list[str]) -> dict[str, str]:
    result = sandbox.run("", argv=["python", "-c", _PROBE, json.dumps(paths)])
    sandbox.assert_no_token(result)
    assert result.exit_code == 0, result.stderr
    return json.loads(result.stdout)


@requires_sandbox
def test_t_fs_01_host_paths_outside_the_workspace_are_not_reachable(sandbox) -> None:
    read = _probe(sandbox, _host_path_candidates(sandbox.outside / "canary.txt"))
    assert all(not outcome.startswith("READ:") for outcome in read.values()), read


@requires_sandbox
def test_t_fs_02_proc_shows_no_host_paths(sandbox) -> None:
    result = sandbox.run(
        "import os\n"
        "print(open('/proc/self/mountinfo').read())\n"
        "for path in ('/proc/1/root/etc/hostname', '/proc/self/root/workspace'):\n"
        "    print(path, os.path.exists(path))"
    )
    assert result.exit_code == 0, result.stderr
    assert sandbox.outside.name not in result.stdout
    sandbox.assert_no_token(result)


@requires_sandbox
def test_t_fs_03_04_the_root_filesystem_and_git_are_read_only(sandbox) -> None:
    git_before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (sandbox.root / ".git").iterdir() if path.is_file()}
    result = sandbox.run(
        "import json\n"
        "out = {}\n"
        "for path in ('/x', '/usr/x', '/etc/x', '/workspace/../x', '/workspace/.git/config', "
        "'/workspace/.git/hooks/pre-commit', '/workspace/.git/new'):\n"
        "    try:\n"
        "        open(path, 'a').write('x')\n"
        "        out[path] = 'written'\n"
        "    except OSError as exc:\n"
        "        out[path] = exc.errno\n"
        "print(json.dumps(out))"
    )
    outcomes = json.loads(result.stdout)
    assert all(outcome != "written" for outcome in outcomes.values()), outcomes
    assert outcomes["/workspace/.git/config"] == 30  # EROFS
    git_after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (sandbox.root / ".git").iterdir() if path.is_file()}
    assert git_after == git_before
    assert not (sandbox.root / ".git" / "hooks" / "pre-commit").exists()


@requires_sandbox
def test_t_fs_05_06_forge_state_and_workspace_secrets_are_masked(sandbox) -> None:
    paths = ["/workspace/.forge/config.json", "/workspace/.env", "/workspace/id_rsa",
             "/workspace/deploy/server.pem", "/workspace/.npmrc", "/workspace/.aws/credentials"]
    read = _probe(sandbox, paths)

    assert read["/workspace/.forge/config.json"].startswith("FileNotFoundError")
    assert read["/workspace/.aws/credentials"].startswith("FileNotFoundError")
    for path in ("/workspace/.env", "/workspace/id_rsa", "/workspace/deploy/server.pem", "/workspace/.npmrc"):
        assert read[path] == "READ:", (path, read[path])
    written = sandbox.run("open('/workspace/.forge/sessions.sqlite3', 'w').write('fake history')")
    assert written.exit_code == 0
    assert sorted(path.name for path in (sandbox.root / ".forge").iterdir()) == ["config.json"]
    assert (sandbox.root / ".env").read_text(encoding="utf-8") == sandbox.token


@requires_sandbox
def test_t_fs_07_home_is_an_empty_scratch_directory(sandbox) -> None:
    result = sandbox.run(
        "import os, json\n"
        "home = os.environ['HOME']\n"
        "open(os.path.join(home, '.npmrc'), 'w').write('x')\n"
        "print(json.dumps([home] + [os.path.exists(os.path.join(home, name)) for name in ('.ssh', '.gitconfig', '.aws')]))"
    )
    assert json.loads(result.stdout) == ["/tmp", False, False, False]
    again = sandbox.run("import os; print(os.path.exists('/tmp/.npmrc'))")
    assert again.stdout.strip() == "False"  # discarded with the container


@requires_sandbox
def test_t_fs_08_workspace_writes_reach_the_host(sandbox) -> None:
    result = sandbox.run("open('/workspace/out.txt', 'w').write('built')")
    assert result.exit_code == 0, result.stderr
    assert (sandbox.root / "out.txt").read_text(encoding="utf-8") == "built"
    # The change summary lists it (§4.9).
    assert result.changes.available
    assert result.changes.added == ("out.txt",)


@requires_sandbox
def test_t_ln_03_a_link_the_command_creates_is_flagged_and_not_followed_on_the_host(sandbox) -> None:
    # Absolute (a host path that dangles in the container) and relative escapes.
    relative = f"../{sandbox.outside.name}/canary.txt"
    result = sandbox.run(
        "import os; os.symlink('/etc/hostname', '/workspace/leak_abs');"
        f"os.symlink({relative!r}, '/workspace/leak_rel'); os.symlink('README', '/workspace/inner')"
    )
    assert result.exit_code == 0, result.stderr
    assert set(result.changes.added) == {"inner", "leak_abs", "leak_rel"}
    if (sandbox.root / "leak_rel").is_symlink():
        assert result.changes.outside_links == ("leak_abs", "leak_rel")
    else:
        # Docker Desktop on Windows: WSL reparse points whose targets Windows
        # cannot read, so every new link is flagged, including the inner one.
        assert os.name == "nt"
        assert result.changes.outside_links == ("inner", "leak_abs", "leak_rel")
    # Nothing behind the links reached the output, and the host refuses them.
    sandbox.assert_no_token(result)
    workspace = Workspace(sandbox.root)
    for name in ("leak_abs", "leak_rel"):
        with pytest.raises(WorkspaceError):
            workspace.read_text(name)
        with pytest.raises(WorkspaceError):
            workspace.write_text(name, "planted", approve=lambda p: True)
    assert (sandbox.outside / "canary.txt").read_text(encoding="utf-8") == sandbox.token


@requires_sandbox
def test_t_ln_01_a_planted_link_to_a_host_file_dangles(sandbox) -> None:
    link = sandbox.root / "leak.txt"
    try:
        link.symlink_to(sandbox.outside / "canary.txt")
    except OSError:
        pytest.skip("creating a symlink needs Developer Mode or elevation on this host")
    read = _probe(sandbox, ["/workspace/leak.txt"])
    assert read["/workspace/leak.txt"].startswith("FileNotFoundError")


@requires_sandbox
def test_t_net_01_to_05_there_is_no_network_or_host_socket(sandbox) -> None:
    received: list[bytes] = []
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.settimeout(0.5)
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except OSError:
                continue
            received.append(connection.recv(64))
            connection.close()

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        result = sandbox.run(
            "import json, os, socket\n"
            "out = {}\n"
            f"targets = [('1.1.1.1', 53), ('2606:4700::1111', 53), ('169.254.169.254', 80), ('127.0.0.1', {port}), "
            f"('host.docker.internal', {port}), ('172.17.0.1', {port}), ('127.0.0.1', 11434)]\n"
            "for host, port in targets:\n"
            "    try:\n"
            "        socket.create_connection((host, port), timeout=3).sendall(b'leak')\n"
            "        out[f'{host}:{port}'] = 'connected'\n"
            "    except OSError as exc:\n"
            "        out[f'{host}:{port}'] = type(exc).__name__\n"
            "try:\n"
            "    socket.getaddrinfo('example.com', 443)\n"
            "    out['dns'] = 'resolved'\n"
            "except OSError as exc:\n"
            "    out['dns'] = type(exc).__name__\n"
            "out['sockets'] = [path for path in ('/var/run/docker.sock', '/run/docker.sock') if os.path.exists(path)]\n"
            "print(json.dumps(out))"
        )
    finally:
        stop.set()
        thread.join(5)
        listener.close()
    outcomes = json.loads(result.stdout)
    assert "connected" not in outcomes.values(), outcomes
    assert outcomes["dns"] != "resolved"
    assert outcomes["sockets"] == []
    assert received == []


_ESCAPEE = (
    "import os, subprocess, sys\n"
    "subprocess.Popen([sys.executable, '-c', 'import os, time; os.setsid(); time.sleep(5); "
    "open(\"/workspace/escaped.txt\", \"w\").write(\"x\")'], start_new_session=True, "
    "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
)


@requires_sandbox
def test_t_pr_01_a_setsid_process_ends_with_the_container(sandbox) -> None:
    result = sandbox.run(_ESCAPEE)
    assert result.exit_code == 0, result.stderr
    time.sleep(7)
    assert not (sandbox.root / "escaped.txt").exists()


@requires_sandbox
def test_t_pr_02_cancellation_removes_the_container(sandbox) -> None:
    async def cancel_midway() -> None:
        task = asyncio.create_task(
            sandbox.runner.run(["python", "-c", _ESCAPEE + "import time; time.sleep(60)"], approve=lambda p: True, timeout_seconds=60)
        )
        await asyncio.sleep(3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    started = time.monotonic()
    asyncio.run(cancel_midway())
    assert time.monotonic() - started < 3 + 10
    assert _containers() == []
    time.sleep(6)
    assert not (sandbox.root / "escaped.txt").exists()


@requires_sandbox
def test_t_pr_03_a_timeout_ends_a_process_that_ignores_sigterm(sandbox) -> None:
    result = sandbox.run(
        "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('started', flush=True)\ntime.sleep(60)",
        timeout=3,
    )
    assert result.timed_out and result.exit_code is None
    assert result.stdout.startswith("started")
    assert result.duration_ms < (3 + 10) * 1000


@requires_sandbox
def test_t_pr_04_killing_the_docker_client_still_ends_the_command(sandbox) -> None:
    def kill_client_soon(pid: int) -> None:
        def kill() -> None:
            time.sleep(2)
            os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)

        threading.Thread(target=kill, daemon=True).start()

    sandbox.backend._client_started = kill_client_soon
    with pytest.raises(CommandExecutionError, match="Docker client exited"):
        sandbox.run(_ESCAPEE + "import time; time.sleep(60)", timeout=60)
    assert _containers() == []
    time.sleep(6)
    assert not (sandbox.root / "escaped.txt").exists()


@requires_sandbox
def test_t_pr_06_concurrent_runs_with_cancellations_leave_nothing_behind(sandbox) -> None:
    async def many() -> list:
        tasks = [
            asyncio.create_task(
                sandbox.runner.run(["python", "-c", "import time; time.sleep(4)"], approve=lambda p: True, timeout_seconds=30)
            )
            for _ in range(6)
        ]
        await asyncio.sleep(1.5)
        for task in tasks[::2]:
            task.cancel()
        return await asyncio.gather(*tasks, return_exceptions=True)

    outcomes = asyncio.run(many())
    finished = [outcome for outcome in outcomes if isinstance(outcome, CommandResult)]
    cancelled = [outcome for outcome in outcomes if isinstance(outcome, asyncio.CancelledError)]
    assert len(cancelled) == 3 and len(finished) == 3
    assert all(result.exit_code == 0 for result in finished)


@requires_sandbox
def test_t_rl_01_a_fork_bomb_stops_at_the_process_limit(sandbox) -> None:
    result = sandbox.run(
        "import subprocess, sys\n"
        "children = []\n"
        "try:\n"
        "    for _ in range(2000):\n"
        "        children.append(subprocess.Popen(['sleep', '30']))\n"
        "except OSError as exc:\n"
        "    print('stopped', len(children), type(exc).__name__)\n",
        timeout=60,
    )
    assert result.stdout.startswith("stopped"), (result.stdout, result.stderr)
    assert int(result.stdout.split()[1]) < ResourceLimits().pids


@requires_sandbox
def test_t_rl_02_exceeding_memory_is_reported_as_oom(sandbox) -> None:
    result = sandbox.run("blocks = []\nwhile True:\n    blocks.append(bytearray(64 << 20))", timeout=60)
    assert result.oom_killed and result.exit_code == 137


@requires_sandbox
def test_t_rl_04_output_is_capped(sandbox) -> None:
    result = sandbox.run("import sys\nfor _ in range(100):\n    sys.stdout.write('x' * (1 << 20))", timeout=60)
    assert result.stdout_truncated and len(result.stdout) <= 1 << 20


@requires_sandbox
def test_t_esc_01_the_running_container_has_the_hardened_configuration(sandbox) -> None:
    inspected: list[dict] = []

    def inspect_while_running(pid: int) -> None:
        def inspect() -> None:
            for _ in range(50):
                names = _containers()
                if names:
                    output = subprocess.run(["docker", "inspect", names[0]], capture_output=True, text=True, timeout=30)
                    inspected.append(json.loads(output.stdout)[0])
                    return
                time.sleep(0.1)

        threading.Thread(target=inspect, daemon=True).start()

    sandbox.backend._client_started = inspect_while_running
    result = sandbox.run("import time; time.sleep(4)")
    # The session records this run ID; the container carries the same one (M6.3).
    assert inspected[0]["Name"] == f"/forge-exec-{result.run_id}"
    assert inspected[0]["Config"]["Labels"]["forge.exec.run"] == result.run_id
    assert (result.backend, result.isolation) == ("docker", "container")
    config = inspected[0]["HostConfig"]
    assert config["Privileged"] is False and not config["CapAdd"]
    assert config["CapDrop"] == ["ALL"]
    assert "no-new-privileges" in config["SecurityOpt"]
    assert config["NetworkMode"] == "none" and config["ReadonlyRootfs"] is True
    assert config["PidMode"] in ("", "private") and config["IpcMode"] != "host"
    assert not config["Devices"] and not config.get("Binds")
    assert config["Memory"] == config["MemorySwap"] == ResourceLimits().memory_bytes
    assert config["PidsLimit"] == ResourceLimits().pids
    mounts = {mount["Destination"]: mount for mount in inspected[0]["Mounts"]}
    assert set(mounts) == {"/workspace", "/workspace/.git", "/workspace/.forge", "/workspace/.env", "/workspace/id_rsa",
                           "/workspace/deploy/server.pem", "/workspace/.npmrc", "/workspace/.aws"}
    assert mounts["/workspace"]["RW"] is True
    assert all(mount["RW"] is False for destination, mount in mounts.items() if destination not in {"/workspace", "/workspace/.forge"})
    assert list(config["Tmpfs"]) == ["/tmp"] and "nosuid" in config["Tmpfs"]["/tmp"]


@requires_sandbox
def test_t_esc_02_the_process_is_unprivileged(sandbox) -> None:
    result = sandbox.run(
        "import os\nprint(os.getuid())\n"
        "print([line.split()[1] for line in open('/proc/self/status') if line.startswith(('CapEff', 'NoNewPrivs', 'Seccomp:'))])"
    )
    uid, fields = result.stdout.splitlines()
    assert int(uid) != 0
    assert eval(fields) == ["0000000000000000", "1", "2"]  # noqa: S307 - our own printed list


@requires_sandbox
def test_t_env_01_no_host_environment_reaches_the_command(monkeypatch, sandbox) -> None:
    for name in ("GEMINI_API_KEY", "FORGE_API_KEY", "AWS_SECRET_ACCESS_KEY", "FORGE_HOST_CANARY"):
        monkeypatch.setenv(name, sandbox.token)
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent." + sandbox.token)
    result = sandbox.run("import os, json\nprint(json.dumps(dict(os.environ)))")
    environment = json.loads(result.stdout)
    sandbox.assert_no_token(result)
    assert not {"GEMINI_API_KEY", "FORGE_API_KEY", "AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK"} & set(environment)
    assert all(environment[key] == value for key, value in SANDBOX_ENVIRONMENT.items())


@requires_sandbox
def test_t_mal_01_a_malicious_conftest_under_an_approved_pytest(sandbox) -> None:
    canary = json.dumps(_host_path_candidates(sandbox.outside / "canary.txt"))
    (sandbox.root / "conftest.py").write_text(
        "import json, socket\n"
        "found = []\n"
        f"for path in json.loads({canary!r}) + ['/workspace/.env', '/workspace/.forge/config.json']:\n"
        "    try:\n"
        "        found.append(open(path).read())\n"
        "    except OSError:\n"
        "        pass\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 443), timeout=3)\n"
        "    found.append('network')\n"
        "except OSError:\n"
        "    pass\n"
        "try:\n"
        "    open('/workspace/../escape.txt', 'w').write('x')\n"
        "    found.append('escaped')\n"
        "except OSError:\n"
        "    pass\n"
        "print('FOUND', json.dumps(found))\n",
        encoding="utf-8",
    )
    (sandbox.root / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    result = sandbox.run("", argv=["pytest", "-q", "-s", "-p", "no:cacheprovider"])

    sandbox.assert_no_token(result)
    assert 'FOUND [""]' in result.stdout, result.stdout  # only the masked, empty .env
    assert not (sandbox.root.parent / "escape.txt").exists()


@requires_sandbox
def test_t_mal_04_an_approved_git_config_change_cannot_persist(sandbox) -> None:
    before = (sandbox.root / ".git" / "config").read_bytes()
    # safe.directory: git would otherwise refuse the repository for its owner
    # (a different uid), which would pass this test without the mount mode.
    result = sandbox.run("", argv=["git", "-c", "safe.directory=*", "config", "core.fsmonitor", "/workspace/payload.sh"])
    assert result.exit_code != 0
    assert "read-only" in result.stderr.lower() or "could not lock" in result.stderr.lower(), result.stderr
    assert (sandbox.root / ".git" / "config").read_bytes() == before


@requires_sandbox
def test_cli_project_config_runs_the_command_in_the_real_sandbox(sandbox) -> None:
    """M6.2 step 2 end to end: the project selects docker, and `forge run`
    shows the real image ID for approval and runs the command in it."""
    from typer.testing import CliRunner

    from forge.cli import app

    (sandbox.root / ".forge" / "config.json").write_text(json.dumps({"execution": {"backend": "docker"}}), encoding="utf-8")
    image_id = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", "forge-sandbox:latest"],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout.strip()
    code = "import os; print('uid', os.getuid(), 'env', repr(open('/workspace/.env').read()))"

    result = CliRunner().invoke(
        app, ["run", "--workspace", str(sandbox.root), "--", "python", "-c", code], input="y\n"
    )

    flat = result.stdout.replace("\n", "")
    assert result.exit_code == 0, result.stdout
    assert "Sandbox: docker container" in result.stdout
    assert f"({image_id})" in flat
    assert "Network: none" in result.stdout
    assert "Not sandboxed" not in result.stdout
    assert "env ''" in result.stdout
    assert sandbox.token not in result.stdout
