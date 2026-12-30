"""M6.1 A-2: processes a command starts must not outlive it.

Each test starts a grandchild that writes a marker file after a delay; the
marker must never appear. The command ends when its own process exits, and
whatever it left behind is ended with it: on Windows through a kill-on-close
Job Object (the grandchild is fully detached), on Linux and macOS through the
command's process group (the grandchild is an ordinary background child).

Before this change a detached grandchild on Windows survived and wrote its
marker after the command had returned (docs/M6_EXECUTION_ISOLATION_DESIGN.md).

On POSIX a grandchild that leaves the group with setsid() is not contained;
that needs the sandbox backend. Its test checks that it cannot hold the
runner past the output drain limit, and records that it survives.
"""

import asyncio
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from forge.execution import CommandExecutionError, CommandRunner
from forge.execution import commands as commands_module
from forge.execution.commands import OUTPUT_DRAIN_SECONDS

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment")
posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX process-group behaviour")

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000
GRANDCHILD_DELAY_SECONDS = 4.0
# The hardest leftover each platform's mechanism must still end.
LEFTOVER_FLAGS = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW if os.name == "nt" else 0


def _approve(proposal):
    return True


def _grandchild_code(marker: Path, *, flags: int = 0, inherit_output: bool = False,
                     new_session: bool = False, then: str = "",
                     delay: float = GRANDCHILD_DELAY_SECONDS) -> str:
    """Python for argv[2]: start a grandchild that writes ``marker`` after ``delay``, then run ``then``."""
    sleeper = (
        f"import time, pathlib; time.sleep({delay}); "
        f"pathlib.Path({str(marker)!r}).write_text('alive')"
    )
    output = "" if inherit_output else "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
    options = f"creationflags={flags}, " if flags else ""
    options += "start_new_session=True, " if new_session else ""
    return textwrap.dedent(f"""
        import subprocess, sys
        try:
            child = subprocess.Popen([sys.executable, "-c", {sleeper!r}],
                                     stdin=subprocess.DEVNULL, {output}{options})
            print("started", child.pid, flush=True)
        except OSError as exc:
            print("refused", type(exc).__name__, flush=True)
        {then}
    """)


def _never_written(marker: Path) -> bool:
    time.sleep(GRANDCHILD_DELAY_SECONDS + 2.0)
    return not marker.exists()


def _run(runner, argv, **kwargs):
    return asyncio.run(runner.run(argv, approve=_approve, **kwargs))


def test_leftover_grandchild_ends_when_command_exits(tmp_path):
    marker = tmp_path / "marker.txt"
    code = _grandchild_code(marker, flags=LEFTOVER_FLAGS)

    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=20)

    assert result.exit_code == 0 and result.timed_out is False
    assert result.stdout.startswith("started")
    assert _never_written(marker), "a grandchild outlived the command"


@windows_only
def test_grandchild_cannot_break_away_from_the_job(tmp_path):
    """Forge's job does not allow breakaway.

    Started directly, the request is refused. Under a venv's python.exe
    launcher, which wraps the interpreter in its own breakaway-permitting
    job, the request succeeds but only leaves that inner job: Windows stops
    at the first job in the chain that refuses breakaway, which is Forge's.
    Either way the grandchild must end with the command.
    """
    marker = tmp_path / "marker.txt"
    code = _grandchild_code(marker, flags=CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS | CREATE_NO_WINDOW)

    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=20)

    assert result.exit_code == 0
    assert result.stdout.startswith(("refused", "started")), result.stdout
    assert _never_written(marker)


def test_grandchild_holding_the_output_pipe_does_not_hold_the_runner(tmp_path):
    marker = tmp_path / "marker.txt"
    code = _grandchild_code(marker, inherit_output=True)

    started = time.monotonic()
    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=20)

    # Returning before the grandchild's delay shows the runner did not wait for it.
    assert time.monotonic() - started < GRANDCHILD_DELAY_SECONDS - 1, "the runner waited for the grandchild"
    assert result.timed_out is False and result.exit_code == 0
    assert _never_written(marker)


def test_timeout_ends_the_whole_tree(tmp_path):
    marker = tmp_path / "marker.txt"
    code = _grandchild_code(marker, flags=LEFTOVER_FLAGS, then="import time; time.sleep(30)")

    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=1)

    assert result.timed_out is True
    assert result.exit_code is not None
    assert _never_written(marker)


def test_cancellation_ends_the_whole_tree(tmp_path):
    marker = tmp_path / "marker.txt"
    code = _grandchild_code(marker, flags=LEFTOVER_FLAGS, then="import time; time.sleep(30)")
    runner = CommandRunner(tmp_path)

    async def cancel_while_running():
        task = asyncio.create_task(runner.run(["python", "-c", code], approve=_approve, timeout_seconds=30))
        await asyncio.sleep(1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_while_running())
    assert _never_written(marker)


@windows_only
def test_tree_ends_when_forge_itself_is_killed(tmp_path):
    """KILL_ON_JOB_CLOSE: the OS closes the job handle when Forge dies."""
    marker = tmp_path / "marker.txt"
    ready = tmp_path / "ready.txt"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    command = _grandchild_code(marker, flags=DETACHED_PROCESS | CREATE_NO_WINDOW, then=(
        f"import pathlib, time; pathlib.Path({str(ready)!r}).write_text('1'); time.sleep(30)"
    ))
    forge_process_code = textwrap.dedent(f"""
        import asyncio
        from pathlib import Path
        from forge.execution import CommandRunner
        runner = CommandRunner(Path({str(workspace)!r}))
        asyncio.run(runner.run(["python", "-c", {command!r}], approve=lambda p: True, timeout_seconds=60))
    """)
    forge_process = subprocess.Popen([sys.executable, "-c", forge_process_code])
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            assert time.monotonic() < deadline, "the command did not start"
            assert forge_process.poll() is None, "the Forge process exited early"
            time.sleep(0.1)
        forge_process.kill()  # TerminateProcess: no Python cleanup runs.
        forge_process.wait(timeout=10)
    finally:
        if forge_process.poll() is None:
            forge_process.kill()

    assert _never_written(marker), "the command's tree outlived the Forge process"


@windows_only
def test_command_is_refused_when_no_job_can_be_created(tmp_path, monkeypatch):
    marker = tmp_path / "marker.txt"
    started = []

    def no_job():
        raise OSError(5, "access denied")

    original_exec = asyncio.create_subprocess_exec

    async def spy_exec(*args, **kwargs):
        started.append(args)
        return await original_exec(*args, **kwargs)

    monkeypatch.setattr(commands_module, "WindowsJob", no_job)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_exec)

    with pytest.raises(CommandExecutionError, match="Windows job"):
        _run(CommandRunner(tmp_path), ["python", "-c", f"open({str(marker)!r}, 'w')"])

    assert started == []
    assert not marker.exists()


@windows_only
def test_command_that_cannot_be_assigned_never_runs(tmp_path, monkeypatch):
    marker = tmp_path / "marker.txt"

    def refuse_assign(self, pid):
        raise OSError(5, "access denied")

    monkeypatch.setattr(commands_module.WindowsJob, "assign", refuse_assign)

    with pytest.raises(CommandExecutionError, match="Windows job"):
        _run(CommandRunner(tmp_path), ["python", "-c", f"open({str(marker)!r}, 'w')"])

    time.sleep(0.5)
    assert not marker.exists(), "the suspended command ran before it was contained"


@posix_only
def test_grandchild_ignoring_sigterm_is_killed_after_the_command_exits(tmp_path):
    marker = tmp_path / "marker.txt"
    ignore_term = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    code = _grandchild_code(marker).replace("import time, pathlib;", ignore_term + "import time, pathlib;")

    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=20)

    assert result.exit_code == 0
    assert _never_written(marker)


@posix_only
def test_escaped_grandchild_cannot_hold_the_runner(tmp_path):
    """A setsid() grandchild keeps the pipe open; the drain limit bounds the wait.

    It has left the process group, so it is not contained without the sandbox.
    The test records that limit, so a change in behaviour is noticed.
    """
    marker = tmp_path / "marker.txt"
    # It must outlive the drain limit, or the pipe closes on its own and the
    # limit is never exercised.
    code = _grandchild_code(marker, inherit_output=True, new_session=True,
                            delay=OUTPUT_DRAIN_SECONDS + 20, then="import time; time.sleep(30)")

    started = time.monotonic()
    result = _run(CommandRunner(tmp_path), ["python", "-c", code], timeout_seconds=1)
    elapsed = time.monotonic() - started

    assert result.timed_out is True
    assert elapsed < 1 + 1 + 2 * OUTPUT_DRAIN_SECONDS + 3
    assert result.stdout.startswith("started"), result.stdout
    assert result.stdout_truncated is True
    escaped = int(result.stdout.split()[1])
    try:
        os.kill(escaped, 0)  # POSIX: signal 0 only checks that it exists.
    except ProcessLookupError:
        pytest.fail("the setsid() grandchild was ended; update the documented limit")
    finally:
        try:
            os.kill(escaped, signal.SIGKILL)
        except ProcessLookupError:
            pass
