"""Run a process synchronously so that nothing it starts outlives it.

The synchronous counterpart of ``CommandRunner``'s lifecycle, for the
benchmark and verifier helpers that run fixture checks and model-written
snapshots in worker threads:

* Windows: the process starts suspended, joins a kill-on-close Job Object
  that forbids breakaway, then resumes. The job is terminated once the
  process exits or times out, and the OS closes it if Forge dies.
* Linux and macOS: the process leads a new process group, which is killed
  once the process exits or times out. A process that leaves the group with
  ``setsid()`` is not reached; that needs the sandbox.

If the process cannot be contained it is not run, and ``OSError`` is raised.
This is process containment, not isolation: everything still runs with the
user's permissions.
"""

import io
import os
import signal
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from forge.execution.windows_job import CREATE_SUSPENDED, WindowsJob

# How long to keep reading output after the process has ended.
OUTPUT_DRAIN_SECONDS = 5.0


@dataclass(frozen=True)
class ContainedResult:
    returncode: int | None
    timed_out: bool
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool


class _Sink:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.buffer = bytearray()
        self.truncated = False

    def drain(self, stream: io.BufferedReader) -> None:
        # read1, not read: on a buffered pipe read(n) blocks until it has n
        # bytes or EOF, so output held open by an escaped process would
        # never be handed over.
        while chunk := stream.read1(65536):
            remaining = self.limit - len(self.buffer)
            if remaining > 0:
                self.buffer.extend(chunk[:remaining])
            if len(chunk) > remaining:
                self.truncated = True


def run_contained(
    argv: Sequence[str],
    *,
    timeout: float,
    max_output_bytes: int,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    capture_stderr: bool = True,
) -> ContainedResult:
    job: WindowsJob | None = None
    options: dict[str, object] = {}
    if os.name == "nt":
        job = WindowsJob()  # OSError: refuse rather than run uncontained
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED
    else:
        options["start_new_session"] = True
    try:
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if capture_stderr else subprocess.DEVNULL,
            **options,
        )
        if job is not None:
            try:
                job.assign(process.pid)
                job.resume(process.pid)
            except OSError:
                # Still suspended, so it has run no code.
                process.kill()
                process.wait()
                _close_pipes(process)
                raise
        return _supervise(process, job, timeout=timeout, max_output_bytes=max_output_bytes)
    finally:
        if job is not None:
            job.close()


def _supervise(
    process: subprocess.Popen[bytes], job: WindowsJob | None, *, timeout: float, max_output_bytes: int,
) -> ContainedResult:
    sinks = [_Sink(max_output_bytes), _Sink(max_output_bytes)]
    readers = [
        threading.Thread(target=sink.drain, args=(stream,), daemon=True)
        for sink, stream in zip(sinks, (process.stdout, process.stderr))
        if stream is not None
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        # Popen.wait waits for the process itself, not for its pipes.
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Exited or timed out: end it and everything it left behind.
        _end_tree(process, job)
    # One deadline for both readers: joining each with its own limit would
    # wait twice as long when an escaped process holds both pipes.
    deadline = time.monotonic() + OUTPUT_DRAIN_SECONDS
    for reader in readers:
        reader.join(timeout=max(0.0, deadline - time.monotonic()))
    for reader, sink in zip(readers, sinks):
        if reader.is_alive():
            # An escaped process still holds the pipe; keep what was read.
            sink.truncated = True
    if not any(reader.is_alive() for reader in readers):
        _close_pipes(process)
    stdout, stderr = sinks
    return ContainedResult(
        process.returncode, timed_out, bytes(stdout.buffer), bytes(stderr.buffer),
        stdout.truncated, stderr.truncated,
    )


def _end_tree(process: subprocess.Popen[bytes], job: WindowsJob | None) -> None:
    if job is not None:
        try:
            job.terminate()
        except OSError:
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            # The process leads its group, so the group ID is its PID.
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        if process.poll() is None:
            process.kill()
    process.wait()


def _close_pipes(process: subprocess.Popen[bytes]) -> None:
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()
