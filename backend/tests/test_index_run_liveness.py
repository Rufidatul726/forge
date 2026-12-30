"""Regression tests: a live index run keeps its status when another store opens.

Every IndexStore construction marked every 'running' index run as
'interrupted', and the API constructs a store per request. A request that
arrived while `forge index` (or another thread) was indexing relabelled the
live run until it finished. Each run now holds a lease, a SQLite write lock
on a per-run file that the operating system drops when the owner exits, and
only runs whose lease nobody holds are marked interrupted.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

from forge.intelligence.indexer import RepositoryIndexer
from forge.intelligence.store import RUN_LEASE_DIRECTORY, IndexStore

BACKEND = Path(__file__).resolve().parents[1]


def _status(root: Path, run_id: int) -> str:
    connection = sqlite3.connect(root / ".forge" / "index.sqlite3")
    try:
        return connection.execute("SELECT status FROM index_runs WHERE id = ?", (run_id,)).fetchone()[0]
    finally:
        connection.close()


def _lease_files(root: Path) -> list[str]:
    directory = root / ".forge" / RUN_LEASE_DIRECTORY
    return sorted(path.name for path in directory.glob("*.lock")) if directory.is_dir() else []


# Starts a run, reports its id, then waits for "finish" or "die" on stdin.
_OWNER = """
import os, sys
from pathlib import Path
from forge.intelligence.store import IndexStore

store = IndexStore(Path(sys.argv[1]))
run_id = store.start_run()
print(run_id, flush=True)
command = sys.stdin.readline().strip()
if command == "die":
    os._exit(0)
store.finish_run(run_id)
print("finished", flush=True)
"""


def _start_owner(root: Path) -> tuple[subprocess.Popen, int]:
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER, str(root)],
        cwd=BACKEND,
        env={**os.environ, "PYTHONPATH": str(BACKEND / "src")},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = owner.stdout.readline()
    assert line.strip().isdigit(), owner.stderr.read()
    return owner, int(line)


def _tell(owner: subprocess.Popen, command: str) -> str:
    stdout, stderr = owner.communicate(f"{command}\n", timeout=60)
    assert owner.returncode == 0, stderr
    return stdout


def test_a_run_in_progress_in_this_process_is_not_relabelled(tmp_path: Path) -> None:
    store = IndexStore(tmp_path)
    run_id = store.start_run()

    for _ in range(3):  # each API request constructs its own store
        IndexStore(tmp_path)

    assert _status(tmp_path, run_id) == "running"
    store.finish_run(run_id)
    assert _status(tmp_path, run_id) == "completed"
    assert _lease_files(tmp_path) == []


def test_a_run_in_progress_in_another_process_is_not_relabelled(tmp_path: Path) -> None:
    owner, run_id = _start_owner(tmp_path)
    try:
        IndexStore(tmp_path)
        assert _status(tmp_path, run_id) == "running"
    finally:
        assert "finished" in _tell(owner, "finish")

    assert _status(tmp_path, run_id) == "completed"
    assert _lease_files(tmp_path) == []


def test_a_run_whose_process_died_is_marked_interrupted(tmp_path: Path) -> None:
    owner, run_id = _start_owner(tmp_path)
    _tell(owner, "die")

    IndexStore(tmp_path)

    assert _status(tmp_path, run_id) == "interrupted"
    assert _lease_files(tmp_path) == []


def test_a_running_row_without_a_lease_is_marked_interrupted(tmp_path: Path) -> None:
    """Rows written by a Forge without leases, or left by a crash, are still recovered."""
    IndexStore(tmp_path)
    with closing(sqlite3.connect(tmp_path / ".forge" / "index.sqlite3")) as connection, connection:
        connection.execute(
            "INSERT INTO repositories (id, root_path, last_indexed_at) VALUES ('r', 'r', 'now')"
        )
        run_id = connection.execute(
            "INSERT INTO index_runs (repo_id, started_at, status) VALUES ('r', 'now', 'running')"
        ).lastrowid

    IndexStore(tmp_path)

    assert _status(tmp_path, run_id) == "interrupted"


def test_recovery_never_overwrites_a_run_that_finished_meanwhile(monkeypatch, tmp_path: Path) -> None:
    """The owner can finish between recovery's SELECT and its lease probe."""
    store = IndexStore(tmp_path)
    run_id = store.start_run()
    from forge.intelligence import store as store_module

    real_probe = store_module._run_lease_is_held

    def finish_first(path: Path) -> bool:
        store.finish_run(run_id)  # the owner finishes and frees its lease
        return real_probe(path)

    monkeypatch.setattr(store_module, "_run_lease_is_held", finish_first)
    IndexStore(tmp_path)

    assert _status(tmp_path, run_id) == "completed"


def test_indexing_while_requests_open_stores_completes_cleanly(tmp_path: Path) -> None:
    for index in range(200):
        (tmp_path / f"module_{index}.py").write_text(f"def function_{index}(): pass\n", encoding="utf-8")
    statuses: list[str] = []
    done = threading.Event()

    def requests() -> None:
        while not done.is_set():
            IndexStore(tmp_path)
            with closing(sqlite3.connect(tmp_path / ".forge" / "index.sqlite3")) as connection:
                row = connection.execute("SELECT status FROM index_runs ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                statuses.append(row[0])

    IndexStore(tmp_path)
    thread = threading.Thread(target=requests)
    thread.start()
    try:
        stats = RepositoryIndexer(tmp_path).index()
    finally:
        done.set()
        thread.join(30)

    assert stats.last_run_status == "completed"
    assert "interrupted" not in statuses
