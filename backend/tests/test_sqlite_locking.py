"""Regression tests: SQLite lock contention in the session and index stores.

Switching a database to WAL needs an exclusive lock, and SQLite returns
SQLITE_BUSY at once, without calling the busy handler, while another
connection holds the write lock. The session store switched after its
schema transaction with no retry, so concurrent initializers failed with
"database is locked". The index store switched on every connection and
treated any DatabaseError during setup, lock contention included, as
corruption: it deleted the index files under connections other threads
still held, which crashed a Linux test run with SIGBUS.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from forge import sqlite_support
from forge.intelligence.store import IndexStore
from forge.sessions import store as session_store
from forge.sqlite_support import enable_wal, is_busy, is_corruption

BACKEND = Path(__file__).resolve().parents[1]


@contextmanager
def _write_lock_held(database: Path, *, seconds: float) -> Iterator[None]:
    """Hold the write lock on another thread for `seconds`, as another process would."""
    held, done = threading.Event(), threading.Event()

    def writer() -> None:
        connection = sqlite3.connect(database, isolation_level=None)
        try:
            connection.execute("BEGIN IMMEDIATE")
            held.set()
            done.wait(seconds)
            connection.execute("COMMIT")
        finally:
            connection.close()

    thread = threading.Thread(target=writer)
    thread.start()
    assert held.wait(10)
    try:
        yield
    finally:
        done.set()
        thread.join(10)


def _set_rollback_journal(database: Path) -> None:
    connection = sqlite3.connect(database, isolation_level=None)
    try:
        assert connection.execute("PRAGMA journal_mode = DELETE").fetchone()[0] == "delete"
    finally:
        connection.close()


def _journal_mode(database: Path) -> str:
    connection = sqlite3.connect(database)
    try:
        return connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()


# --- the SQLite behaviour the fix rests on -------------------------------------------


def test_a_wal_switch_is_refused_at_once_while_another_connection_writes(tmp_path: Path) -> None:
    """Positive control: busy_timeout does not cover the journal-mode switch."""
    database = tmp_path / "control.sqlite3"
    sqlite3.connect(database).close()
    connection = sqlite3.connect(database, timeout=30.0, isolation_level=None)
    try:
        connection.execute("PRAGMA busy_timeout = 30000")
        with _write_lock_held(database, seconds=5.0):
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError) as refused:
                connection.execute("PRAGMA journal_mode = WAL")
            assert time.monotonic() - started < 2.0
            assert is_busy(refused.value)
    finally:
        connection.close()


def test_enable_wal_waits_for_the_writer(tmp_path: Path) -> None:
    database = tmp_path / "wait.sqlite3"
    sqlite3.connect(database).close()
    connection = sqlite3.connect(database, isolation_level=None)
    try:
        with _write_lock_held(database, seconds=0.5):
            assert enable_wal(connection) == "wal"
    finally:
        connection.close()
    assert _journal_mode(database) == "wal"


def test_enable_wal_gives_up_at_its_deadline(tmp_path: Path) -> None:
    database = tmp_path / "deadline.sqlite3"
    sqlite3.connect(database).close()
    connection = sqlite3.connect(database, isolation_level=None)
    try:
        with _write_lock_held(database, seconds=5.0):
            started = time.monotonic()
            with pytest.raises(sqlite3.OperationalError) as refused:
                enable_wal(connection, timeout=0.3)
            assert time.monotonic() - started < 2.0
            assert is_busy(refused.value)
    finally:
        connection.close()


def test_enable_wal_does_not_retry_other_errors(monkeypatch, tmp_path: Path) -> None:
    database = tmp_path / "junk.sqlite3"
    database.write_bytes(b"not a database, and long enough to have a header" * 4)
    sleeps: list[float] = []
    monkeypatch.setattr(sqlite_support.time, "sleep", sleeps.append)
    connection = sqlite3.connect(database, isolation_level=None)
    try:
        with pytest.raises(sqlite3.DatabaseError) as refused:
            enable_wal(connection)
        assert is_corruption(refused.value)
        assert not is_busy(refused.value)
        assert sleeps == []
    finally:
        connection.close()


# --- session store --------------------------------------------------------------------


def test_session_schema_setup_waits_for_a_writer_holding_the_lock(tmp_path: Path) -> None:
    database = tmp_path / "sessions.sqlite3"
    session_store._migrate(database)
    _set_rollback_journal(database)  # as a database created before WAL was adopted

    with _write_lock_held(database, seconds=0.5):
        session_store._migrate(database)

    assert _journal_mode(database) == "wal"


# --- index store ----------------------------------------------------------------------


def _index_database(root: Path) -> Path:
    return root / ".forge" / "index.sqlite3"


def _record_wipes(monkeypatch) -> list[Path]:
    wipes: list[Path] = []
    real_wipe = IndexStore._wipe_database_files

    def recording(self: IndexStore) -> None:
        wipes.append(self.db_path)
        real_wipe(self)

    monkeypatch.setattr(IndexStore, "_wipe_database_files", recording)
    return wipes


def _repositories(root: Path) -> list[str]:
    connection = sqlite3.connect(_index_database(root))
    try:
        return [row[0] for row in connection.execute("SELECT id FROM repositories")]
    finally:
        connection.close()


def test_index_store_waits_for_a_writer_instead_of_wiping_the_index(monkeypatch, tmp_path: Path) -> None:
    store = IndexStore(tmp_path)
    store.finish_run(store.start_run())
    database = _index_database(tmp_path)
    _set_rollback_journal(database)
    wipes = _record_wipes(monkeypatch)

    with _write_lock_held(database, seconds=0.5):
        IndexStore(tmp_path)

    assert wipes == []
    assert _repositories(tmp_path) == [store.get_repo_id()]
    assert _journal_mode(database) == "wal"


def test_index_store_keeps_its_files_when_setup_fails_for_a_reason_other_than_damage(
    monkeypatch, tmp_path: Path
) -> None:
    store = IndexStore(tmp_path)
    store.finish_run(store.start_run())
    wipes = _record_wipes(monkeypatch)
    locked = sqlite3.OperationalError("database is locked")
    locked.sqlite_errorcode = sqlite3.SQLITE_BUSY

    def contended(self: IndexStore) -> None:
        raise locked

    monkeypatch.setattr(IndexStore, "_prepare", contended)
    with pytest.raises(sqlite3.OperationalError):
        IndexStore(tmp_path)

    assert wipes == []
    assert _repositories(tmp_path) == [store.get_repo_id()]


def test_index_store_still_recreates_a_damaged_index(monkeypatch, tmp_path: Path) -> None:
    IndexStore(tmp_path)
    database = _index_database(tmp_path)
    for sidecar in database.parent.glob("index.sqlite3-*"):
        sidecar.unlink()
    database.write_bytes(b"\x00" * 4096)  # zeroed header: SQLITE_NOTADB
    wipes = _record_wipes(monkeypatch)

    store = IndexStore(tmp_path)

    assert len(wipes) == 1
    assert store.get_stats().total_files == 0


def test_threads_initializing_a_fresh_index_do_not_fail_or_wipe(monkeypatch, tmp_path: Path) -> None:
    wipes = _record_wipes(monkeypatch)
    workers = 16
    barrier = threading.Barrier(workers)
    errors: list[BaseException] = []

    def initialize() -> None:
        try:
            barrier.wait(10)
            for _ in range(5):
                IndexStore(tmp_path).get_stats()
        except BaseException as exc:  # noqa: BLE001 - every failure is the finding
            errors.append(exc)

    threads = [threading.Thread(target=initialize) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)

    assert errors == []
    assert wipes == []
    assert _journal_mode(_index_database(tmp_path)) == "wal"


_INDEX_CHILD = """
import sys, time
from pathlib import Path
from forge.intelligence.store import IndexStore

wiped = []
IndexStore._wipe_database_files = lambda self: wiped.append(1)  # a wipe is the failure
root, start_at, rounds = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
time.sleep(max(0.0, start_at - time.time()))  # start every process together
for _ in range(rounds):
    store = IndexStore(root)
    store.finish_run(store.start_run())
    store.get_stats()
if wiped:
    sys.exit("index files were wiped")
"""


def test_processes_initializing_a_fresh_index_do_not_fail_or_wipe(tmp_path: Path) -> None:
    processes, rounds = 6, 10
    start_at = time.time() + 3.0
    children = [
        subprocess.Popen(
            [sys.executable, "-c", _INDEX_CHILD, str(tmp_path), str(start_at), str(rounds)],
            cwd=BACKEND,
            env={**os.environ, "PYTHONPATH": str(BACKEND / "src")},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(processes)
    ]
    failures = []
    for child in children:
        _, stderr = child.communicate(timeout=180)
        if child.returncode != 0:
            failures.append(stderr[-2000:])

    assert failures == []
    connection = sqlite3.connect(_index_database(tmp_path))
    try:
        assert connection.execute("SELECT COUNT(*) FROM index_runs").fetchone()[0] == processes * rounds
    finally:
        connection.close()
