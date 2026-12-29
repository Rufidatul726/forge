"""Regression tests for F-03: session schema work off request paths, and concurrent use.

F-03: every SessionStore construction checked, and could rerun, schema
setup. Setup coordinated threads in one process but not separate processes,
and ran as several transactions. Concurrent requests or workers sharing a
workspace contended on that work and could fail with "database is locked".
"""

import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from forge.api.main import create_app
from forge.config import ForgeSettings
from forge.providers.models import ChatMessage
from forge.sessions import SessionStore, initialize_session_database
from forge.sessions import store as store_module

BACKEND = Path(__file__).resolve().parents[1]
EXCHANGE = [ChatMessage(role="user", content="question"), ChatMessage(role="assistant", content="answer")]


def _database(root: Path) -> Path:
    return root / ".forge" / "sessions.sqlite3"


def _counting_connects(monkeypatch) -> list[str]:
    calls: list[str] = []
    real_connect = sqlite3.connect

    def counting(database, *args, **kwargs):
        calls.append(str(database))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(store_module.sqlite3, "connect", counting)
    return calls


def _schema_state(root: Path) -> tuple[list[int], str]:
    connection = sqlite3.connect(_database(root))
    try:
        versions = [row[0] for row in connection.execute("SELECT version FROM schema_migrations ORDER BY version")]
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        return versions, journal_mode
    finally:
        connection.close()


# --- no schema work on request paths ---------------------------------------------


def test_constructing_a_store_after_initialization_opens_no_connection(monkeypatch, tmp_path: Path) -> None:
    initialize_session_database(tmp_path)
    connects = _counting_connects(monkeypatch)

    stores = [SessionStore(tmp_path, owner=f"owner-{index}") for index in range(25)]

    assert connects == []
    stores[0].create("chat")
    assert len(connects) == 1  # the data operation itself


def test_api_startup_initializes_the_session_database(monkeypatch, tmp_path: Path) -> None:
    app = create_app(ForgeSettings(_env_file=None, forge_api_key="a" * 40, agent_workspace_root=tmp_path))
    assert not _database(tmp_path).exists()

    with TestClient(app):
        assert _schema_state(tmp_path) == ([1, 2], "wal")
        connects = _counting_connects(monkeypatch)
        SessionStore(tmp_path)
        assert connects == []


def test_a_deleted_database_is_recreated(tmp_path: Path) -> None:
    initialize_session_database(tmp_path)
    _database(tmp_path).unlink()

    SessionStore(tmp_path).create("chat")

    assert _schema_state(tmp_path)[0] == [1, 2]


# --- concurrent threads ------------------------------------------------------------


def _hammer(root: Path, owner: str, rounds: int) -> None:
    for _ in range(rounds):
        store = SessionStore(root, owner=owner)
        session_id = store.create("chat").id
        store.append_exchange(session_id, EXCHANGE, "generation", {"done": True})
        store.list()
        assert len(store.get(session_id).turns) == 2


def _run_threads(root: Path, workers: int, rounds: int) -> list[BaseException]:
    errors: list[BaseException] = []
    barrier = threading.Barrier(workers)

    def worker(index: int) -> None:
        try:
            barrier.wait()
            _hammer(root, f"owner-{index % 3}", rounds)
        except BaseException as exc:  # collected and asserted on below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    return errors


def test_threads_initializing_and_using_a_fresh_database_do_not_fail(tmp_path: Path) -> None:
    errors = _run_threads(tmp_path, workers=16, rounds=10)

    assert errors == []
    assert sum(len(SessionStore(tmp_path, owner=f"owner-{index}").list()) for index in range(3)) == 160
    assert _schema_state(tmp_path) == ([1, 2], "wal")


# --- concurrent processes ----------------------------------------------------------

_CHILD = """
import sys, time
from pathlib import Path
from forge.providers.models import ChatMessage
from forge.sessions import SessionStore

root, owner, start_at, rounds = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
time.sleep(max(0.0, start_at - time.time()))  # start every process together
exchange = [ChatMessage(role="user", content="q"), ChatMessage(role="assistant", content="a")]
for _ in range(rounds):
    store = SessionStore(root, owner=owner)
    session_id = store.create("chat").id
    store.append_exchange(session_id, exchange, "generation", {"done": True})
    store.list()
    store.get(session_id)
"""


def _run_processes(root: Path, processes: int, rounds: int) -> list[subprocess.CompletedProcess]:
    start_at = time.time() + 3.0
    children = [
        subprocess.Popen(
            [sys.executable, "-c", _CHILD, str(root), f"owner-{index}", str(start_at), str(rounds)],
            cwd=BACKEND,
            env={**os.environ, "PYTHONPATH": str(BACKEND / "src")},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(processes)
    ]
    results = []
    for child in children:
        stdout, stderr = child.communicate(timeout=180)
        results.append(subprocess.CompletedProcess(child.args, child.returncode, stdout, stderr))
    return results


def _assert_processes_succeeded(root: Path, results, processes: int, rounds: int) -> None:
    failures = [result.stderr[-2000:] for result in results if result.returncode != 0]
    assert failures == []
    for index in range(processes):
        assert len(SessionStore(root, owner=f"owner-{index}").list()) == rounds
    assert _schema_state(root) == ([1, 2], "wal")


def test_processes_initializing_and_using_a_fresh_database_do_not_fail(tmp_path: Path) -> None:
    results = _run_processes(tmp_path, processes=6, rounds=15)

    _assert_processes_succeeded(tmp_path, results, processes=6, rounds=15)


def test_processes_migrating_a_legacy_database_together_do_not_fail(tmp_path: Path) -> None:
    database = _database(tmp_path)
    database.parent.mkdir()
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY);
        CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL,
                               created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT,
                            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                            role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE outcomes (id INTEGER PRIMARY KEY AUTOINCREMENT,
                               session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                               kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1);
        INSERT INTO sessions VALUES ('0123456789abcdef0123456789abcdef', 'old', 't', 't');
        """
    )
    connection.close()

    results = _run_processes(tmp_path, processes=6, rounds=10)

    _assert_processes_succeeded(tmp_path, results, processes=6, rounds=10)
    # The pre-ownership session was adopted by the local owner, exactly once.
    assert [summary.title for summary in SessionStore(tmp_path).list()] == ["old"]
