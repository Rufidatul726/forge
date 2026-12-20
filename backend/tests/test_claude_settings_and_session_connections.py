"""Regression tests for audit findings L-8 and L-9.

L-8: the .claude directory (Claude Code settings, including the personal
settings.local.json) was readable, listable and searchable by the agent.
L-9: the session store opened a SQLite connection per call and never closed it.
"""

from __future__ import annotations

import sqlite3

import pytest

from forge.context.workspace import Workspace, WorkspacePathError
from forge.providers.models import ChatMessage
from forge.sessions.store import SessionStore

SECRET = "forge-test-claude-setting-marker"


def _workspace_with_claude_settings(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.local.json").write_text(
        '{"env": {"TOKEN": "' + SECRET + '"}}', encoding="utf-8"
    )
    (tmp_path / "main.py").write_text(f"# {SECRET} is mentioned here too\n", encoding="utf-8")
    return Workspace(tmp_path)


def test_claude_settings_cannot_be_read(tmp_path):
    workspace = _workspace_with_claude_settings(tmp_path)

    with pytest.raises(WorkspacePathError):
        workspace.read_text(".claude/settings.local.json")


def test_claude_settings_are_not_listed_or_searched(tmp_path):
    workspace = _workspace_with_claude_settings(tmp_path)

    listed = workspace.list_files().paths
    assert "main.py" in listed
    assert not any(path.startswith(".claude") for path in listed)

    matches = workspace.search_text(SECRET).matches
    assert [match.path for match in matches] == ["main.py"]


class _TrackedConnection(sqlite3.Connection):
    opened: list[_TrackedConnection] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.was_closed = False
        _TrackedConnection.opened.append(self)

    def close(self):
        self.was_closed = True
        super().close()


@pytest.fixture
def tracked_connections(monkeypatch):
    real_connect = sqlite3.connect
    _TrackedConnection.opened = []

    def connect(*args, **kwargs):
        kwargs.setdefault("factory", _TrackedConnection)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    yield _TrackedConnection.opened
    for connection in _TrackedConnection.opened:
        if not connection.was_closed:
            connection.close()


def test_session_store_closes_every_connection(tmp_path, tracked_connections):
    store = SessionStore(tmp_path)
    summary = store.create("Closed connections")
    store.append_turns(
        summary.id,
        [ChatMessage(role="user", content="hi"), ChatMessage(role="assistant", content="hello")],
    )
    store.append_outcome(summary.id, "note", {"ok": True})
    assert store.get(summary.id).turns
    assert store.list()

    assert len(tracked_connections) >= 6
    assert [c for c in tracked_connections if not c.was_closed] == []


def test_session_store_closes_and_rolls_back_on_error(tmp_path, tracked_connections):
    store = SessionStore(tmp_path)
    summary = store.create("Rollback")
    tracked_connections.clear()

    with pytest.raises(sqlite3.Error), store._connect() as connection:
        connection.execute(
            "INSERT INTO turns (session_id, role, content, created_at) VALUES (?, 'user', 'x', 'now')",
            (summary.id,),
        )
        connection.execute("SELECT * FROM no_such_table")

    assert tracked_connections and all(c.was_closed for c in tracked_connections)
    assert store.get(summary.id).turns == []
