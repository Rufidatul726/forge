from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from forge.config import LOCAL_OWNER, forge_directory
from forge.providers.models import ChatMessage


_INITIALIZATION_LOCK = Lock()
_CURRENT_SCHEMA_VERSION = 2


class SessionError(Exception):
    """Base error for session persistence."""


class SessionNotFoundError(SessionError):
    """The requested session does not exist."""


@dataclass(frozen=True)
class SessionSummary:
    id: str
    title: str
    created_at: str
    updated_at: str
    turn_count: int


@dataclass(frozen=True)
class StoredTurn:
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class StoredOutcome:
    kind: str
    payload: dict[str, object]
    created_at: str


@dataclass(frozen=True)
class Session:
    summary: SessionSummary
    turns: list[StoredTurn]
    outcomes: list[StoredOutcome]


class SessionStore:
    """SQLite-backed sessions scoped to one explicit workspace and one owner.

    Every read and write is limited to sessions belonging to ``owner``; another
    owner's session behaves exactly like a missing one. The CLI and API-key
    callers share ``LOCAL_OWNER``; each OIDC user has their own owner.
    """

    def __init__(self, workspace_root: Path, *, owner: str = LOCAL_OWNER) -> None:
        if not owner or len(owner) > 512:
            raise ValueError("Session owner must contain between 1 and 512 characters")
        self._workspace_root = workspace_root.expanduser().resolve(strict=True)
        if not self._workspace_root.is_dir():
            raise ValueError("Session workspace root must be a directory")
        self._owner = owner
        self._database_path = forge_directory(self._workspace_root) / "sessions.sqlite3"
        self._initialize()

    def create(self, title: str = "New session") -> SessionSummary:
        normalized_title = title.strip()
        if not normalized_title or len(normalized_title) > 120:
            raise ValueError("Session title must contain between 1 and 120 characters")
        session_id = uuid4().hex
        now = _timestamp()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO sessions (id, owner, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, self._owner, normalized_title, now, now),
            )
        return SessionSummary(session_id, normalized_title, now, now, 0)

    def list(self, *, limit: int = 100) -> list[SessionSummary]:
        if not 1 <= limit <= 100:
            raise ValueError("Session list limit must be between 1 and 100")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT sessions.id, sessions.title, sessions.created_at, sessions.updated_at,
                       COUNT(turns.id) AS turn_count
                FROM sessions
                LEFT JOIN turns ON turns.session_id = sessions.id
                WHERE sessions.owner = ?
                GROUP BY sessions.id
                ORDER BY sessions.updated_at DESC
                LIMIT ?
                """,
                (self._owner, limit),
            ).fetchall()
        return [SessionSummary(**dict(row)) for row in rows]

    def require(self, session_id: str) -> SessionSummary:
        """Confirm the owner's session exists without reading its turns.

        Raises SessionNotFoundError for a missing session or another owner's.
        """
        with self._connect() as connection:
            return self._summary(connection, session_id)

    def get(self, session_id: str) -> Session:
        with self._connect() as connection:
            summary = self._summary(connection, session_id)
            # _summary has verified ownership, so child rows can be read by session id.
            turns = [
                StoredTurn(**dict(row))
                for row in connection.execute(
                    "SELECT role, content, created_at FROM turns WHERE session_id = ? ORDER BY id",
                    (session_id,),
                )
            ]
            outcomes = [
                StoredOutcome(
                    kind=row["kind"],
                    payload=json.loads(row["payload"]),
                    created_at=row["created_at"],
                )
                for row in connection.execute(
                    "SELECT kind, payload, created_at FROM outcomes WHERE session_id = ? ORDER BY id",
                    (session_id,),
                )
            ]
        return Session(summary=summary, turns=turns, outcomes=outcomes)

    def append_turns(self, session_id: str, messages: list[ChatMessage]) -> None:
        if not messages:
            return
        now = _timestamp()
        with self._connect() as connection:
            self._summary(connection, session_id)
            connection.executemany(
                "INSERT INTO turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, message.role, message.content, now) for message in messages],
            )
            self._touch(connection, session_id, now)

    def append_outcome(self, session_id: str, kind: str, payload: dict[str, object]) -> None:
        if not kind or len(kind) > 80:
            raise ValueError("Outcome kind must contain between 1 and 80 characters")
        encoded_payload = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        now = _timestamp()
        with self._connect() as connection:
            self._summary(connection, session_id)
            connection.execute(
                "INSERT INTO outcomes (session_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                (session_id, kind, encoded_payload, now),
            )
            self._touch(connection, session_id, now)

    def append_exchange(
        self,
        session_id: str,
        messages: list[ChatMessage],
        kind: str,
        payload: dict[str, object],
    ) -> None:
        """Atomically persist a conversation exchange and its outcome."""
        if not messages:
            raise ValueError("An exchange must contain at least one message")
        if not kind or len(kind) > 80:
            raise ValueError("Outcome kind must contain between 1 and 80 characters")
        encoded_payload = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        now = _timestamp()
        with self._connect() as connection:
            self._summary(connection, session_id)
            connection.executemany(
                "INSERT INTO turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, message.role, message.content, now) for message in messages],
            )
            connection.execute(
                "INSERT INTO outcomes (session_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                (session_id, kind, encoded_payload, now),
            )
            self._touch(connection, session_id, now)

    def delete(self, session_id: str) -> None:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM sessions WHERE id = ? AND owner = ?", (session_id, self._owner)
            )
            if result.rowcount != 1:
                raise SessionNotFoundError("Session does not exist")

    def _initialize(self) -> None:
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        if self._schema_is_current():
            return
        # Avoid request-path DDL after the first initialization in this
        # process. Repeat the read-only check inside the lock so concurrent
        # constructors do not all attempt migrations.
        with _INITIALIZATION_LOCK:
            if self._schema_is_current():
                return
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY);
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        owner TEXT NOT NULL DEFAULT 'local',
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS turns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS outcomes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                        kind TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    INSERT OR IGNORE INTO schema_migrations (version) VALUES (1);
                    """
                )
            self._migrate_to_owned_sessions()

    def _schema_is_current(self) -> bool:
        """Check schema readiness without taking a database write lock."""
        if not self._database_path.is_file():
            return False
        try:
            connection = sqlite3.connect(
                f"{self._database_path.resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=30.0,
            )
            try:
                row = connection.execute(
                    "SELECT MAX(version) FROM schema_migrations"
                ).fetchone()
                return row is not None and row[0] is not None and row[0] >= _CURRENT_SCHEMA_VERSION
            finally:
                connection.close()
        except sqlite3.DatabaseError:
            return False

    def _migrate_to_owned_sessions(self) -> None:
        """Version 2: add per-owner scoping and the indexes its queries need.

        Sessions created before ownership existed belong to LOCAL_OWNER, the
        workspace operator who could already see every session.
        """
        connection = sqlite3.connect(self._database_path, timeout=30.0, isolation_level=None)
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(sessions)")}
                if "owner" not in columns:
                    connection.execute(
                        "ALTER TABLE sessions ADD COLUMN owner TEXT NOT NULL DEFAULT "
                        f"'{LOCAL_OWNER}'"
                    )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated "
                    "ON sessions(owner, updated_at)"
                )
                connection.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id)")
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_outcomes_session ON outcomes(session_id)"
                )
                connection.execute("INSERT OR IGNORE INTO schema_migrations (version) VALUES (2)")
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection for one transaction, then close it.

        sqlite3's own context manager only commits or rolls back; without the
        explicit close every call left a file handle open until the garbage
        collector ran.
        """
        connection = sqlite3.connect(self._database_path, timeout=30.0)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 30000")
            with connection:
                yield connection
        finally:
            connection.close()

    def _summary(self, connection: sqlite3.Connection, session_id: str) -> SessionSummary:
        row = connection.execute(
            """
            SELECT sessions.id, sessions.title, sessions.created_at, sessions.updated_at,
                   COUNT(turns.id) AS turn_count
            FROM sessions
            LEFT JOIN turns ON turns.session_id = sessions.id
            WHERE sessions.id = ? AND sessions.owner = ?
            GROUP BY sessions.id
            """,
            (session_id, self._owner),
        ).fetchone()
        if row is None:
            raise SessionNotFoundError("Session does not exist")
        return SessionSummary(**dict(row))

    def _touch(self, connection: sqlite3.Connection, session_id: str, timestamp: str) -> None:
        connection.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ? AND owner = ?",
            (timestamp, session_id, self._owner),
        )


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()
