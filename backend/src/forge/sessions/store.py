from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from forge.config import LOCAL_OWNER, forge_directory
from forge.providers.models import ChatMessage
from forge.sqlite_support import enable_wal


_INITIALIZATION_LOCK = Lock()
_CURRENT_SCHEMA_VERSION = 2
# Databases this process has already brought to the current schema.
_READY_DATABASES: set[Path] = set()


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
        # After the first call in this process (normally at API startup) this
        # is a file check: request paths run no schema work.
        _ensure_schema(self._database_path)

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
        *,
        additional_outcomes: Sequence[tuple[str, dict[str, object]]] = (),
    ) -> None:
        """Persist one exchange: its turns, its outcomes and the timestamp, or nothing.

        Ownership is checked and every turn and outcome is written in one
        transaction. Outcomes are validated and encoded before it starts, and
        any failure inside it rolls the whole exchange back, so a stored
        conversation never lacks the outcome records that describe it.
        """
        if not messages:
            raise ValueError("An exchange must contain at least one message")
        outcomes = [(kind, payload), *additional_outcomes]
        for outcome_kind, _ in outcomes:
            if not outcome_kind or len(outcome_kind) > 80:
                raise ValueError("Outcome kind must contain between 1 and 80 characters")
        encoded_outcomes = [
            (outcome_kind, json.dumps(outcome_payload, separators=(",", ":"), ensure_ascii=False))
            for outcome_kind, outcome_payload in outcomes
        ]
        now = _timestamp()
        with self._connect() as connection:
            self._summary(connection, session_id)
            connection.executemany(
                "INSERT INTO turns (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, message.role, message.content, now) for message in messages],
            )
            connection.executemany(
                "INSERT INTO outcomes (session_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, outcome_kind, encoded, now) for outcome_kind, encoded in encoded_outcomes],
            )
            self._touch(connection, session_id, now)

    def delete(self, session_id: str) -> None:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM sessions WHERE id = ? AND owner = ?", (session_id, self._owner)
            )
            if result.rowcount != 1:
                raise SessionNotFoundError("Session does not exist")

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


def initialize_session_database(workspace_root: Path) -> Path:
    """Create or migrate the workspace's session database; return its path.

    Call it once at startup. It is safe to run from several processes at
    once, and SessionStore calls it lazily for any database not yet prepared
    in this process.
    """
    database_path = forge_directory(workspace_root.expanduser().resolve(strict=True)) / "sessions.sqlite3"
    _ensure_schema(database_path)
    return database_path


def _ensure_schema(database_path: Path) -> None:
    if database_path in _READY_DATABASES and database_path.is_file():
        return
    with _INITIALIZATION_LOCK:
        if database_path in _READY_DATABASES and database_path.is_file():
            return
        database_path.parent.mkdir(parents=True, exist_ok=True)
        _migrate(database_path)
        _READY_DATABASES.add(database_path)


_SCHEMA_V1 = (
    "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL DEFAULT 'local',
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS outcomes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    "INSERT OR IGNORE INTO schema_migrations (version) VALUES (1)",
)


def _schema_version(connection: sqlite3.Connection) -> int:
    try:
        row = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    except sqlite3.OperationalError:  # no schema_migrations table yet
        return 0
    return int(row[0]) if row is not None and row[0] is not None else 0


def _migrate(database_path: Path) -> None:
    """Bring the database to the current schema in one write transaction.

    BEGIN IMMEDIATE takes SQLite's write lock, which every process honours,
    so concurrent initializers run one at a time; each rechecks the version
    under the lock and the losers find nothing left to do. SQLite DDL is
    transactional, so a failure leaves the previous schema intact.
    """
    connection = sqlite3.connect(database_path, timeout=30.0, isolation_level=None)
    try:
        connection.execute("PRAGMA busy_timeout = 30000")
        # WAL lets readers proceed while one request writes. Switch before
        # the schema transaction, so no process uses the store in rollback
        # mode; enable_wal retries the lock contention busy_timeout misses.
        enable_wal(connection)
        if _schema_version(connection) < _CURRENT_SCHEMA_VERSION:
            connection.execute("BEGIN IMMEDIATE")
            try:
                version = _schema_version(connection)
                if version < 1:
                    for statement in _SCHEMA_V1:
                        connection.execute(statement)
                if version < 2:
                    _migrate_to_owned_sessions(connection)
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
    finally:
        connection.close()


def _migrate_to_owned_sessions(connection: sqlite3.Connection) -> None:
    """Version 2: add per-owner scoping and the indexes its queries need.

    Sessions created before ownership existed belong to LOCAL_OWNER, the
    workspace operator who could already see every session.
    """
    columns = {row[1] for row in connection.execute("PRAGMA table_info(sessions)")}
    if "owner" not in columns:
        connection.execute(f"ALTER TABLE sessions ADD COLUMN owner TEXT NOT NULL DEFAULT '{LOCAL_OWNER}'")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated ON sessions(owner, updated_at)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_session ON outcomes(session_id)")
    connection.execute("INSERT OR IGNORE INTO schema_migrations (version) VALUES (2)")


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()
