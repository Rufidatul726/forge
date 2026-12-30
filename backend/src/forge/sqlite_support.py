"""SQLite helpers shared by Forge's local stores."""

from __future__ import annotations

import logging
import random
import sqlite3
import time

logger = logging.getLogger("forge.sqlite")

WAL_SWITCH_TIMEOUT_SECONDS = 30.0
_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})
_CORRUPTION_CODES = frozenset({sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB})


def _primary_code(exc: sqlite3.Error) -> int:
    # Extended result codes keep the primary code in the low byte.
    return (getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF


def is_busy(exc: sqlite3.Error) -> bool:
    """Whether the error is lock contention: transient, and never a reason to discard data."""
    return _primary_code(exc) in _BUSY_CODES


def is_corruption(exc: sqlite3.Error) -> bool:
    """Whether SQLite reported the file itself as damaged or as not a database."""
    return _primary_code(exc) in _CORRUPTION_CODES


def enable_wal(connection: sqlite3.Connection, *, timeout: float = WAL_SWITCH_TIMEOUT_SECONDS) -> str:
    """Put the database in WAL mode, retrying while other connections hold locks.

    Changing the journal mode needs an exclusive lock. When another connection
    holds the write lock, SQLite returns SQLITE_BUSY at once instead of calling
    the busy handler, because waiting could deadlock, so busy_timeout does not
    cover this statement. The mode is stored in the file: once any connection
    has switched it, the check below finds it set without taking a lock.

    Returns the resulting mode. A database that cannot use WAL (for example
    on a filesystem without shared memory) keeps its mode; that is not an error.
    The connection must not be inside a transaction.
    """
    deadline = time.monotonic() + timeout
    delay = 0.005
    while True:
        try:
            mode = str(connection.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            if mode != "wal":
                mode = str(connection.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
            if mode != "wal":
                logger.debug("SQLite kept journal mode %s; WAL is not available here.", mode)
            return mode
        except sqlite3.OperationalError as exc:
            if not is_busy(exc) or time.monotonic() >= deadline:
                raise
        # Jitter keeps several initializers from retrying in lockstep.
        time.sleep(delay * (0.5 + random.random()))
        delay = min(delay * 2, 0.25)
