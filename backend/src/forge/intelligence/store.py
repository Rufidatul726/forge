from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from forge.config import forge_directory
from forge.intelligence.models import (
    DependencyRecord,
    ExtractedFileSymbols,
    ReferenceKind,
    ScannedFile,
    SymbolKind,
)
from forge.sqlite_support import enable_wal, is_corruption

logger = logging.getLogger("forge.intelligence.store")

SCHEMA_VERSION = 1


class _IntegrityCheckFailed(sqlite3.DatabaseError):
    """PRAGMA integrity_check reported damage."""


@dataclass(frozen=True)
class IndexStats:
    total_files: int
    total_symbols: int
    symbols_by_kind: dict[str, int]
    languages: dict[str, int]
    last_run_at: str | None
    last_run_status: str | None
    last_run_duration_ms: float = 0.0


@dataclass(frozen=True)
class SearchSymbolResult:
    name: str
    kind: str
    path: str
    line_number: int
    end_line_number: int
    parent_name: str | None
    signature: str | None
    docstring: str | None


RUN_LEASE_DIRECTORY = "index-runs"


def _acquire_run_lease(path: Path) -> sqlite3.Connection:
    """Hold SQLite's write lock on a per-run file for as long as the run lasts.

    The operating system drops the lock when the holder closes it or its
    process dies, so a held lease means the run's owner is still alive.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # A store probing this lease holds the lock briefly; wait for it.
    lease = sqlite3.connect(path, timeout=30.0, isolation_level=None, check_same_thread=False)
    try:
        lease.execute("BEGIN IMMEDIATE")
    except BaseException:
        lease.close()
        raise
    return lease


def _run_lease_is_held(path: Path) -> bool:
    if not path.is_file():
        return False  # never leased (an older Forge) or already released
    probe = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        probe.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError:
        return True
    else:
        probe.execute("ROLLBACK")
        return False
    finally:
        probe.close()


def _remove_lease_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:  # held open elsewhere (Windows); harmless, it is only a lock file
        pass


class IndexStore:
    """Versioned SQLite store for persistent repository intelligence."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.db_path = forge_directory(self.workspace_root) / "index.sqlite3"
        self._leases: dict[int, sqlite3.Connection] = {}
        self._leases_lock = threading.Lock()
        self._initialize()

    def _lease_path(self, run_id: int) -> Path:
        # Outside the index.sqlite3* names, so recreating a damaged index
        # never deletes the lease of a run that is still going.
        return self.db_path.parent / RUN_LEASE_DIRECTORY / f"{run_id}.lock"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            return conn
        except Exception:
            conn.close()
            raise

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._prepare()
        except sqlite3.DatabaseError as exc:
            # Only damage justifies discarding the index. Lock contention and
            # other errors propagate: wiping the files then would destroy a
            # healthy index under connections other threads still hold.
            if not (isinstance(exc, _IntegrityCheckFailed) or is_corruption(exc)):
                raise
            logger.warning("Corrupted index database detected (%s). Recreating fresh index.", exc)
            self._wipe_database_files()
            self._prepare()

    def _prepare(self) -> None:
        with self._session() as conn:
            # The journal mode is stored in the file, so this switches it
            # once; later calls only read it.
            enable_wal(conn)
            check = conn.execute("PRAGMA integrity_check;").fetchone()
            if not check or check[0] != "ok":
                raise _IntegrityCheckFailed(f"Integrity check failed: {check}")
            self._apply_migrations(conn)
        self._recover_interrupted_runs()

    def _wipe_database_files(self) -> None:
        for p in self.db_path.parent.glob("index.sqlite3*"):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS repositories (
                id TEXT PRIMARY KEY,
                root_path TEXT NOT NULL,
                last_indexed_at TEXT NOT NULL,
                commit_sha TEXT
            );

            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                relative_path TEXT NOT NULL,
                language TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,
                mtime REAL NOT NULL,
                is_test INTEGER NOT NULL DEFAULT 0,
                is_deleted INTEGER NOT NULL DEFAULT 0,
                UNIQUE(repo_id, relative_path)
            );

            CREATE TABLE IF NOT EXISTS symbols (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                end_line_number INTEGER NOT NULL,
                parent_name TEXT,
                signature TEXT,
                docstring TEXT
            );

            CREATE TABLE IF NOT EXISTS imports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                module TEXT NOT NULL,
                imported_names TEXT NOT NULL,
                alias TEXT,
                line_number INTEGER NOT NULL,
                is_relative INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS references_index (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                symbol_name TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                kind TEXT NOT NULL,
                target_path TEXT,
                target_symbol_name TEXT,
                is_resolved INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS dependencies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                ecosystem TEXT NOT NULL,
                name TEXT NOT NULL,
                version_constraint TEXT,
                scope TEXT NOT NULL,
                source_file TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS index_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id TEXT NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                status TEXT NOT NULL,
                files_indexed INTEGER NOT NULL DEFAULT 0,
                files_removed INTEGER NOT NULL DEFAULT 0,
                duration_ms REAL NOT NULL DEFAULT 0.0,
                error_message TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_files_path ON files(repo_id, relative_path);
            CREATE INDEX IF NOT EXISTS idx_files_hash ON files(content_sha256);
            CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
            CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_id);
            CREATE INDEX IF NOT EXISTS idx_imports_file ON imports(file_id);
            CREATE INDEX IF NOT EXISTS idx_imports_module ON imports(module);
            CREATE INDEX IF NOT EXISTS idx_refs_file ON references_index(file_id);
            CREATE INDEX IF NOT EXISTS idx_refs_symbol ON references_index(symbol_name);
            CREATE INDEX IF NOT EXISTS idx_deps_repo ON dependencies(repo_id);
            """
        )
        # OR IGNORE: concurrent initializers may both find the row missing.
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (SCHEMA_VERSION, _now_iso()),
        )

    def _recover_interrupted_runs(self) -> None:
        """Mark runs whose owner has gone as interrupted; leave live runs alone.

        Every store construction runs this, and the API constructs one per
        request, so a run being indexed by another thread or process must
        keep its status. Only a run whose lease nobody holds is interrupted.
        """
        with closing(self._connect()) as conn:
            running = [row[0] for row in conn.execute("SELECT id FROM index_runs WHERE status = 'running'")]
            for run_id in running:
                lease_path = self._lease_path(run_id)
                # Probe with no transaction open here, so an owner finishing
                # its run is never left waiting on this store.
                if _run_lease_is_held(lease_path):
                    continue
                # status = 'running' again: the owner may have finished since the SELECT.
                with conn:
                    conn.execute(
                        "UPDATE index_runs SET status = 'interrupted', completed_at = ? "
                        "WHERE id = ? AND status = 'running'",
                        (_now_iso(), run_id),
                    )
                _remove_lease_file(lease_path)

    def get_repo_id(self) -> str:
        return str(self.workspace_root)

    def ensure_repository(self, conn: sqlite3.Connection, commit_sha: str | None = None) -> None:
        repo_id = self.get_repo_id()
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO repositories (id, root_path, last_indexed_at, commit_sha)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                last_indexed_at = excluded.last_indexed_at,
                commit_sha = coalesce(excluded.commit_sha, repositories.commit_sha)
            """,
            (repo_id, str(self.workspace_root), now, commit_sha),
        )

    def start_run(self) -> int:
        repo_id = self.get_repo_id()
        now = _now_iso()
        with self._session() as conn:
            self.ensure_repository(conn)
            cur = conn.execute(
                "INSERT INTO index_runs (repo_id, started_at, status) VALUES (?, ?, 'running')",
                (repo_id, now),
            )
            run_id = cur.lastrowid
            # Lease before the row commits, so no store ever sees this run
            # running without a held lease. A failure here rolls the row back.
            lease = _acquire_run_lease(self._lease_path(run_id))
            with self._leases_lock:
                self._leases[run_id] = lease
        return run_id

    def finish_run(
        self,
        run_id: int,
        *,
        status: str = "completed",
        files_indexed: int = 0,
        files_removed: int = 0,
        duration_ms: float = 0.0,
        error_message: str | None = None,
    ) -> None:
        try:
            with self._session() as conn:
                conn.execute(
                    """
                    UPDATE index_runs
                    SET completed_at = ?, status = ?, files_indexed = ?, files_removed = ?,
                        duration_ms = ?, error_message = ?
                    WHERE id = ?
                    """,
                    (_now_iso(), status, files_indexed, files_removed, duration_ms, error_message, run_id),
                )
        finally:
            # Release only after the final status is stored: a store that
            # finds the lease free then sees the run is no longer running.
            self._release_lease(run_id)

    def _release_lease(self, run_id: int) -> None:
        with self._leases_lock:
            lease = self._leases.pop(run_id, None)
        if lease is None:
            return
        lease.close()
        _remove_lease_file(self._lease_path(run_id))

    def get_existing_files(self) -> dict[str, tuple[int, str, float]]:
        """Return relative_path -> (file_id, content_sha256, mtime)."""
        repo_id = self.get_repo_id()
        with self._session() as conn:
            rows = conn.execute(
                "SELECT id, relative_path, content_sha256, mtime FROM files WHERE repo_id = ? AND is_deleted = 0",
                (repo_id,),
            ).fetchall()
            return {row["relative_path"]: (row["id"], row["content_sha256"], row["mtime"]) for row in rows}

    def clear_index(self) -> None:
        repo_id = self.get_repo_id()
        with self._session() as conn:
            conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
            conn.execute("DELETE FROM dependencies WHERE repo_id = ?", (repo_id,))

    def remove_files(self, paths: list[str]) -> None:
        if not paths:
            return
        repo_id = self.get_repo_id()
        with self._session() as conn:
            for p in paths:
                conn.execute("DELETE FROM files WHERE repo_id = ? AND relative_path = ?", (repo_id, p))

    def update_file_index(
        self,
        scanned: ScannedFile,
        extracted: ExtractedFileSymbols | None,
    ) -> None:
        repo_id = self.get_repo_id()
        with self._session() as conn:
            # Upsert file record
            conn.execute(
                """
                INSERT INTO files (repo_id, relative_path, language, size_bytes, content_sha256, mtime, is_test, is_deleted)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(repo_id, relative_path) DO UPDATE SET
                    language = excluded.language,
                    size_bytes = excluded.size_bytes,
                    content_sha256 = excluded.content_sha256,
                    mtime = excluded.mtime,
                    is_test = excluded.is_test,
                    is_deleted = 0
                """,
                (
                    repo_id,
                    scanned.relative_path,
                    scanned.language,
                    scanned.size_bytes,
                    scanned.content_sha256,
                    scanned.mtime,
                    1 if scanned.is_test else 0,
                ),
            )
            # Get file id
            file_row = conn.execute(
                "SELECT id FROM files WHERE repo_id = ? AND relative_path = ?",
                (repo_id, scanned.relative_path),
            ).fetchone()
            if not file_row:
                return
            file_id = file_row["id"]

            # Remove previous symbols/imports/references for this file
            conn.execute("DELETE FROM symbols WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM imports WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM references_index WHERE file_id = ?", (file_id,))

            if extracted:
                # Insert symbols
                for sym in extracted.symbols:
                    conn.execute(
                        """
                        INSERT INTO symbols (file_id, name, kind, line_number, end_line_number, parent_name, signature, docstring)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            file_id,
                            sym.name,
                            sym.kind.value if isinstance(sym.kind, SymbolKind) else str(sym.kind),
                            sym.line_number,
                            sym.end_line_number,
                            sym.parent_name,
                            sym.signature,
                            sym.docstring,
                        ),
                    )

                # Insert imports
                for imp in extracted.imports:
                    conn.execute(
                        """
                        INSERT INTO imports (file_id, module, imported_names, alias, line_number, is_relative)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            file_id,
                            imp.module,
                            json.dumps(imp.imported_names),
                            imp.alias,
                            imp.line_number,
                            1 if imp.is_relative else 0,
                        ),
                    )

                # Insert references
                for ref in extracted.references:
                    conn.execute(
                        """
                        INSERT INTO references_index (file_id, symbol_name, line_number, kind, target_path, target_symbol_name, is_resolved)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            file_id,
                            ref.symbol_name,
                            ref.line_number,
                            ref.kind.value if isinstance(ref.kind, ReferenceKind) else str(ref.kind),
                            ref.target_path,
                            ref.target_symbol_name,
                            1 if ref.is_resolved else 0,
                        ),
                    )

    def record_dependencies(self, dependencies: list[DependencyRecord]) -> None:
        repo_id = self.get_repo_id()
        with self._session() as conn:
            conn.execute("DELETE FROM dependencies WHERE repo_id = ?", (repo_id,))
            for dep in dependencies:
                conn.execute(
                    """
                    INSERT INTO dependencies (repo_id, ecosystem, name, version_constraint, scope, source_file)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (repo_id, dep.ecosystem, dep.name, dep.version_constraint, dep.scope, dep.source_file),
                )

    def search_symbols(self, query: str, *, limit: int = 50) -> list[SearchSymbolResult]:
        repo_id = self.get_repo_id()
        pattern = f"%{query}%"
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT symbols.name, symbols.kind, files.relative_path, symbols.line_number,
                       symbols.end_line_number, symbols.parent_name, symbols.signature, symbols.docstring
                FROM symbols
                JOIN files ON files.id = symbols.file_id
                WHERE files.repo_id = ? AND files.is_deleted = 0 AND symbols.name LIKE ?
                ORDER BY
                    CASE WHEN symbols.name = ? THEN 1
                         WHEN symbols.name LIKE ? THEN 2
                         ELSE 3 END,
                    symbols.name ASC
                LIMIT ?
                """,
                (repo_id, pattern, query, f"{query}%", limit),
            ).fetchall()
            return [
                SearchSymbolResult(
                    name=r["name"],
                    kind=r["kind"],
                    path=r["relative_path"],
                    line_number=r["line_number"],
                    end_line_number=r["end_line_number"],
                    parent_name=r["parent_name"],
                    signature=r["signature"],
                    docstring=r["docstring"],
                )
                for r in rows
            ]

    def find_references(self, symbol_name: str, *, limit: int = 100) -> list[dict[str, Any]]:
        repo_id = self.get_repo_id()
        with self._session() as conn:
            rows = conn.execute(
                """
                SELECT references_index.symbol_name, references_index.line_number,
                       references_index.kind, references_index.target_path,
                       references_index.target_symbol_name, references_index.is_resolved,
                       files.relative_path AS source_path
                FROM references_index
                JOIN files ON files.id = references_index.file_id
                WHERE files.repo_id = ? AND files.is_deleted = 0 AND references_index.symbol_name = ?
                ORDER BY references_index.is_resolved DESC, files.relative_path ASC
                LIMIT ?
                """,
                (repo_id, symbol_name, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> IndexStats:
        repo_id = self.get_repo_id()
        with self._session() as conn:
            total_files = conn.execute(
                "SELECT COUNT(*) FROM files WHERE repo_id = ? AND is_deleted = 0",
                (repo_id,),
            ).fetchone()[0]

            total_symbols = conn.execute(
                """
                SELECT COUNT(*) FROM symbols
                JOIN files ON files.id = symbols.file_id
                WHERE files.repo_id = ? AND files.is_deleted = 0
                """,
                (repo_id,),
            ).fetchone()[0]

            kind_rows = conn.execute(
                """
                SELECT symbols.kind, COUNT(*) AS count
                FROM symbols
                JOIN files ON files.id = symbols.file_id
                WHERE files.repo_id = ? AND files.is_deleted = 0
                GROUP BY symbols.kind
                ORDER BY count DESC
                """,
                (repo_id,),
            ).fetchall()
            symbols_by_kind = {r["kind"]: r["count"] for r in kind_rows}

            lang_rows = conn.execute(
                """
                SELECT language, COUNT(*) AS count
                FROM files
                WHERE repo_id = ? AND is_deleted = 0
                GROUP BY language
                ORDER BY count DESC
                """,
                (repo_id,),
            ).fetchall()
            languages = {r["language"]: r["count"] for r in lang_rows}

            last_run = conn.execute(
                """
                SELECT started_at, status, duration_ms
                FROM index_runs
                WHERE repo_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (repo_id,),
            ).fetchone()

            return IndexStats(
                total_files=total_files,
                total_symbols=total_symbols,
                symbols_by_kind=symbols_by_kind,
                languages=languages,
                last_run_at=last_run["started_at"] if last_run else None,
                last_run_status=last_run["status"] if last_run else None,
                last_run_duration_ms=last_run["duration_ms"] if last_run else 0.0,
            )


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()
