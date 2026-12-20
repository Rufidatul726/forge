from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from forge.config import LOCAL_OWNER, forge_directory
from forge.research.models import (
    Citation,
    EvidenceExcerpt,
    FindingKind,
    ResearchFinding,
    ResearchQuery,
    ResearchReport,
    ResearchSource,
    ResearchStatus,
    has_verified_content,
)

logger = logging.getLogger("forge.research.storage")

CURRENT_SCHEMA_VERSION = 5

SENSITIVE_URL_PARAMS = {
    "api_key",
    "apikey",
    "access_token",
    "token",
    "secret",
    "auth",
    "password",
    "key",
}


def sanitize_url_credentials(url: str) -> str:
    """Strip embedded credentials and sensitive auth query params from stored URLs."""
    if not url:
        return ""
    parsed = urlsplit(url.strip())
    netloc = parsed.netloc.split("@")[-1]
    filtered_params = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in SENSITIVE_URL_PARAMS
    ]
    return urlunsplit((parsed.scheme, netloc, parsed.path, urlencode(filtered_params), parsed.fragment))


class ResearchStorageError(Exception):
    """Base error for research storage operations."""


def is_database_corrupted(db_path: Path) -> bool:
    """Check whether a SQLite database file is corrupted via PRAGMA integrity_check."""
    if not db_path.exists():
        return False
    # SQLite may rebuild SHM even in read-only mode. A malformed header
    # already confirms corruption without touching either sidecar.
    with db_path.open("rb") as database:
        header = database.read(16)
    if header and header != b"SQLite format 3\x00":
        return True
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        try:
            cur = conn.execute("PRAGMA integrity_check;")
            row = cur.fetchone()
            return not (row and row[0] == "ok")
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        if _corruption_error(exc):
            return True
        raise


def _corruption_error(exc: sqlite3.DatabaseError) -> bool:
    # Extended SQLite result codes preserve the primary code in the low byte.
    return (getattr(exc, "sqlite_errorcode", 0) & 0xFF) in {
        sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
    }


@contextmanager
def _database_guard(db_path: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Serialize Forge connections and recovery across threads and processes."""
    lock_path = db_path.with_name(f"{db_path.name}.lock.sqlite3")
    lock = sqlite3.connect(lock_path, timeout=timeout, isolation_level=None)
    try:
        lock.execute("BEGIN IMMEDIATE")
        yield
    finally:
        lock.close()


@contextmanager
def research_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    with _database_guard(db_path):
        conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=15000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
        finally:
            conn.close()


def _apply_migration_v1(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_queries (
            id TEXT PRIMARY KEY,
            query_text TEXT NOT NULL,
            limit_val INTEGER NOT NULL,
            domain_restrictions TEXT NOT NULL,
            recency TEXT,
            package TEXT,
            version TEXT,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_sources (
            id TEXT PRIMARY KEY,
            canonical_url TEXT NOT NULL,
            original_url TEXT NOT NULL,
            page_title TEXT NOT NULL,
            domain TEXT NOT NULL,
            publication_date TEXT,
            retrieval_timestamp TEXT NOT NULL,
            content_type TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            retrieval_status TEXT NOT NULL,
            search_rank INTEGER,
            relevance_score REAL NOT NULL,
            source_type TEXT NOT NULL,
            extraction_warnings TEXT NOT NULL,
            ranking_signals TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_query_sources (
            query_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            rank_order INTEGER NOT NULL,
            PRIMARY KEY (query_id, source_id),
            FOREIGN KEY (query_id) REFERENCES research_queries(id) ON DELETE CASCADE,
            FOREIGN KEY (source_id) REFERENCES research_sources(id) ON DELETE CASCADE
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evidence_excerpts (
            id TEXT PRIMARY KEY,
            report_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            exact_text TEXT NOT NULL,
            section_heading TEXT,
            start_offset INTEGER,
            end_offset INTEGER,
            relevance_score REAL NOT NULL,
            relevance_reasons TEXT NOT NULL,
            supporting_claim TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS research_reports (
            id TEXT PRIMARY KEY,
            query_id TEXT NOT NULL,
            status TEXT NOT NULL,
            summary TEXT NOT NULL,
            verified_facts TEXT NOT NULL,
            inferences TEXT NOT NULL,
            recommendations TEXT NOT NULL,
            unverified_assumptions TEXT NOT NULL,
            unresolved_questions TEXT NOT NULL,
            conflicting_sources TEXT NOT NULL,
            warnings TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (query_id) REFERENCES research_queries(id) ON DELETE CASCADE
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS citations (
            id TEXT PRIMARY KEY,
            report_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            source_title TEXT NOT NULL,
            canonical_url TEXT NOT NULL,
            domain TEXT NOT NULL,
            retrieval_date TEXT NOT NULL,
            relevant_excerpt TEXT NOT NULL,
            section_heading TEXT,
            is_verified INTEGER NOT NULL,
            provenance_verified INTEGER NOT NULL DEFAULT 0,
            claim_support TEXT NOT NULL DEFAULT 'unverified',
            start_offset INTEGER,
            end_offset INTEGER,
            FOREIGN KEY (report_id) REFERENCES research_reports(id) ON DELETE CASCADE
        );
        """
    )
    conn.execute(
        "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (1, ?);",
        (datetime.now(UTC).isoformat(),),
    )


def init_store_schema(conn: sqlite3.Connection) -> None:
    """Apply ResearchStore schema migrations."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        """
    )
    cursor = conn.execute("SELECT MAX(version) FROM schema_migrations;")
    row = cursor.fetchone()
    current_version = row[0] if (row and row[0] is not None) else 0

    if current_version < 1:
        _apply_migration_v1(conn)
    if current_version < 2:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(research_sources)")}
        if "retrieval_http_status" not in columns:
            conn.execute("ALTER TABLE research_sources ADD COLUMN retrieval_http_status INTEGER;")
        if "retrieval_failure_category" not in columns:
            conn.execute("ALTER TABLE research_sources ADD COLUMN retrieval_failure_category TEXT;")
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (2, ?);",
            (datetime.now(UTC).isoformat(),),
        )
        current_version = 2
    if current_version < 3:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(research_query_sources)")}
        if "version_relevance" not in columns:
            conn.execute("ALTER TABLE research_query_sources ADD COLUMN version_relevance TEXT NOT NULL DEFAULT 'unknown';")
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (3, ?);",
            (datetime.now(UTC).isoformat(),),
        )
        current_version = 3
    if current_version < 4:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(research_query_sources)")}
        if "evidence_basis" not in columns:
            conn.execute("ALTER TABLE research_query_sources ADD COLUMN evidence_basis TEXT NOT NULL DEFAULT 'content_verified';")
        conn.execute("UPDATE research_query_sources SET evidence_basis = 'metadata_only' WHERE source_id IN (SELECT id FROM research_sources WHERE retrieval_status != 'success');")
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (4, ?);",
            (datetime.now(UTC).isoformat(),),
        )
        current_version = 4
    if current_version < 5:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(research_sources)")}
        if "retrieval_origin" not in columns:
            # Historical rows did not record whether their document was fetched
            # from the network or the cache.  Do not infer it from timestamps.
            conn.execute(
                "ALTER TABLE research_sources ADD COLUMN retrieval_origin TEXT NOT NULL DEFAULT 'unknown';"
            )
        conn.execute(
            "UPDATE research_sources SET retrieval_origin = 'unknown' "
            "WHERE retrieval_origin IS NULL OR retrieval_origin NOT IN ('network', 'cache', 'unknown');"
        )
        conn.execute(
            "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (5, ?);",
            (datetime.now(UTC).isoformat(),),
        )

    # Ensure start_offset and end_offset exist in citations table
    try:
        conn.execute("ALTER TABLE citations ADD COLUMN start_offset INTEGER;")
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("ALTER TABLE citations ADD COLUMN end_offset INTEGER;")
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("ALTER TABLE citations ADD COLUMN provenance_verified INTEGER NOT NULL DEFAULT 0;")
    except sqlite3.OperationalError:
        pass
    try:
        conn.execute("ALTER TABLE citations ADD COLUMN claim_support TEXT NOT NULL DEFAULT 'unverified';")
    except sqlite3.OperationalError:
        pass
    columns = {row[1] for row in conn.execute("PRAGMA table_info(research_query_sources)")}
    for name, declaration in (
        ("requested_version", "TEXT"), ("detected_version", "TEXT"),
        ("version_status", "TEXT NOT NULL DEFAULT 'unknown'"),
        ("version_relevance", "TEXT NOT NULL DEFAULT 'unknown'"),
        ("version_evidence", "TEXT"), ("version_unpinned", "INTEGER NOT NULL DEFAULT 0"),
        ("evidence_basis", "TEXT NOT NULL DEFAULT 'content_verified'"),
    ):
        if name not in columns:
            conn.execute(f"ALTER TABLE research_query_sources ADD COLUMN {name} {declaration}")
    # Per-owner report scoping. Reports written before ownership existed belong
    # to LOCAL_OWNER, the workspace operator who could already read them all.
    report_columns = {row[1] for row in conn.execute("PRAGMA table_info(research_reports)")}
    if "owner" not in report_columns:
        conn.execute(
            f"ALTER TABLE research_reports ADD COLUMN owner TEXT NOT NULL DEFAULT '{LOCAL_OWNER}'"
        )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_research_reports_owner ON research_reports(owner, created_at)"
    )


def init_cache_schema(conn: sqlite3.Connection) -> None:
    """Apply ResearchCache schema."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cached_documents (
            url_hash TEXT PRIMARY KEY,
            canonical_url TEXT NOT NULL,
            original_url TEXT NOT NULL,
            domain TEXT NOT NULL,
            title TEXT NOT NULL,
            content_type TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            headings TEXT NOT NULL,
            code_blocks TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            retrieval_timestamp TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            publication_date TEXT,
            modification_date TEXT,
            extraction_warnings TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cached_docs_expires ON cached_documents(expires_at);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cached_docs_timestamp ON cached_documents(retrieval_timestamp);"
    )


def _quarantine_and_recover_database(
    db_path: Path,
    extra_initializers: Iterable[Callable[[sqlite3.Connection], None]] | None = None,
) -> None:
    timestamp = f"{datetime.now(UTC):%Y%m%d%H%M%S}.{uuid4().hex}"
    wal_path = Path(str(db_path) + "-wal")
    shm_path = Path(str(db_path) + "-shm")

    moved: list[tuple[Path, Path]] = []
    try:
        for path in (db_path, wal_path, shm_path):
            if path.exists():
                backup = path.with_name(f"{path.name}.corrupt.{timestamp}")
                path.rename(backup)
                moved.append((path, backup))
    except OSError:
        for path, backup in reversed(moved):
            backup.rename(path)
        raise

    # 4. Initialize fresh database with store and cache schemas
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            init_store_schema(conn)
            init_cache_schema(conn)
            if extra_initializers:
                for fn in extra_initializers:
                    fn(conn)
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
    finally:
        conn.close()

    logger.error("Corrupted database at %s safely quarantined with sidecars and recovered fresh database.", db_path.name)


def quarantine_and_recover_database(
    db_path: Path,
    extra_initializers: Iterable[Callable[[sqlite3.Connection], None]] | None = None,
    *,
    lock_timeout: float = 30.0,
) -> bool:
    """Recheck corruption under the same lock used by all Forge research connections."""
    with _database_guard(db_path, timeout=lock_timeout):
        if not is_database_corrupted(db_path):
            return False
        _quarantine_and_recover_database(db_path, extra_initializers)
        return True


class ResearchStore:
    """SQLite-backed transactional persistence for research queries, sources, and reports.

    Reports are scoped to ``owner``: another owner's report reads as missing.
    """

    def __init__(self, workspace_root: Path, *, owner: str = LOCAL_OWNER) -> None:
        if not owner or len(owner) > 512:
            raise ValueError("Research owner must contain between 1 and 512 characters")
        self.owner = owner
        self.workspace_root = workspace_root.resolve()
        forge_dir = forge_directory(self.workspace_root)
        forge_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = forge_dir / "research.sqlite3"
        self._initialize()

    def _connect(self):
        return research_connection(self.db_path)

    def _initialize(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    init_store_schema(conn)
                    conn.execute("COMMIT;")
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise
        except sqlite3.DatabaseError as exc:
            if not _corruption_error(exc):
                raise
            quarantine_and_recover_database(self.db_path)
            # Another worker may have recovered between the failure and the guarded check.
            with self._connect() as conn:
                conn.execute("SELECT version FROM schema_migrations")


    def save_report(self, report: ResearchReport) -> None:
        """Persist a complete research report, query, sources, excerpts, and citations atomically."""
        # A report can be supplied by callers other than ResearchService.  Make
        # the durable boundary at least as strict as the live retrieval path.
        # Metadata-only entries retain search metadata but never retain text or
        # child evidence records that could later be mistaken for retrieval.
        verified_sources = {
            source.source_id: source for source in report.sources if has_verified_content(source)
        }
        # Do not rewrite historical offset-less excerpt records here. Prompt
        # formatting independently validates them before use. At persistence,
        # the boundary requirement is that metadata-only sources never own
        # evidence children.
        valid_excerpts = [excerpt for excerpt in report.evidence_excerpts if excerpt.source_id in verified_sources]
        valid_citations = [citation for citation in report.citations if citation.source_id in verified_sources]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                # Never let one owner overwrite another owner's report.
                existing = conn.execute(
                    "SELECT owner FROM research_reports WHERE id = ?;", (report.research_id,)
                ).fetchone()
                if existing is not None and existing[0] != self.owner:
                    raise PermissionError("Research report belongs to another owner")
                # 1. Save Query
                q = report.query
                query_id = f"qry_{report.research_id[:12]}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO research_queries
                    (id, query_text, limit_val, domain_restrictions, recency, package, version, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        query_id,
                        q.query,
                        q.limit,
                        json.dumps(q.domain_restrictions),
                        q.recency,
                        q.package,
                        q.version,
                        q.created_at,
                    ),
                )

                # 2. Save Sources and query_sources links
                for rank_idx, s in enumerate(report.sources, start=1):
                    content_verified = has_verified_content(s)
                    evidence_basis = "content_verified" if content_verified else "metadata_only"
                    clean_s_canonical = sanitize_url_credentials(s.canonical_url)
                    clean_s_original = sanitize_url_credentials(s.original_url)
                    conn.execute(
                        """
                        INSERT INTO research_sources
                        (id, canonical_url, original_url, page_title, domain, publication_date,
                         retrieval_timestamp, retrieval_origin, content_type, extracted_text, content_hash,
                         retrieval_status, search_rank, relevance_score, source_type,
                         extraction_warnings, ranking_signals, retrieval_http_status, retrieval_failure_category)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                          canonical_url=excluded.canonical_url, original_url=excluded.original_url,
                          page_title=excluded.page_title, domain=excluded.domain,
                          publication_date=excluded.publication_date, retrieval_timestamp=excluded.retrieval_timestamp,
                          retrieval_origin=excluded.retrieval_origin,
                          content_type=excluded.content_type, extracted_text=excluded.extracted_text,
                          content_hash=excluded.content_hash, retrieval_status=excluded.retrieval_status,
                          search_rank=excluded.search_rank, relevance_score=excluded.relevance_score,
                          source_type=excluded.source_type, extraction_warnings=excluded.extraction_warnings,
                          ranking_signals=excluded.ranking_signals,
                          retrieval_http_status=excluded.retrieval_http_status,
                          retrieval_failure_category=excluded.retrieval_failure_category;
                        """,
                        (
                            f"{report.research_id}:{s.source_id}",
                            clean_s_canonical,
                            clean_s_original,
                            s.page_title,
                            s.domain,
                            s.publication_or_modification_date,
                            s.retrieval_timestamp,
                            s.retrieval_origin,
                            s.content_type,
                            s.extracted_text if content_verified else "",
                            s.content_hash if content_verified else "",
                            s.retrieval_status,
                            s.search_rank,
                            s.relevance_score,
                            s.source_type,
                            json.dumps(s.extraction_warnings),
                            json.dumps(s.ranking_signals),
                            s.retrieval_http_status,
                            s.retrieval_failure_category.value if s.retrieval_failure_category else None,
                        ),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO research_query_sources
                        (query_id, source_id, rank_order, requested_version, detected_version,
                         version_status, version_relevance, version_evidence, version_unpinned, evidence_basis)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (query_id, f"{report.research_id}:{s.source_id}", rank_idx, s.requested_version, s.detected_version,
                         s.version_status, s.version_relevance, s.version_evidence, int(s.version_unpinned), evidence_basis),
                    )

                # 3. Save Report
                conn.execute(
                    """
                    INSERT OR REPLACE INTO research_reports
                    (id, owner, query_id, status, summary, verified_facts, inferences, recommendations,
                     unverified_assumptions, unresolved_questions, conflicting_sources, warnings, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        report.research_id,
                        self.owner,
                        query_id,
                        report.status.value if isinstance(report.status, ResearchStatus) else str(report.status),
                        report.summary,
                        json.dumps(report.verified_facts),
                        json.dumps(report.inferences),
                        json.dumps(report.recommendations),
                        json.dumps(report.unverified_assumptions),
                        json.dumps(report.unresolved_questions),
                        json.dumps(report.conflicting_sources),
                        json.dumps(report.warnings),
                        report.created_at,
                    ),
                )

                # 4. Save Evidence Excerpts
                for exc in valid_excerpts:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO evidence_excerpts
                        (id, report_id, source_id, exact_text, section_heading, start_offset,
                         end_offset, relevance_score, relevance_reasons, supporting_claim)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            exc.excerpt_id,
                            report.research_id,
                            exc.source_id,
                            exc.exact_text,
                            exc.section_heading,
                            exc.start_offset,
                            exc.end_offset,
                            exc.relevance_score,
                            json.dumps(exc.relevance_reasons),
                            exc.supporting_claim,
                        ),
                    )

                # 5. Save Citations
                for cit in valid_citations:
                    clean_cit_url = sanitize_url_credentials(cit.canonical_url)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO citations
                        (id, report_id, source_id, source_title, canonical_url, domain,
                         retrieval_date, relevant_excerpt, section_heading, is_verified,
                         provenance_verified, claim_support, start_offset, end_offset)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            cit.citation_id,
                            report.research_id,
                            cit.source_id,
                            cit.source_title,
                            clean_cit_url,
                            cit.domain,
                            cit.retrieval_date,
                            cit.relevant_excerpt,
                            cit.section_heading,
                            1 if cit.is_verified else 0,
                            1 if cit.provenance_verified else 0,
                            cit.claim_support,
                            cit.start_offset,
                            cit.end_offset,
                        ),
                    )

                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def get_report(self, report_id: str) -> ResearchReport | None:
        """Load a persisted research report along with its query, sources, excerpts, and citations."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT id, query_id, status, summary, verified_facts, inferences, recommendations,
                       unverified_assumptions, unresolved_questions, conflicting_sources, warnings, created_at
                FROM research_reports
                WHERE id = ? AND owner = ?;
                """,
                (report_id, self.owner),
            )
            report_row = cursor.fetchone()
            if not report_row:
                return None

            (
                r_id,
                q_id,
                status_str,
                summary,
                v_facts,
                infs,
                recs,
                unver_assumps,
                unres_qs,
                conflicts,
                warns,
                created_at,
            ) = report_row

            # Fetch Query
            q_cursor = conn.execute(
                """
                SELECT query_text, limit_val, domain_restrictions, recency, package, version, created_at
                FROM research_queries
                WHERE id = ?;
                """,
                (q_id,),
            )
            q_row = q_cursor.fetchone()
            if q_row:
                query_obj = ResearchQuery(
                    query=q_row[0],
                    limit=q_row[1],
                    domain_restrictions=json.loads(q_row[2]),
                    recency=q_row[3],
                    package=q_row[4],
                    version=q_row[5],
                    created_at=q_row[6],
                )
            else:
                query_obj = ResearchQuery(query="Unknown")

            # Fetch Sources
            s_cursor = conn.execute(
                """
                SELECT s.id, s.canonical_url, s.original_url, s.page_title, s.domain,
                       s.publication_date, s.retrieval_timestamp, s.retrieval_origin, s.content_type, s.extracted_text,
                       s.content_hash, s.retrieval_status, s.search_rank, s.relevance_score,
                       s.source_type, s.extraction_warnings, s.ranking_signals,
                       s.retrieval_http_status, s.retrieval_failure_category,
                       qs.requested_version, qs.detected_version, qs.version_status,
                       qs.version_relevance, qs.version_evidence, qs.version_unpinned, qs.evidence_basis
                FROM research_sources s
                JOIN research_query_sources qs ON s.id = qs.source_id
                WHERE qs.query_id = ?
                ORDER BY qs.rank_order ASC;
                """,
                (q_id,),
            )
            sources: list[ResearchSource] = []
            for s_row in s_cursor.fetchall():
                content_verified = (
                    s_row[11] == "success" and s_row[25] == "content_verified"
                    and bool((s_row[9] or "").strip()) and bool(s_row[10])
                )
                sources.append(
                    ResearchSource(
                        source_id=s_row[0].removeprefix(f"{r_id}:"),
                        canonical_url=s_row[1],
                        original_url=s_row[2],
                        page_title=s_row[3],
                        domain=s_row[4],
                        publication_or_modification_date=s_row[5],
                        retrieval_timestamp=s_row[6],
                        retrieval_origin=s_row[7] if s_row[7] in {"network", "cache", "unknown"} else "unknown",
                        content_type=s_row[8],
                        extracted_text=s_row[9] if content_verified else "",
                        content_hash=s_row[10] if content_verified else "",
                        retrieval_status=s_row[11],
                        search_rank=s_row[12],
                        relevance_score=s_row[13],
                        source_type=s_row[14],
                        extraction_warnings=json.loads(s_row[15]),
                        ranking_signals=json.loads(s_row[16]),
                        retrieval_http_status=s_row[17], retrieval_failure_category=s_row[18],
                        requested_version=s_row[19], detected_version=s_row[20],
                        version_status=s_row[21], version_relevance=s_row[22], version_evidence=s_row[23],
                        version_unpinned=bool(s_row[24]),
                        evidence_basis="content_verified" if content_verified else "metadata_only",
                    )
                )

            # Fetch Evidence Excerpts
            exc_cursor = conn.execute(
                """
                SELECT id, source_id, exact_text, section_heading, start_offset, end_offset,
                       relevance_score, relevance_reasons, supporting_claim
                FROM evidence_excerpts
                WHERE report_id = ?;
                """,
                (report_id,),
            )
            excerpts: list[EvidenceExcerpt] = []
            for exc_row in exc_cursor.fetchall():
                excerpts.append(
                    EvidenceExcerpt(
                        excerpt_id=exc_row[0],
                        source_id=exc_row[1],
                        exact_text=exc_row[2],
                        section_heading=exc_row[3],
                        start_offset=exc_row[4],
                        end_offset=exc_row[5],
                        relevance_score=exc_row[6],
                        relevance_reasons=json.loads(exc_row[7]),
                        supporting_claim=exc_row[8],
                    )
                )

            # Fetch Citations
            cit_cursor = conn.execute(
                """
                SELECT id, source_id, source_title, canonical_url, domain, retrieval_date,
                       relevant_excerpt, section_heading, is_verified, provenance_verified, claim_support,
                       start_offset, end_offset
                FROM citations
                WHERE report_id = ?;
                """,
                (report_id,),
            )
            citations: list[Citation] = []
            for cit_row in cit_cursor.fetchall():
                citations.append(
                    Citation(
                        citation_id=cit_row[0],
                        source_id=cit_row[1],
                        source_title=cit_row[2],
                        canonical_url=cit_row[3],
                        domain=cit_row[4],
                        retrieval_date=cit_row[5],
                        relevant_excerpt=cit_row[6],
                        section_heading=cit_row[7],
                        is_verified=bool(cit_row[8]),
                        provenance_verified=bool(cit_row[9]),
                        claim_support=cit_row[10],
                        start_offset=cit_row[11],
                        end_offset=cit_row[12],
                    )
                )

            verified_sources = {source.source_id: source for source in sources if has_verified_content(source)}
            valid_excerpts = [excerpt for excerpt in excerpts if excerpt.source_id in verified_sources]
            valid_citations = [citation for citation in citations if citation.source_id in verified_sources]

            return ResearchReport(
                research_id=r_id,
                query=query_obj,
                sources=sources,
                evidence_excerpts=valid_excerpts,
                citations=valid_citations,
                verified_facts=json.loads(v_facts),
                inferences=json.loads(infs),
                recommendations=json.loads(recs),
                unverified_assumptions=json.loads(unver_assumps),
                unresolved_questions=json.loads(unres_qs),
                conflicting_sources=json.loads(conflicts),
                warnings=json.loads(warns),
                summary=summary,
                created_at=created_at,
                status=ResearchStatus(status_str) if status_str in ResearchStatus._value2member_map_ else ResearchStatus.COMPLETED,
            )

    def list_reports(self, limit: int = 50) -> list[dict[str, Any]]:
        """List summary of recorded reports."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT r.id, q.query_text, r.status, r.created_at, COUNT(c.id)
                FROM research_reports r
                JOIN research_queries q ON r.query_id = q.id
                LEFT JOIN citations c ON r.id = c.report_id
                WHERE r.owner = ?
                GROUP BY r.id
                ORDER BY r.created_at DESC
                LIMIT ?;
                """,
                (self.owner, limit),
            )
            return [
                {
                    "research_id": row[0],
                    "query": row[1],
                    "status": row[2],
                    "created_at": row[3],
                    "citations_count": row[4],
                }
                for row in cursor.fetchall()
            ]
