"""SQLite3 WAL connection manager with serialized BEGIN IMMEDIATE writer and query_only reader."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

SCHEMA_EPOCH = 2
LEGACY_V1_TABLES = frozenset({"character_inputs", "app_preset_seeds", "derived_caches"})


class IncompatibleSchemaError(RuntimeError):
    """Raised when opening a legacy v1 SQLite database under v2 without rebuilding."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _apply_common_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -64000;")
    conn.execute("PRAGMA mmap_size = 268435456;")


def _strip_sql_line_comment(line: str) -> str:
    """Strip a `-- ...` trailing SQL comment outside single-quoted string literals."""
    in_sq = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "'":
            if in_sq and i + 1 < n and line[i + 1] == "'":
                i += 2
                continue
            in_sq = not in_sq
        elif not in_sq and ch == "-" and i + 1 < n and line[i + 1] == "-":
            return line[:i]
        i += 1
    return line


class Database:
    """Thread-safe SQLite3 WAL wrapper: 1 serialized writer + 1 query_only reader."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._closed = False

        # Writer connection uses manual transaction boundaries (`BEGIN IMMEDIATE`).
        self._writer = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._writer.row_factory = sqlite3.Row
        self._writer.execute("PRAGMA journal_mode = WAL;")
        self._writer.execute("PRAGMA synchronous = NORMAL;")
        self._writer.execute("PRAGMA journal_size_limit = 67108864;")
        self._writer.execute("PRAGMA secure_delete = ON;")
        _apply_common_pragmas(self._writer)

        # Reader connection enforces read-only queries (`PRAGMA query_only = ON`).
        self._reader = sqlite3.connect(
            str(self.db_path),
            isolation_level=None,
            check_same_thread=False,
        )
        self._reader.row_factory = sqlite3.Row
        _apply_common_pragmas(self._reader)
        self._reader.execute("PRAGMA query_only = ON;")

    @contextmanager
    def write_tx(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("Database is closed")
        with self._write_lock:
            self._writer.execute("BEGIN IMMEDIATE;")
            try:
                yield self._writer
            except BaseException:
                try:
                    self._writer.execute("ROLLBACK;")
                except sqlite3.Error as exc:
                    logger.warning("SQLite ROLLBACK failed: %s", exc)
                raise
            else:
                self._writer.execute("COMMIT;")

    @contextmanager
    def read_conn(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("Database is closed")
        with self._read_lock:
            yield self._reader

    def migrate(self) -> list[int]:
        """Apply numbered forward-only SQL migrations from `migrations/` (v2 epoch)."""
        files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
        if not files:
            raise RuntimeError(f"No SQL migration files found in {_MIGRATIONS_DIR}")
        applied_now: list[int] = []

        with self.write_tx() as conn:
            user_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            existing_tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            legacy_found = sorted(existing_tables & LEGACY_V1_TABLES)
            non_meta_tables = sorted(existing_tables - {"schema_migrations"})
            existing_versions = (
                sorted(
                    int(row["version"])
                    for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
                )
                if "schema_migrations" in existing_tables
                else []
            )
            has_legacy_migrations = any(v < 200 for v in existing_versions)

            if legacy_found or has_legacy_migrations or (
                user_version < SCHEMA_EPOCH and (non_meta_tables or existing_versions)
            ):
                raise IncompatibleSchemaError(
                    f"Database {self.db_path} uses an incompatible legacy v1 schema "
                    f"(user_version={user_version}, migrations={existing_versions}, "
                    f"legacy_tables={legacy_found or non_meta_tables[:5]}). "
                    "Schema v2 requires a clean-slate rebuild: run "
                    "`.venv/bin/python scripts/rebuild_v2_db.py` (or back up/remove "
                    "talking_head.db*) before restarting."
                )
            if user_version > SCHEMA_EPOCH:
                raise IncompatibleSchemaError(
                    f"Database {self.db_path} has newer schema epoch user_version={user_version} "
                    f"(this build supports schema epoch {SCHEMA_EPOCH})."
                )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version    INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                ) STRICT;
                """
            )
            existing = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for path in files:
                prefix = path.stem.split("_", 1)[0]
                if not prefix.isdigit():
                    continue
                ver = int(prefix)
                if ver in existing:
                    continue
                sql = path.read_text(encoding="utf-8")
                # executescript issues implicit COMMIT if active; execute statements inside current tx
                for stmt in _split_sql_statements(sql):
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (ver, utc_now_iso()),
                )
                fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
                if fk_violations:
                    raise RuntimeError(f"Foreign key violation after migration {path.name}: {fk_violations}")
                applied_now.append(ver)
                logger.info("Applied SQLite migration %03d (%s)", ver, path.name)

            conn.execute(f"PRAGMA user_version = {int(SCHEMA_EPOCH)};")
        return applied_now

    def assert_compatible_schema(self) -> None:
        """Raise IncompatibleSchemaError when an existing DB is not at current v2 epoch."""
        with self.read_conn() as conn:
            user_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            existing_tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            legacy_found = sorted(existing_tables & LEGACY_V1_TABLES)
            existing_versions = (
                sorted(
                    int(row["version"])
                    for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
                )
                if "schema_migrations" in existing_tables
                else []
            )
            if legacy_found or any(v < 200 for v in existing_versions) or user_version != SCHEMA_EPOCH:
                raise IncompatibleSchemaError(
                    f"Database {self.db_path} is not at schema epoch {SCHEMA_EPOCH} "
                    f"(user_version={user_version}, migrations={existing_versions})."
                )

    def wal_checkpoint_truncate(self, *, retries: int = 3) -> tuple[int, int, int]:
        """Truncate the WAL journal and return `(busy, log_frames, checkpointed_frames)`."""
        if self._closed:
            return (0, 0, 0)
        attempts = max(1, int(retries))
        last_tuple = (0, 0, 0)
        for attempt in range(attempts):
            with self._write_lock:
                row = self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            busy = int(row[0]) if row is not None else 0
            log_frames = int(row[1]) if row is not None else 0
            checkpointed = int(row[2]) if row is not None else 0
            last_tuple = (busy, log_frames, checkpointed)
            if busy == 0:
                return last_tuple
            if attempt + 1 < attempts:
                time.sleep(0.05)
        logger.warning(
            "WAL checkpoint(TRUNCATE) finished with busy=%d (log=%d, checkpointed=%d)",
            last_tuple[0],
            last_tuple[1],
            last_tuple[2],
        )
        return last_tuple

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._read_lock:
            try:
                self._reader.close()
            except sqlite3.Error as exc:
                logger.debug("Reader close error: %s", exc)
        with self._write_lock:
            try:
                self._writer.execute("PRAGMA optimize;")
                row = self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
                if row is not None and int(row[0]) != 0:
                    logger.warning(
                        "Close WAL checkpoint(TRUNCATE) busy=%d (log=%d, checkpointed=%d)",
                        int(row[0]),
                        int(row[1]),
                        int(row[2]),
                    )
            except sqlite3.Error as exc:
                logger.warning("SQLite shutdown optimize/checkpoint failed: %s", exc)
            finally:
                try:
                    self._writer.close()
                except sqlite3.Error as exc:
                    logger.debug("Writer close error: %s", exc)


def _split_sql_statements(sql: str) -> list[str]:
    """Split multi-statement SQL script respecting CREATE TRIGGER ... BEGIN ... END; blocks."""
    statements: list[str] = []
    buf: list[str] = []
    in_trigger_body = False
    for raw_line in sql.splitlines():
        no_comment = _strip_sql_line_comment(raw_line).strip()
        if not no_comment:
            continue
        buf.append(raw_line)
        upper = no_comment.upper()
        if upper.startswith("CREATE TRIGGER") or " BEGIN" in f" {upper}":
            if upper.endswith("BEGIN"):
                in_trigger_body = True
        if in_trigger_body:
            if upper == "END;":
                statements.append("\n".join(buf))
                buf.clear()
                in_trigger_body = False
        elif no_comment.endswith(";"):
            statements.append("\n".join(buf))
            buf.clear()
    if buf:
        tail = "\n".join(buf).strip()
        if tail:
            statements.append(tail)
    return statements
