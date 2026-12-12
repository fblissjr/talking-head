"""SQLite3 WAL connection manager with serialized BEGIN IMMEDIATE writer and query_only reader."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _apply_common_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -64000;")
    conn.execute("PRAGMA mmap_size = 268435456;")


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
        """Apply numbered forward-only SQL migrations from `migrations/`."""
        files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
        applied_now: list[int] = []

        with self.write_tx() as conn:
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
        return applied_now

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
                self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE);")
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
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        buf.append(raw_line)
        upper = stripped.upper()
        if upper.startswith("CREATE TRIGGER") or " BEGIN" in f" {upper}":
            if upper.endswith("BEGIN"):
                in_trigger_body = True
        if in_trigger_body:
            if upper == "END;":
                statements.append("\n".join(buf))
                buf.clear()
                in_trigger_body = False
        elif stripped.endswith(";"):
            statements.append("\n".join(buf))
            buf.clear()
    if buf:
        tail = "\n".join(buf).strip()
        if tail:
            statements.append(tail)
    return statements
