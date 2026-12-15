"""Isolated single-statement SQLite sandbox and schema introspection for Admin SQL."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from talking_head.db.database import Database

MAX_SQL_CHARS = 16_384
MAX_ROWS_HARD_LIMIT = 500
MAX_CELL_STR_CHARS = 4096
QUERY_TIMEOUT_SECONDS = 3.0

_FTS_SHADOW_SUFFIXES = ("_config", "_data", "_docsize", "_idx")
_FTS_VIRTUAL_TABLES = frozenset({"turns_fts", "memories_fts"})
_PROTECTED_TABLES = frozenset({"schema_migrations"})
_BLOCKED_FUNCTIONS = frozenset({"load_extension"})
_DISALLOWED_KINDS = frozenset(
    {
        "VACUUM",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "CREATE",
        "DROP",
        "ALTER",
        "REINDEX",
        "ANALYZE",
    }
)


class AdminSqlValidationError(ValueError):
    """Raised on malformed, empty, multi-statement, or syntactically invalid SQL (HTTP 400)."""


class AdminSqlAuthError(PermissionError):
    """Raised when SQL attempts a disallowed or write operation without clearance (HTTP 403)."""


class AdminSqlTimeoutError(TimeoutError):
    """Raised when SQL execution exceeds the wall-clock progress timeout (HTTP 408)."""


ADMIN_SQL_EXAMPLES: list[dict[str, str]] = [
    {
        "id": "tts_delivery_audit",
        "label": "TTS Delivery Audit",
        "category": "glass_box",
        "description": "Inspect live TTS model, clone subtalker temp, Option-A instruct suppression, and cache status.",
        "sql": (
            "SELECT tm.created_at,\n"
            "       COALESCE(c.slug, tm.character_id) AS character,\n"
            "       tm.tts_voice_source,\n"
            "       tm.tts_voice_cache,\n"
            "       tm.tts_mood_tag,\n"
            "       tm.tts_prosody_active,\n"
            "       tm.tts_first_audio_ms,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.tts_delivery.clone_subtalker_applied') AS clone_subtalker,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.tts_delivery.instruct_suppressed_by_prosody') AS instruct_suppressed,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.tts_delivery.sampling') AS sampling_json\n"
            "FROM turn_metrics tm\n"
            "LEFT JOIN characters c ON c.id = tm.character_id\n"
            "ORDER BY tm.id DESC\n"
            "LIMIT 30;"
        ),
    },
    {
        "id": "audio_probe_calibration",
        "label": "Audio Probe Calibration",
        "category": "glass_box",
        "description": "Inspect live EmbeddingGemma 2 audio probe margins and fired cues for threshold tuning.",
        "sql": (
            "SELECT tm.created_at,\n"
            "       COALESCE(c.slug, tm.character_id) AS character,\n"
            "       tm.trigger_kind,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.caller_audio_probes.backend') AS probe_backend,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.caller_audio_probes.fired') AS fired_probes,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.caller_audio_probes.margins') AS margins_json,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.caller_audio_probes.skipped_reason') AS skipped_reason\n"
            "FROM turn_metrics tm\n"
            "LEFT JOIN characters c ON c.id = tm.character_id\n"
            "WHERE json_extract(tm.extra_perf_json, '$.talking_head.caller_audio_probes') IS NOT NULL\n"
            "ORDER BY tm.id DESC\n"
            "LIMIT 30;"
        ),
    },
    {
        "id": "vision_wire_alignment",
        "label": "Vision Wire-Alignment",
        "category": "glass_box",
        "description": "Check VLM frame dimensions, token estimates, and zero-reencode passthrough vs resized ratio.",
        "sql": (
            "SELECT tm.created_at,\n"
            "       COALESCE(c.slug, tm.character_id) AS character,\n"
            "       tm.vision_attached,\n"
            "       tm.llm_ttft_ms,\n"
            "       tm.llm_cache_outcome,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.vision_media_meta.width') AS width,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.vision_media_meta.height') AS height,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.vision_media_meta.est_tokens') AS est_tokens,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.vision_media_meta.passthrough') AS passthrough,\n"
            "       json_extract(tm.extra_perf_json, '$.talking_head.vision_media_meta.resized') AS resized\n"
            "FROM turn_metrics tm\n"
            "LEFT JOIN characters c ON c.id = tm.character_id\n"
            "WHERE tm.vision_attached = 1\n"
            "ORDER BY tm.id DESC\n"
            "LIMIT 30;"
        ),
    },
    {
        "id": "voice_blob_health",
        "label": "Voice & Blob Health",
        "category": "glass_box",
        "description": "Cross-check active character voices, heylook registrations, and local WAV blob metadata.",
        "sql": (
            "SELECT c.slug,\n"
            "       c.display_name,\n"
            "       c.voice_source,\n"
            "       c.voice_id,\n"
            "       rv.tts_model AS registered_model,\n"
            "       rv.status AS reg_status,\n"
            "       b.byte_size AS ref_bytes,\n"
            "       b.duration_ms AS ref_duration_ms,\n"
            "       b.sample_rate AS ref_sample_rate\n"
            "FROM v_active_characters c\n"
            "LEFT JOIN registered_voices rv ON LOWER(rv.voice_name) = LOWER(c.voice_id)\n"
            "LEFT JOIN media_blobs b ON b.sha256 = c.voice_ref_sha256\n"
            "ORDER BY c.is_builtin DESC, c.slug;"
        ),
    },
    {
        "id": "llm_sampling_receipt",
        "label": "LLM Sampling Receipt",
        "category": "glass_box",
        "description": "Inspect effective heylook v2.0.458+ performance.sampling values, cascade sources, and dropped stored defaults.",
        "sql": (
            "SELECT tm.created_at,\n"
            "       COALESCE(c.slug, tm.character_id) AS character,\n"
            "       tm.active_llm_model,\n"
            "       json_extract(tm.extra_perf_json, '$.sampling.values') AS sampling_values,\n"
            "       json_extract(tm.extra_perf_json, '$.sampling.sources') AS sampling_sources,\n"
            "       json_extract(tm.extra_perf_json, '$.sampling.dropped') AS sampling_dropped\n"
            "FROM turn_metrics tm\n"
            "LEFT JOIN characters c ON c.id = tm.character_id\n"
            "WHERE json_extract(tm.extra_perf_json, '$.sampling') IS NOT NULL\n"
            "ORDER BY tm.id DESC\n"
            "LIMIT 30;"
        ),
    },
    {
        "id": "active_characters",
        "label": "Active Characters",
        "category": "characters",
        "description": "Show the latest active version and voice configuration for each character.",
        "sql": (
            "SELECT slug,\n"
            "       display_name,\n"
            "       version_num,\n"
            "       voice_source,\n"
            "       voice_id,\n"
            "       dynamic_mood_enabled,\n"
            "       dumb_mode,\n"
            "       speech_speed,\n"
            "       tts_prosody_json,\n"
            "       updated_at\n"
            "FROM v_active_characters\n"
            "ORDER BY is_builtin DESC, slug;"
        ),
    },
    {
        "id": "last_5_versions_diff",
        "label": "Last 5 Versions Diff",
        "category": "characters",
        "description": "Compare the last 5 saved versions per active character across origin, voice, and prompt size.",
        "sql": (
            "WITH ranked AS (\n"
            "  SELECT c.slug,\n"
            "         v.version_num,\n"
            "         CASE WHEN c.active_version_id = v.id THEN 1 ELSE 0 END AS is_active,\n"
            "         v.origin,\n"
            "         v.change_note,\n"
            "         v.voice_source,\n"
            "         v.voice_id,\n"
            "         v.dynamic_mood_enabled,\n"
            "         v.tts_instruct,\n"
            "         v.tts_prosody_json,\n"
            "         LENGTH(v.system_prompt) AS prompt_chars,\n"
            "         v.created_at,\n"
            "         ROW_NUMBER() OVER (PARTITION BY v.character_id ORDER BY v.version_num DESC) AS rn\n"
            "  FROM character_versions v\n"
            "  JOIN characters c ON c.id = v.character_id\n"
            "  WHERE c.archived_at IS NULL\n"
            ")\n"
            "SELECT slug,\n"
            "       version_num,\n"
            "       is_active,\n"
            "       origin,\n"
            "       change_note,\n"
            "       voice_source,\n"
            "       voice_id,\n"
            "       dynamic_mood_enabled,\n"
            "       tts_instruct,\n"
            "       tts_prosody_json,\n"
            "       prompt_chars,\n"
            "       created_at\n"
            "FROM ranked\n"
            "WHERE rn <= 5\n"
            "ORDER BY slug, version_num DESC;"
        ),
    },
    {
        "id": "model_latency_breakdown",
        "label": "Model Latency Summary",
        "category": "telemetry",
        "description": "Aggregate average TTFT, TTS TTFA, E2E latency, and tok/s grouped by active models & transport.",
        "sql": (
            "SELECT active_llm_model,\n"
            "       active_tts_model,\n"
            "       transport_mode,\n"
            "       COUNT(*) AS turns,\n"
            "       ROUND(AVG(llm_ttft_ms), 1) AS avg_ttft_ms,\n"
            "       ROUND(AVG(tts_first_audio_ms), 1) AS avg_tts_ttfa_ms,\n"
            "       ROUND(AVG(e2e_first_frame_ms), 1) AS avg_e2e_ms,\n"
            "       ROUND(AVG(llm_tok_per_sec), 1) AS avg_tok_s\n"
            "FROM v_turn_perf\n"
            "GROUP BY active_llm_model, active_tts_model, transport_mode\n"
            "ORDER BY turns DESC;"
        ),
    },
    {
        "id": "storage_footprint",
        "label": "Storage Footprint",
        "category": "storage",
        "description": "Summarize stored media blobs, total bytes, and metadata completeness.",
        "sql": "SELECT * FROM v_storage_footprint ORDER BY total_bytes DESC;",
    },
]


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def ensure_single_statement(sql: str) -> str:
    """Validate that `sql` is a non-empty single SQLite statement within size limits."""
    raw = str(sql or "").strip()
    if not raw:
        raise AdminSqlValidationError("SQL query must not be empty")
    if len(raw) > MAX_SQL_CHARS:
        raise AdminSqlValidationError(f"SQL query exceeds {MAX_SQL_CHARS} characters")

    n = len(raw)
    i = 0
    in_sq = False
    in_dq = False
    in_bt = False
    in_bracket = False
    in_line_comment = False
    in_block_comment = False
    semicolon_pos: int | None = None

    while i < n:
        ch = raw[i]
        nxt = raw[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_sq:
            if ch == "'" and nxt == "'":
                i += 2
                continue
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == '"' and nxt == '"':
                i += 2
                continue
            if ch == '"':
                in_dq = False
            i += 1
            continue
        if in_bt:
            if ch == "`" and nxt == "`":
                i += 2
                continue
            if ch == "`":
                in_bt = False
            i += 1
            continue
        if in_bracket:
            if ch == "]":
                in_bracket = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "`":
            in_bt = True
            i += 1
            continue
        if ch == "[":
            in_bracket = True
            i += 1
            continue

        if ch == ";":
            semicolon_pos = i
            i += 1
            break
        i += 1

    if semicolon_pos is not None:
        # Only whitespace and comments may appear after a single trailing semicolon.
        while i < n:
            ch = raw[i]
            nxt = raw[i + 1] if i + 1 < n else ""
            if in_line_comment:
                if ch == "\n":
                    in_line_comment = False
                i += 1
                continue
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue
            if ch.isspace():
                i += 1
                continue
            if ch == "-" and nxt == "-":
                in_line_comment = True
                i += 2
                continue
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            raise AdminSqlValidationError("Only a single SQL statement is allowed per execution")

    return raw


def infer_statement_kind(sql: str) -> str:
    """Return the uppercased leading SQL keyword after skipping whitespace and comments."""
    n = len(sql)
    i = 0
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and nxt == "-":
            nl = sql.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        break
    j = i
    while j < n and (sql[j].isalpha() or sql[j] == "_"):
        j += 1
    kw = sql[i:j].upper()
    return kw or "OTHER"


def _serialize_cell(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<BLOB {len(value)} bytes>"
    txt = value if isinstance(value, str) else str(value)
    if len(txt) > MAX_CELL_STR_CHARS:
        return txt[:MAX_CELL_STR_CHARS] + "… [truncated]"
    return txt


def _build_authorizer(
    *, allow_writes: bool, auth_state: dict[str, Any]
) -> Callable[[int, str | None, str | None, str | None, str | None], int]:
    read_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_RECURSIVE,
        sqlite3.SQLITE_FUNCTION,
    }
    write_actions = {
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE,
    }

    def _authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        trigger: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_PRAGMA:
            # SQLite 3.53+ FTS5 MATCH internally queries `PRAGMA data_version` on read.
            if (
                str(arg1 or "").lower() == "data_version"
                and arg2 is None
                and (not dbname or dbname in ("main", "temp"))
            ):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        if dbname and dbname not in ("main", "temp"):
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION and str(arg2 or "").lower() in _BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY

        if action in read_actions:
            return sqlite3.SQLITE_OK

        if allow_writes and action in write_actions:
            table = str(arg1 or "").lower()
            if not table or table.startswith("sqlite_") or table in _PROTECTED_TABLES:
                return sqlite3.SQLITE_DENY
            if table in _FTS_VIRTUAL_TABLES or table.endswith("_fts"):
                if trigger is not None:
                    auth_state["saw_fts_trigger"] = True
                    auth_state["triggered_fts"].add(table)
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            if "_fts_" in table:
                if auth_state["saw_fts_trigger"]:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            auth_state["touched_tables"].add(table)
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    return _authorize


def introspect_schema(db_path: Path) -> dict[str, Any]:
    """Read live tables, views, column definitions, and row counts strictly read-only."""
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA query_only = ON;")
        conn.execute("PRAGMA busy_timeout = 2000;")
        master_rows = conn.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY CASE type WHEN 'view' THEN 0 ELSE 1 END, name
            """
        ).fetchall()

        all_names = {str(row[1]) for row in master_rows}
        views: list[dict[str, Any]] = []
        tables: list[dict[str, Any]] = []
        cm6_schema: dict[str, list[str]] = {}
        ddl_lines: list[str] = []

        for obj_type, name, obj_sql in master_rows:
            name_str = str(name)
            if obj_type == "table":
                is_shadow = False
                for suffix in _FTS_SHADOW_SUFFIXES:
                    if name_str.endswith(suffix) and name_str[: -len(suffix)] in all_names:
                        is_shadow = True
                        break
                if is_shadow:
                    continue

            quoted = _quote_ident(name_str)
            cols_raw = conn.execute(f"PRAGMA table_info({quoted});").fetchall()
            columns = [
                {
                    "name": str(col[1]),
                    "type": str(col[2] or ""),
                    "notnull": bool(col[3]),
                    "pk": bool(col[5]),
                }
                for col in cols_raw
            ]
            col_names = [c["name"] for c in columns]
            cm6_schema[name_str] = col_names

            row_count: int | None = None
            try:
                cnt_row = conn.execute(f"SELECT COUNT(*) FROM {quoted};").fetchone()
                if cnt_row is not None:
                    row_count = int(cnt_row[0])
            except sqlite3.Error:
                row_count = None

            item = {
                "name": name_str,
                "type": str(obj_type),
                "row_count": row_count,
                "columns": columns,
                "sql": str(obj_sql or ""),
            }
            if obj_type == "view":
                views.append(item)
                ddl_lines.append(f"VIEW {name_str} ({', '.join(col_names)})")
            else:
                tables.append(item)
                col_desc = ", ".join(
                    f"{c['name']} {c['type']}".strip() if c["type"] else c["name"]
                    for c in columns
                )
                ddl_lines.append(f"TABLE {name_str} ({col_desc})")

        ddl_lines.append(
            "NOTE: turn_metrics.extra_perf_json stores JSON under $.talking_head "
            "(tts_delivery, caller_audio_probes, vision_media_meta, deixis_probe, caller_acoustics)."
        )
        return {
            "db_name": db_path.name,
            "sqlite_version": sqlite3.sqlite_version,
            "views": views,
            "tables": tables,
            "cm6_schema": cm6_schema,
            "examples": list(ADMIN_SQL_EXAMPLES),
            "compact_ddl": "\n".join(ddl_lines),
        }
    finally:
        conn.close()


def _map_sqlite_error(exc: sqlite3.Error, *, allow_writes: bool, timeout_seconds: float) -> Exception:
    msg = str(exc)
    low = msg.lower()
    if "interrupted" in low:
        return AdminSqlTimeoutError(f"Query timed out after {timeout_seconds:.1f}s")
    if "not authorized" in low or "readonly" in low:
        if not allow_writes:
            return AdminSqlAuthError(
                f"Blocked in read-only mode ({msg}). Enable 'Allow writes' for INSERT/UPDATE/DELETE."
            )
        return AdminSqlAuthError(f"Statement blocked by Admin SQL sandbox: {msg}")
    return AdminSqlValidationError(msg)


def execute_admin_sql(
    db: Database,
    sql: str,
    *,
    allow_writes: bool = False,
    max_rows: int = 200,
    timeout_seconds: float = QUERY_TIMEOUT_SECONDS,
    on_memories_mutated: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute one SQLite statement in an isolated, authorizer-guarded connection."""
    stmt = ensure_single_statement(sql)
    kind = infer_statement_kind(stmt)
    if kind in _DISALLOWED_KINDS:
        raise AdminSqlAuthError(f"{kind} statements are not permitted in the Admin SQL console")

    row_limit = max(1, min(int(max_rows), MAX_ROWS_HARD_LIMIT))
    start = time.perf_counter()
    deadline = time.monotonic() + float(timeout_seconds)

    def _progress_cb() -> int:
        return 1 if time.monotonic() > deadline else 0

    auth_state: dict[str, Any] = {
        "saw_fts_trigger": False,
        "touched_tables": set(),
        "triggered_fts": set(),
    }

    if not allow_writes:
        conn = sqlite3.connect(str(db.db_path), isolation_level=None)
        try:
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA busy_timeout = 2000;")
            conn.set_authorizer(_build_authorizer(allow_writes=False, auth_state=auth_state))
            conn.set_progress_handler(_progress_cb, 10_000)
            cur = conn.execute(stmt)
            if cur.description is not None:
                columns = [str(col[0]) for col in cur.description]
                fetched = cur.fetchmany(row_limit + 1)
                truncated = len(fetched) > row_limit
                rows = [[_serialize_cell(v) for v in row] for row in fetched[:row_limit]]
            else:
                columns = []
                rows = []
                truncated = False
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "rows_affected": 0,
                "truncated": truncated,
                "duration_ms": elapsed_ms,
                "read_only": True,
                "statement_kind": kind,
            }
        except sqlite3.Error as exc:
            raise _map_sqlite_error(exc, allow_writes=False, timeout_seconds=timeout_seconds) from exc
        finally:
            try:
                conn.set_authorizer(None)
                conn.set_progress_handler(None, 0)
            finally:
                conn.close()

    with db._write_lock:
        conn = sqlite3.connect(str(db.db_path), isolation_level=None)
        in_tx = False
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA secure_delete = ON;")
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True
            conn.set_authorizer(_build_authorizer(allow_writes=True, auth_state=auth_state))
            conn.set_progress_handler(_progress_cb, 10_000)
            try:
                cur = conn.execute(stmt)
                if cur.description is not None:
                    columns = [str(col[0]) for col in cur.description]
                    fetched = cur.fetchmany(row_limit + 1)
                    truncated = len(fetched) > row_limit
                    rows = [[_serialize_cell(v) for v in row] for row in fetched[:row_limit]]
                else:
                    columns = []
                    rows = []
                    truncated = False
                rows_affected = int(cur.rowcount) if cur.rowcount is not None and cur.rowcount >= 0 else 0
            finally:
                conn.set_authorizer(None)
                conn.set_progress_handler(None, 0)

            if "turns_fts" in auth_state["triggered_fts"]:
                conn.execute("INSERT INTO turns_fts(turns_fts) VALUES('optimize');")
            if "memories_fts" in auth_state["triggered_fts"]:
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize');")
            conn.execute("COMMIT;")
            in_tx = False

            if (
                auth_state["touched_tables"] & {"character_memories", "characters"}
                and on_memories_mutated is not None
            ):
                on_memories_mutated()

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "rows_affected": rows_affected,
                "truncated": truncated,
                "duration_ms": elapsed_ms,
                "read_only": False,
                "statement_kind": kind,
            }
        except sqlite3.Error as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
            raise _map_sqlite_error(exc, allow_writes=True, timeout_seconds=timeout_seconds) from exc
        finally:
            conn.close()
