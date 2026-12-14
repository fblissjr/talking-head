#!/usr/bin/env python3
"""Rebuild, diff, and inspect the talking-head SQLite database model.

Modes:
    --write                     Update auto-generated sections in docs/DATABASE_MODEL.md (default)
    --check                     Verify docs/DATABASE_MODEL.md matches generated output (exit 1 on drift)
    --diff-versions A B         Show schema diff between migration versions A and B (0..N)
    --diff-character ID_OR_SLUG Diff the last N versions of a character in a SQLite DB (read-only)
    --inspect-db                Inspect live DB counts, dbstat sizes, JSON key census, and blobs/ sync

Examples:
    .venv/bin/python scripts/build_db_model_doc.py --write
    .venv/bin/python scripts/build_db_model_doc.py --check
    .venv/bin/python scripts/build_db_model_doc.py --diff-versions 1 7
    .venv/bin/python scripts/build_db_model_doc.py --diff-character dirk --limit 5
    .venv/bin/python scripts/build_db_model_doc.py --inspect-db
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talking_head.db.database import _split_sql_statements  # noqa: E402

MIGRATIONS_DIR = SRC_DIR / "talking_head" / "db" / "migrations"
DATABASE_PY = SRC_DIR / "talking_head" / "db" / "database.py"
DEFAULT_DOC_PATH = REPO_ROOT / "docs" / "DATABASE_MODEL.md"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "talking_head.db"

_READONLY_PRAGMAS = frozenset(
    {
        "table_info",
        "table_xinfo",
        "index_list",
        "index_info",
        "foreign_key_list",
        "compile_options",
        "data_version",
        "page_size",
        "page_count",
        "freelist_count",
        "journal_mode",
        "foreign_keys",
    }
)

_FTS5_SHADOW_RE = re.compile(r"^.+(?:_fts)_(?:config|data|docsize|idx|content)$")
_JSON_COLS_EXCLUDE = frozenset({"sqlite_stat1", "sqlite_sequence"})

_SCALAR_DIFF_FIELDS = (
    "name",
    "tagline",
    "badge",
    "greeting",
    "system_prompt",
    "appearance_summary",
    "show_own_portrait",
    "dumb_mode",
    "llm_temperature",
    "primary_portrait_sha256",
    "voice_source",
    "voice_id",
    "voice_ref_sha256",
    "voice_ref_text",
    "voice_design_prompt",
    "tts_instruct",
    "dynamic_mood_enabled",
    "speech_speed",
    "speech_pitch_semitones",
    "voice_fx_preset",
)

_JSON_DIFF_FIELDS = (
    "tts_prosody_json",
    "tts_sampling_json",
    "starter_hooks_json",
    "extras_json",
)


@dataclass
class ForeignKeyEdge:
    child_table: str
    child_col: str
    parent_table: str
    parent_col: str
    nullable: bool
    on_delete: str
    on_update: str
    deferrable: bool = False


@dataclass
class TableInfo:
    name: str
    sql: str
    is_virtual: bool
    columns: list[dict[str, Any]]
    unique_cols: set[str]
    foreign_keys: list[ForeignKeyEdge]


@dataclass
class SchemaSnapshot:
    version: int
    tables: dict[str, TableInfo] = field(default_factory=dict)
    views: dict[str, str] = field(default_factory=dict)
    indexes: dict[str, str] = field(default_factory=dict)
    triggers: dict[str, str] = field(default_factory=dict)
    migration_files: list[str] = field(default_factory=list)


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite C-layer authorizer restricting a connection strictly to read-only inspection."""
    del arg2, db_name, trigger_name
    if action in (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 and arg1.lower() in _READONLY_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def open_readonly_db(db_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite DB safely in read-only mode (compatible with closed WAL DBs)."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.set_authorizer(_readonly_authorizer)
    return conn


def load_migrations() -> list[tuple[int, Path, str]]:
    """Return sorted `(version, path, sql_text)` tuples for all numbered `.sql` migrations."""
    items: list[tuple[int, Path, str]] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        prefix = path.stem.split("_", 1)[0]
        if not prefix.isdigit():
            continue
        items.append((int(prefix), path, path.read_text(encoding="utf-8")))
    items.sort(key=lambda item: item[0])
    return items


def _is_fts5_shadow(name: str) -> bool:
    return bool(_FTS5_SHADOW_RE.match(name))


def _parse_deferrable_fks(table_sql: str) -> set[str]:
    """Detect `DEFERRABLE` FK column names from `CREATE TABLE` DDL."""
    deferrable_cols: set[str] = set()
    for line in (table_sql or "").splitlines():
        if "DEFERRABLE" in line.upper() and "REFERENCES" in line.upper():
            stripped = line.strip()
            col = stripped.split()[0].strip('"`[]')
            if col:
                deferrable_cols.add(col)
    return deferrable_cols


def _snapshot_connection(conn: sqlite3.Connection, version: int, migration_files: list[str]) -> SchemaSnapshot:
    snap = SchemaSnapshot(version=version, migration_files=list(migration_files))
    rows = conn.execute(
        """
        SELECT type, name, tbl_name, sql
        FROM sqlite_master
        WHERE name NOT LIKE 'sqlite_%'
        ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'view' THEN 1 WHEN 'index' THEN 2 WHEN 'trigger' THEN 3 ELSE 4 END,
                 rowid
        """
    ).fetchall()

    for row in rows:
        obj_type = row["type"]
        name = row["name"]
        sql = (row["sql"] or "").strip()
        if obj_type == "table":
            if _is_fts5_shadow(name):
                continue
            is_virtual = sql.upper().startswith("CREATE VIRTUAL TABLE")
            cols: list[dict[str, Any]] = []
            unique_cols: set[str] = set()
            fks: list[ForeignKeyEdge] = []

            if not is_virtual:
                col_rows = conn.execute(f'PRAGMA table_info("{name}");').fetchall()
                for c in col_rows:
                    cols.append(
                        {
                            "cid": int(c["cid"]),
                            "name": c["name"],
                            "type": c["type"] or "ANY",
                            "notnull": bool(c["notnull"]),
                            "dflt_value": c["dflt_value"],
                            "pk": int(c["pk"]),
                        }
                    )
                col_notnull = {c["name"]: c["notnull"] for c in cols}
                deferrable_cols = _parse_deferrable_fks(sql)

                idx_rows = conn.execute(f'PRAGMA index_list("{name}");').fetchall()
                for idx in idx_rows:
                    if int(idx["unique"]) == 1 and idx["origin"] == "u":
                        info_rows = conn.execute(f'PRAGMA index_info("{idx["name"]}");').fetchall()
                        if len(info_rows) == 1 and info_rows[0]["name"]:
                            unique_cols.add(info_rows[0]["name"])

                fk_rows = conn.execute(f'PRAGMA foreign_key_list("{name}");').fetchall()
                for fk in fk_rows:
                    child_col = fk["from"]
                    fks.append(
                        ForeignKeyEdge(
                            child_table=name,
                            child_col=child_col,
                            parent_table=fk["table"],
                            parent_col=fk["to"],
                            nullable=not col_notnull.get(child_col, False),
                            on_delete=(fk["on_delete"] or "NO ACTION").upper(),
                            on_update=(fk["on_update"] or "NO ACTION").upper(),
                            deferrable=child_col in deferrable_cols,
                        )
                    )
            else:
                col_rows = conn.execute(f'PRAGMA table_info("{name}");').fetchall()
                for c in col_rows:
                    cols.append(
                        {
                            "cid": int(c["cid"]),
                            "name": c["name"],
                            "type": "TEXT",
                            "notnull": False,
                            "dflt_value": None,
                            "pk": 0,
                        }
                    )

            snap.tables[name] = TableInfo(
                name=name,
                sql=sql,
                is_virtual=is_virtual,
                columns=cols,
                unique_cols=unique_cols,
                foreign_keys=fks,
            )
        elif obj_type == "view" and sql:
            snap.views[name] = sql
        elif obj_type == "index" and sql:
            snap.indexes[name] = sql
        elif obj_type == "trigger" and sql:
            snap.triggers[name] = sql

    return snap


def build_schema_history(max_version: int | None = None) -> tuple[list[SchemaSnapshot], list[tuple[int, Path, str]]]:
    """Execute migrations in an in-memory SQLite DB and capture a snapshot at each version."""
    migrations = load_migrations()
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    snapshots: list[SchemaSnapshot] = [SchemaSnapshot(version=0)]
    applied_files: list[str] = []

    try:
        conn.execute("BEGIN IMMEDIATE;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            ) STRICT;
            """
        )
        conn.execute("COMMIT;")

        for ver, path, sql in migrations:
            if max_version is not None and ver > max_version:
                break
            conn.execute("BEGIN IMMEDIATE;")
            try:
                for stmt in _split_sql_statements(sql):
                    conn.execute(stmt)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (ver, f"migration-{ver:03d}"),
                )
                fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
                if fk_violations:
                    raise RuntimeError(f"Foreign key violation after migration {path.name}: {fk_violations}")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            else:
                conn.execute("COMMIT;")
            applied_files.append(path.name)
            snapshots.append(_snapshot_connection(conn, ver, applied_files))
    finally:
        conn.close()

    return snapshots, migrations


def _snapshot_for_version(snapshots: list[SchemaSnapshot], version: int) -> SchemaSnapshot:
    for snap in snapshots:
        if snap.version == version:
            return snap
    available = ", ".join(str(s.version) for s in snapshots)
    raise ValueError(f"Unknown migration version {version} (available: {available})")


def _format_table_sql(raw_sql: str) -> str:
    """Format `CREATE TABLE` SQL cleanly (making ALTER TABLE-appended columns readable)."""
    sql = raw_sql.strip()
    if not sql.endswith(";"):
        sql += ";"
    # SQLite appends ALTER TABLE ADD COLUMN clauses directly onto the closing `) STRICT` line
    # separated by `, `. Normalize single-line appended columns onto separate lines.
    m = re.match(r"^(.*)\)\s*(STRICT;?)?$", sql, re.DOTALL | re.IGNORECASE)
    if not m:
        return sql
    body = m.group(1)
    suffix = " STRICT;" if m.group(2) and "STRICT" in m.group(2).upper() else ";"
    # Split trailing `, col DEF` clauses that SQLite pasted onto the last column line.
    lines = body.splitlines()
    if lines:
        last = lines[-1]
        if last.lstrip().startswith(",") or re.search(
            r",\s+[a-zA-Z_][a-zA-Z0-9_]*\s+(TEXT|INTEGER|REAL|BLOB)\b", last
        ):
            # Walk carefully outside parentheses to split top-level commas on the last line
            parts: list[str] = []
            buf: list[str] = []
            depth = 0
            in_sq = False
            for ch in last:
                if ch == "'" and not in_sq:
                    in_sq = True
                elif ch == "'" and in_sq:
                    in_sq = False
                elif not in_sq:
                    if ch == "(":
                        depth += 1
                    elif ch == ")" and depth > 0:
                        depth -= 1
                    elif ch == "," and depth == 0:
                        part = "".join(buf).strip()
                        if part:
                            parts.append(part)
                        buf.clear()
                        continue
                buf.append(ch)
            if buf:
                tail = "".join(buf).strip()
                if tail:
                    parts.append(tail)
            if parts:
                if last.lstrip().startswith(",") and len(lines) >= 2 and not lines[-2].rstrip().endswith(","):
                    lines[-2] = lines[-2].rstrip() + ","
                indent = "    "
                if not last.lstrip().startswith(","):
                    indent = " " * (len(last) - len(last.lstrip())) or "    "
                rebuilt = [f"{indent}{p}," for p in parts[:-1]] + [f"{indent}{parts[-1]}"]
                lines = lines[:-1] + rebuilt
    return "\n".join(lines) + "\n)" + suffix


def _on_delete_tag(edge: ForeignKeyEdge) -> str:
    if edge.on_delete == "CASCADE":
        code = "C"
    elif edge.on_delete == "SET NULL":
        code = "SN"
    elif edge.on_delete == "SET DEFAULT":
        code = "SD"
    else:
        code = "R"
    if edge.deferrable:
        return f"{code}, DEF"
    return code


def render_erd_markdown(snap: SchemaSnapshot) -> str:
    """Generate a Mermaid `erDiagram` directly from `SchemaSnapshot`."""
    strict_tables = [t for t in snap.tables.values() if not t.is_virtual]
    lines: list[str] = ["```mermaid", "erDiagram"]

    for table in strict_tables:
        fk_cols = {fk.child_col for fk in table.foreign_keys}
        lines.append(f"    {table.name} {{")
        for col in table.columns:
            col_type = col["type"].upper() or "TEXT"
            flags: list[str] = []
            if col["pk"] > 0:
                flags.append("PK")
            if col["name"] in fk_cols:
                flags.append("FK")
            elif col["name"] in table.unique_cols:
                flags.append("UK")
            flag_str = f" {','.join(flags)}" if flags else ""
            lines.append(f"        {col_type} {col['name']}{flag_str}")
        lines.append("    }")

    lines.append("")
    for table in strict_tables:
        pk_cols = [c["name"] for c in table.columns if c["pk"] > 0]
        for fk in table.foreign_keys:
            is_one_to_one = pk_cols == [fk.child_col]
            if is_one_to_one:
                rel = "||--o|"
            elif fk.nullable:
                rel = "o|--o{"
            else:
                rel = "||--o{"
            label = f"{fk.child_col} [{_on_delete_tag(fk)}]"
            lines.append(f'    {fk.parent_table} {rel} {fk.child_table} : "{label}"')

    lines.append("```")
    return "\n".join(lines)


def render_consolidated_ddl(snap: SchemaSnapshot) -> str:
    """Render consolidated DDL from `sqlite_master` snapshot."""
    lines: list[str] = ["```sql", "-- STRICT tables"]
    for table in snap.tables.values():
        if table.is_virtual:
            continue
        lines.append(_format_table_sql(table.sql))
        lines.append("")

    if snap.indexes:
        lines.append("-- Explicit secondary indexes")
        for idx_sql in snap.indexes.values():
            stmt = idx_sql if idx_sql.endswith(";") else idx_sql + ";"
            lines.append(stmt)
        lines.append("")

    if snap.views:
        lines.append("-- Canonical SQL views")
        for view_sql in snap.views.values():
            stmt = view_sql if view_sql.endswith(";") else view_sql + ";"
            lines.append(stmt)
            lines.append("")

    vtables = [t for t in snap.tables.values() if t.is_virtual]
    if vtables or snap.triggers:
        lines.append("-- FTS5 virtual tables and sync triggers")
        for vt in vtables:
            stmt = vt.sql if vt.sql.endswith(";") else vt.sql + ";"
            lines.append(stmt)
            lines.append("")
        for trig_sql in snap.triggers.values():
            stmt = trig_sql if trig_sql.endswith(";") else trig_sql + ";"
            lines.append(stmt)
            lines.append("")

    while lines and lines[-1] == "":
        lines.pop()
    lines.append("```")
    return "\n".join(lines)


def render_foreign_keys_table(snap: SchemaSnapshot) -> str:
    """Render Markdown table of every FK edge in `SchemaSnapshot`."""
    edges: list[ForeignKeyEdge] = []
    for table in snap.tables.values():
        edges.extend(table.foreign_keys)

    lines = [
        f"Total foreign key edges: **{len(edges)}** (all `ON UPDATE NO ACTION`).",
        "",
        "| # | Child (`table.col`) | Parent (`table.col`) | Nullable | `ON DELETE` | `DEFERRABLE` |",
        "|---:|---|---|---:|---|---|",
    ]
    for i, fk in enumerate(edges, start=1):
        lines.append(
            f"| {i} | `{fk.child_table}.{fk.child_col}` | `{fk.parent_table}.{fk.parent_col}` | "
            f"{'Yes' if fk.nullable else 'No'} | `{fk.on_delete}` | {'Yes' if fk.deferrable else 'No'} |"
        )
    return "\n".join(lines)


def render_schema_overview(snap: SchemaSnapshot) -> str:
    strict_count = sum(1 for t in snap.tables.values() if not t.is_virtual)
    vtable_count = sum(1 for t in snap.tables.values() if t.is_virtual)
    fk_count = sum(len(t.foreign_keys) for t in snap.tables.values())
    mig_list = ", ".join(f"`{m}`" for m in snap.migration_files)
    return "\n".join(
        [
            f"- **Schema version**: `v{snap.version}` ({len(snap.migration_files)} migration(s): {mig_list})",
            f"- **Objects**: **{strict_count}** `STRICT` tables, **{vtable_count}** FTS5 virtual tables, "
            f"**{len(snap.views)}** canonical SQL views, "
            f"**{len(snap.indexes)}** explicit secondary indexes, **{len(snap.triggers)}** triggers, "
            f"**{fk_count}** foreign key edges.",
            "- **Rebuild / verify command**: `.venv/bin/python scripts/build_db_model_doc.py --check`",
        ]
    )


def render_migration_diffs(
    snapshots: list[SchemaSnapshot],
    migrations: list[tuple[int, Path, str]],
) -> str:
    """Render per-migration structural changes and SQL diffs across sequential snapshots."""
    lines: list[str] = []
    for idx, (ver, path, sql) in enumerate(migrations):
        prev = snapshots[idx]
        curr = snapshots[idx + 1]
        lines.append(f"### Migration `{path.name}` (`v{prev.version}` -> `v{curr.version}`)")
        lines.append("")
        summary = _structural_diff_lines(prev, curr)
        lines.extend(summary)
        lines.append("")
        lines.append("<details>")
        lines.append(f"<summary>SQL in <code>{path.name}</code></summary>")
        lines.append("")
        lines.append("```sql")
        lines.append(sql.strip())
        lines.append("```")
        lines.append("</details>")
        lines.append("")
    return "\n".join(lines).rstrip()


def _structural_diff_lines(prev: SchemaSnapshot, curr: SchemaSnapshot) -> list[str]:
    out: list[str] = []
    prev_tables = set(prev.tables)
    curr_tables = set(curr.tables)

    added_tables = sorted(curr_tables - prev_tables)
    removed_tables = sorted(prev_tables - curr_tables)
    if added_tables:
        out.append("- **Added tables**: " + ", ".join(f"`{t}`" for t in added_tables))
    if removed_tables:
        out.append("- **Removed tables**: " + ", ".join(f"`{t}`" for t in removed_tables))

    for t in sorted(prev_tables & curr_tables):
        p_cols = [c["name"] for c in prev.tables[t].columns]
        c_cols = [c["name"] for c in curr.tables[t].columns]
        added_cols = [c for c in c_cols if c not in p_cols]
        removed_cols = [c for c in p_cols if c not in c_cols]
        if added_cols:
            out.append(f"- **Added columns on `{t}`**: " + ", ".join(f"`{c}`" for c in added_cols))
        if removed_cols:
            out.append(f"- **Removed columns on `{t}`**: " + ", ".join(f"`{c}`" for c in removed_cols))

        p_fks = {(fk.child_col, fk.parent_table, fk.parent_col, fk.on_delete) for fk in prev.tables[t].foreign_keys}
        c_fks = {(fk.child_col, fk.parent_table, fk.parent_col, fk.on_delete) for fk in curr.tables[t].foreign_keys}
        for col, pt, pc, od in sorted(c_fks - p_fks):
            out.append(f"- **Added FK**: `{t}.{col} -> {pt}.{pc}` (`ON DELETE {od}`)")
        for col, pt, pc, od in sorted(p_fks - c_fks):
            out.append(f"- **Removed FK**: `{t}.{col} -> {pt}.{pc}` (`ON DELETE {od}`)")

    added_views = sorted(set(curr.views) - set(prev.views))
    removed_views = sorted(set(prev.views) - set(curr.views))
    if added_views:
        out.append("- **Added views**: " + ", ".join(f"`{v}`" for v in added_views))
    if removed_views:
        out.append("- **Removed views**: " + ", ".join(f"`{v}`" for v in removed_views))

    added_idx = sorted(set(curr.indexes) - set(prev.indexes))
    removed_idx = sorted(set(prev.indexes) - set(curr.indexes))
    if added_idx:
        out.append("- **Added indexes**: " + ", ".join(f"`{i}`" for i in added_idx))
    if removed_idx:
        out.append("- **Removed indexes**: " + ", ".join(f"`{i}`" for i in removed_idx))

    added_trig = sorted(set(curr.triggers) - set(prev.triggers))
    removed_trig = sorted(set(prev.triggers) - set(curr.triggers))
    if added_trig:
        out.append("- **Added triggers**: " + ", ".join(f"`{t}`" for t in added_trig))
    if removed_trig:
        out.append("- **Removed triggers**: " + ", ".join(f"`{t}`" for t in removed_trig))

    if not out:
        out.append("- No structural schema changes.")
    return out


def format_version_diff(from_ver: int, to_ver: int) -> str:
    """Produce a Markdown diff report comparing migration `from_ver` against `to_ver`."""
    snapshots, _ = build_schema_history()
    prev = _snapshot_for_version(snapshots, from_ver)
    curr = _snapshot_for_version(snapshots, to_ver)

    lines = [f"# Schema Diff: v{from_ver} -> v{to_ver}", ""]
    lines.extend(_structural_diff_lines(prev, curr))
    lines.append("")

    prev_ddl = render_consolidated_ddl(prev).splitlines()
    curr_ddl = render_consolidated_ddl(curr).splitlines()
    udiff = list(
        difflib.unified_diff(
            prev_ddl,
            curr_ddl,
            fromfile=f"schema_v{from_ver}.sql",
            tofile=f"schema_v{to_ver}.sql",
            lineterm="",
        )
    )
    if udiff:
        lines.append("## Normalized DDL Unified Diff")
        lines.append("")
        lines.append("```diff")
        lines.extend(udiff)
        lines.append("```")
    return "\n".join(lines)


def _flatten_json(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj):
            sub_key = f"{prefix}.{k}" if prefix else str(k)
            val = obj[k]
            if isinstance(val, dict) and val:
                out.update(_flatten_json(val, sub_key))
            else:
                out[sub_key] = val
        return out
    return {prefix or "<root>": obj}


def diff_character_versions(db_path: Path, id_or_slug: str, *, limit: int = 5) -> str:
    """Compare consecutive saved versions of a character strictly read-only."""
    conn = open_readonly_db(db_path)
    try:
        char = conn.execute(
            "SELECT id, slug, display_name, active_version_id, row_version FROM characters WHERE id = ? OR slug = ?",
            (id_or_slug, id_or_slug),
        ).fetchone()
        if char is None:
            raise ValueError(f"Character not found: {id_or_slug}")

        versions = conn.execute(
            """
            SELECT *
            FROM character_versions
            WHERE character_id = ?
            ORDER BY version_num DESC
            LIMIT ?
            """,
            (char["id"], max(1, int(limit))),
        ).fetchall()
        versions = list(reversed(versions))

        poses_by_ver: dict[str, dict[str, tuple[str, str]]] = {}
        for ver in versions:
            pose_rows = conn.execute(
                "SELECT pose_key, blob_sha256, crop_json FROM character_poses WHERE version_id = ? ORDER BY sort_order, pose_key",
                (ver["id"],),
            ).fetchall()
            poses_by_ver[ver["id"]] = {
                p["pose_key"]: (p["blob_sha256"], p["crop_json"]) for p in pose_rows
            }
    finally:
        conn.close()

    lines = [
        f"# Character Version Diff: {char['display_name']} (`{char['slug']}` / `{char['id']}`)",
        f"- Active version: `{char['active_version_id']}` (row_version `{char['row_version']}`)",
        f"- Showing **{len(versions)}** most recent version(s): "
        + ", ".join(f"v{v['version_num']}" for v in versions),
        "",
    ]

    if len(versions) < 2:
        lines.append("Fewer than 2 versions available to diff.")
        return "\n".join(lines)

    for prev, curr in zip(versions, versions[1:]):
        lines.append(
            f"## v{prev['version_num']} -> v{curr['version_num']} "
            f"(`{curr['change_note'] or 'no note'}`, {curr['created_at']})"
        )
        lines.append("")
        changes: list[str] = []
        prompt_diff: list[str] = []

        ver_keys = set(versions[0].keys()) if versions else set()
        for field_name in _SCALAR_DIFF_FIELDS:
            if field_name not in ver_keys:
                continue
            old_v = prev[field_name]
            new_v = curr[field_name]
            if old_v != new_v:
                if field_name == "system_prompt":
                    changes.append("- **`system_prompt`**: changed (see diff below)")
                    prompt_diff = list(
                        difflib.unified_diff(
                            (old_v or "").splitlines(),
                            (new_v or "").splitlines(),
                            fromfile=f"v{prev['version_num']}/system_prompt",
                            tofile=f"v{curr['version_num']}/system_prompt",
                            lineterm="",
                        )
                    )
                else:
                    changes.append(f"- **`{field_name}`**: `{old_v!r}` -> `{new_v!r}`")

        for jfield in _JSON_DIFF_FIELDS:
            if jfield not in ver_keys:
                continue
            old_raw = prev[jfield]
            new_raw = curr[jfield]
            if old_raw == new_raw:
                continue
            try:
                old_obj = json.loads(old_raw or "{}")
                new_obj = json.loads(new_raw or "{}")
            except json.JSONDecodeError:
                changes.append(f"- **`{jfield}`**: `{old_raw}` -> `{new_raw}`")
                continue

            if isinstance(old_obj, dict) and isinstance(new_obj, dict):
                old_flat = _flatten_json(old_obj)
                new_flat = _flatten_json(new_obj)
                for key in sorted(set(old_flat) | set(new_flat)):
                    ov = old_flat.get(key, "<unset>")
                    nv = new_flat.get(key, "<unset>")
                    if ov != nv:
                        changes.append(f"- **`{jfield}.{key}`**: `{ov!r}` -> `{nv!r}`")
            elif old_obj != new_obj:
                changes.append(f"- **`{jfield}`**: `{old_obj!r}` -> `{new_obj!r}`")

        old_poses = poses_by_ver.get(prev["id"], {})
        new_poses = poses_by_ver.get(curr["id"], {})
        if old_poses != new_poses:
            for pkey in sorted(set(old_poses) | set(new_poses)):
                op = old_poses.get(pkey)
                np = new_poses.get(pkey)
                if op != np:
                    changes.append(f"- **`poses.{pkey}`**: `{op!r}` -> `{np!r}`")

        if not changes:
            lines.append(
                "- **[NO-OP SAVE]** All version fields, JSON payloads, and poses are identical "
                f"to `v{prev['version_num']}`."
            )
        else:
            lines.extend(changes)
            if prompt_diff:
                lines.append("")
                lines.append("```diff")
                lines.extend(prompt_diff)
                lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip()


def inspect_live_db(db_path: Path) -> str:
    """Run read-only live DB health, dbstat, JSON-key census, and blobs/ reconciliation."""
    conn = open_readonly_db(db_path)
    lines = ["# SQLite Live Database Inspection (Read-Only)", ""]
    try:
        master_tables = [
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        user_tables = [t for t in master_tables if not _is_fts5_shadow(t)]
        shadow_tables = [t for t in master_tables if _is_fts5_shadow(t)]

        lines.append("## 1. Table Row Counts")
        lines.append("")
        lines.append("| Table | Rows | Kind |")
        lines.append("|---|---:|---|")
        counts: dict[str, int] = {}
        for tbl in user_tables:
            cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            counts[tbl] = cnt
            lines.append(f"| `{tbl}` | {cnt} | user |")
        for tbl in shadow_tables:
            cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            counts[tbl] = cnt
            lines.append(f"| `{tbl}` | {cnt} | FTS5 shadow |")
        lines.append("")

        # dbstat bytes breakdown (compiled into SQLite 3.53.1)
        lines.append("## 2. Storage Breakdown (`dbstat`)")
        lines.append("")
        try:
            dbstat_rows = conn.execute(
                "SELECT name, SUM(pgsize) AS bytes, COUNT(*) AS pages FROM dbstat GROUP BY name ORDER BY bytes DESC LIMIT 20"
            ).fetchall()
            lines.append("| Segment | Pages | Bytes |")
            lines.append("|---|---:|---:|")
            for r in dbstat_rows:
                lines.append(f"| `{r['name']}` | {r['pages']} | {r['bytes']} |")
        except sqlite3.OperationalError as exc:
            lines.append(f"- `dbstat` unavailable: {exc}")
        lines.append("")

        # Health & privacy checks
        lines.append("## 3. Privacy & Health Checks")
        lines.append("")
        flags: list[str] = []
        if counts.get("turns", 0) == 0 and counts.get("turns_fts_data", 0) > 2:
            flags.append(
                f"- **WARNING (FTS5 residue)**: `turns` has 0 rows, yet `turns_fts_data` has "
                f"**{counts['turns_fts_data']}** rows. Run `INSERT INTO turns_fts(turns_fts) VALUES('rebuild')`."
            )
        if "dream_jobs" in counts:
            stuck = int(
                conn.execute("SELECT COUNT(*) FROM dream_jobs WHERE status = 'running'").fetchone()[0]
            )
            if stuck:
                flags.append(f"- **WARNING (orphaned jobs)**: {stuck} `dream_jobs` row(s) stuck at `status = 'running'`.")
        if not flags:
            flags.append("- No privacy or orphan anomalies detected.")
        lines.extend(flags)
        lines.append("")

        # JSON key census
        lines.append("## 4. JSON Column Key Census")
        lines.append("")
        for tbl in user_tables:
            if tbl in _JSON_COLS_EXCLUDE or _is_fts5_shadow(tbl):
                continue
            cols = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            json_cols = [c["name"] for c in cols if c["name"].endswith("_json")]
            for jcol in json_cols:
                raw_rows = conn.execute(f'SELECT "{jcol}" FROM "{tbl}"').fetchall()
                key_counts: dict[str, int] = {}
                non_empty = 0
                for rr in raw_rows:
                    raw = rr[0]
                    try:
                        parsed = json.loads(raw)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if parsed:
                        non_empty += 1
                    if isinstance(parsed, dict):
                        for fk in _flatten_json(parsed):
                            key_counts[fk] = key_counts.get(fk, 0) + 1
                summary = (
                    ", ".join(f"`{k}` ({v})" for k, v in sorted(key_counts.items()))
                    if key_counts
                    else "(no keys)"
                )
                lines.append(
                    f"- **`{tbl}.{jcol}`** ({non_empty}/{len(raw_rows)} non-empty): {summary}"
                )
        lines.append("")

        # Blob store reconciliation
        blobs_dir = db_path.parent / "blobs"
        lines.append("## 5. `media_blobs` vs `blobs/` Reconciliation")
        lines.append("")
        if "media_blobs" in counts:
            db_blobs = {
                r["sha256"]: r["rel_path"]
                for r in conn.execute("SELECT sha256, rel_path FROM media_blobs").fetchall()
            }
            missing_on_disk = [
                rel for rel in db_blobs.values() if not (db_path.parent / rel).is_file()
            ]
            tracked_rels = set(db_blobs.values())
            stray_files: list[str] = []
            empty_shards = 0
            disk_files = 0
            if blobs_dir.is_dir():
                for root, dirs, files in os.walk(blobs_dir):
                    rpath = Path(root)
                    if rpath != blobs_dir and not dirs and not files:
                        empty_shards += 1
                    for fn in files:
                        if fn.startswith("."):
                            continue
                        disk_files += 1
                        rel = (rpath / fn).relative_to(db_path.parent).as_posix()
                        if rel not in tracked_rels:
                            stray_files.append(rel)
            lines.append(f"- DB `media_blobs` rows: **{len(db_blobs)}**; disk files under `blobs/`: **{disk_files}**")
            lines.append(f"- Missing on disk: **{len(missing_on_disk)}**" + (
                f" ({', '.join(f'`{m}`' for m in missing_on_disk[:5])})" if missing_on_disk else ""
            ))
            lines.append(f"- Untracked stray files: **{len(stray_files)}**")
            lines.append(f"- Empty shard directories: **{empty_shards}**")
    finally:
        conn.close()
    return "\n".join(lines)


_SECTION_BUILDERS = {
    "SCHEMA_OVERVIEW": lambda snap, _snaps, _migs: render_schema_overview(snap),
    "ERD": lambda snap, _snaps, _migs: render_erd_markdown(snap),
    "CONSOLIDATED_DDL": lambda snap, _snaps, _migs: render_consolidated_ddl(snap),
    "FOREIGN_KEYS": lambda snap, _snaps, _migs: render_foreign_keys_table(snap),
    "MIGRATION_DIFFS": lambda _snap, snaps, migs: render_migration_diffs(snaps, migs),
}


def render_doc_sections(doc_text: str) -> str:
    """Replace every `<!-- BEGIN AUTO-GENERATED: NAME -->` block cleanly."""
    snapshots, migrations = build_schema_history()
    latest = snapshots[-1]

    updated = doc_text
    for name, builder in _SECTION_BUILDERS.items():
        begin_marker = f"<!-- BEGIN AUTO-GENERATED: {name} -->"
        end_marker = f"<!-- END AUTO-GENERATED: {name} -->"
        if begin_marker not in updated or end_marker not in updated:
            raise ValueError(f"Missing marker pair for {name} in target document")
        pattern = re.compile(
            re.escape(begin_marker) + r".*?" + re.escape(end_marker),
            re.DOTALL,
        )
        generated = builder(latest, snapshots, migrations)
        replacement = f"{begin_marker}\n{generated}\n{end_marker}"
        updated, count = pattern.subn(lambda _m, rep=replacement: rep, updated, count=1)
        if count != 1:
            raise ValueError(f"Failed to replace marker block {name}")
    return updated


def _scaffold_doc() -> str:
    parts = ["# Talking Head SQLite Database Model", ""]
    for name in _SECTION_BUILDERS:
        parts.extend(
            [
                f"<!-- BEGIN AUTO-GENERATED: {name} -->",
                f"<!-- END AUTO-GENERATED: {name} -->",
                "",
            ]
        )
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebuild, diff, or inspect the SQLite data model.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Update auto-generated sections in --out (default)")
    mode.add_argument("--check", action="store_true", help="Verify --out matches generated output (exit 1 on drift)")
    mode.add_argument("--diff-versions", nargs=2, type=int, metavar=("FROM_VER", "TO_VER"), help="Diff migration schemas")
    mode.add_argument("--diff-character", metavar="ID_OR_SLUG", help="Diff recent saved versions of a character")
    mode.add_argument("--inspect-db", action="store_true", help="Run read-only live DB health & JSON census")

    ap.add_argument("--out", type=Path, default=DEFAULT_DOC_PATH, help="Markdown doc path (default: docs/DATABASE_MODEL.md)")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path (default: data/talking_head.db)")
    ap.add_argument("--limit", type=int, default=5, help="Max versions for --diff-character (default: 5)")
    args = ap.parse_args(argv)

    if args.diff_versions is not None:
        print(format_version_diff(args.diff_versions[0], args.diff_versions[1]))
        return 0

    if args.diff_character is not None:
        print(diff_character_versions(args.db, args.diff_character, limit=args.limit))
        return 0

    if args.inspect_db:
        print(inspect_live_db(args.db))
        return 0

    if args.check:
        if not args.out.exists():
            print(f"Missing document: {args.out}", file=sys.stderr)
            return 1
        current = args.out.read_text(encoding="utf-8")
        expected = render_doc_sections(current)
        if current != expected:
            print(f"{args.out} is out of date. Run: .venv/bin/python scripts/build_db_model_doc.py --write", file=sys.stderr)
            return 1
        print(f"OK: {args.out} is up to date.")
        return 0

    # Default / --write
    existing = args.out.read_text(encoding="utf-8") if args.out.exists() else _scaffold_doc()
    updated = render_doc_sections(existing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(updated, encoding="utf-8")
    print(f"Updated {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
