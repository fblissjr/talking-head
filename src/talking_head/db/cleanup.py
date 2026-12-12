"""Remove stored media nothing uses: unchosen video frames, old upload videos and their audio,
portraits no character keeps.

Media is stored once per content hash (`db/blobs.py`), so exact copies never pile up; files that
nothing points at do. Two steps:

1. Finished upload jobs older than `UPLOAD_CACHE_HOURS` are dropped. A job is a cache (the same
   video uploaded again reuses it), and it pins its source video, the audio pulled from it and
   every candidate frame. A character made from an upload keeps its own copies of the portrait
   and voice clip it chose. Finished Character Studio sessions are dropped the same way.
2. A stored file is deleted when no table refers to it. A reference is any `*_sha256` column,
   or the hash appearing anywhere in another table's text (JSON payloads included), so a new
   column or a hash kept inside JSON protects its file without this module knowing about it.

Nothing younger than the cache window is touched: a file is written before its row, and an
upload's frames before the job that refers to them, so a fresh file can look unused for a moment.

Run from the repo root (the default is a dry run that only lists what would go):
    .venv/bin/python -m talking_head.db.cleanup --config talking-head.toml
    .venv/bin/python -m talking_head.db.cleanup --config talking-head.toml --delete
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from talking_head.db.database import Database

logger = logging.getLogger(__name__)

# How long a finished upload stays cached, so the Studio can go back to its frames the same day.
# Reasoned, not measured.
UPLOAD_CACHE_HOURS = 24.0

# `*_sha256` columns that hash something other than a stored file.
NOT_BLOB_COLUMNS = frozenset(
    {
        ("characters", "heylook_preset_synced_sha256"),
        ("character_versions", "generator_prompt_sha256"),
        ("app_preset_seeds", "seeded_sha256"),
    }
)

# Studio sessions in these states are finished; anything else may still be in use.
FINISHED_STUDIO_STATES = ("completed", "abandoned", "failed", "cancelled")


@dataclass
class CleanupPlan:
    upload_jobs: list[str] = field(default_factory=list)
    studio_sessions: list[str] = field(default_factory=list)
    blobs: list[tuple[str, str, int, str]] = field(default_factory=list)  # sha, kind, bytes, rel_path
    stray_files: list[Path] = field(default_factory=list)
    # Records still in use whose file is gone: nothing to delete, but the owner should know.
    missing_files: list[str] = field(default_factory=list)

    @property
    def blob_bytes(self) -> int:
        return sum(b[2] for b in self.blobs)


def _tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    # Full-text index shadow tables repeat text already held elsewhere.
    return [r[0] for r in rows if "_fts" not in r[0]]


def _referenced(conn: sqlite3.Connection, skip_jobs: set[str], skip_sessions: set[str]) -> set[str]:
    """Hashes some row still refers to, ignoring rows this cleanup is about to drop."""
    blob_hashes = {r[0] for r in conn.execute("SELECT sha256 FROM media_blobs")}
    refs: set[str] = set()
    for table in _tables(conn):
        if table == "media_blobs":
            continue
        cols = [(r[1], (r[2] or "").upper()) for r in conn.execute(f'PRAGMA table_info("{table}")')]
        text_cols = [c for c, t in cols if t in ("", "TEXT") or "CHAR" in t or "CLOB" in t]
        if not text_cols:
            continue
        key = None
        skip: set[str] = set()
        if table == "ingest_jobs":
            key, skip = "id", skip_jobs
        elif table == "ingest_artifacts":
            key, skip = "job_id", skip_jobs
        elif table == "guided_sessions":
            key, skip = "id", skip_sessions
        select = ", ".join(f'"{c}"' for c in text_cols)
        for row in conn.execute(f'SELECT {select} FROM "{table}"'):
            values = dict(zip(text_cols, row))
            if key is not None and values.get(key) in skip:
                continue
            for col, val in values.items():
                if not isinstance(val, str) or (table, col) in NOT_BLOB_COLUMNS:
                    continue
                if col.endswith("_sha256"):
                    if val in blob_hashes:
                        refs.add(val)
                elif len(val) >= 64:
                    refs.update(h for h in blob_hashes if h in val)
    return refs


def _only_archived_characters_use(conn: sqlite3.Connection, sha: str) -> bool:
    """True when characters use this file and every one of them is archived.

    An archived character keeps its files (it can be restored), but a file missing from one is
    not worth a warning at every start.
    """
    rows = conn.execute(
        """
        SELECT c.archived_at FROM character_versions v JOIN characters c ON c.id = v.character_id
         WHERE v.primary_portrait_sha256 = :s OR v.voice_ref_sha256 = :s
        UNION ALL
        SELECT c.archived_at FROM character_poses p
          JOIN character_versions v ON v.id = p.version_id
          JOIN characters c ON c.id = v.character_id
         WHERE p.blob_sha256 = :s
        UNION ALL
        SELECT c.archived_at FROM character_inputs i JOIN characters c ON c.id = i.character_id
         WHERE i.source_blob_sha256 = :s OR i.voice_blob_sha256 = :s
        """,
        {"s": sha},
    ).fetchall()
    return bool(rows) and all(r[0] is not None for r in rows)


def plan_cleanup(
    conn: sqlite3.Connection,
    blobs_dir: Path,
    *,
    now: datetime | None = None,
    upload_cache_hours: float = UPLOAD_CACHE_HOURS,
) -> CleanupPlan:
    now = now or datetime.now(timezone.utc)
    cutoff = (now - timedelta(hours=upload_cache_hours)).isoformat()
    plan = CleanupPlan()
    plan.upload_jobs = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM ingest_jobs WHERE status IN ('succeeded', 'failed') "
            "AND COALESCE(finished_at, created_at) < ?",
            (cutoff,),
        )
    ]
    marks = ",".join("?" * len(FINISHED_STUDIO_STATES))
    plan.studio_sessions = [
        r[0]
        for r in conn.execute(
            f"SELECT id FROM guided_sessions WHERE status IN ({marks}) "
            "AND COALESCE(updated_at, created_at) < ?",
            (*FINISHED_STUDIO_STATES, cutoff),
        )
    ]
    refs = _referenced(conn, set(plan.upload_jobs), set(plan.studio_sessions))
    plan.blobs = [
        (r[0], r[1], int(r[2] or 0), r[3])
        for r in conn.execute(
            "SELECT sha256, kind, byte_size, rel_path FROM media_blobs WHERE created_at < ?",
            (cutoff,),
        )
        if r[0] not in refs
    ]
    known = {r[0] for r in conn.execute("SELECT rel_path FROM media_blobs")}
    data_dir = blobs_dir.parent
    going = {b[3] for b in plan.blobs}
    rel_to_sha = {r[1]: r[0] for r in conn.execute("SELECT sha256, rel_path FROM media_blobs")}
    plan.missing_files = sorted(
        rel
        for rel in known
        if rel not in going
        and not (data_dir / rel).is_file()
        and not _only_archived_characters_use(conn, rel_to_sha[rel])
    )
    oldest = (now - timedelta(hours=upload_cache_hours)).timestamp()
    if blobs_dir.is_dir():
        plan.stray_files = sorted(
            p
            for p in blobs_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.relative_to(data_dir).as_posix() not in known
            and p.stat().st_mtime < oldest
        )
    return plan


def drop_rows(conn: sqlite3.Connection, plan: CleanupPlan) -> None:
    """Delete the planned rows; the caller owns the transaction."""
    for job in plan.upload_jobs:
        conn.execute("DELETE FROM ingest_artifacts WHERE job_id = ?", (job,))
        conn.execute("DELETE FROM ingest_jobs WHERE id = ?", (job,))
    for session in plan.studio_sessions:
        conn.execute("DELETE FROM guided_sessions WHERE id = ?", (session,))
    for blob in plan.blobs:
        conn.execute("DELETE FROM media_blobs WHERE sha256 = ?", (blob[0],))


def remove_files(blobs_dir: Path, plan: CleanupPlan) -> None:
    """Delete the planned files; call only after `drop_rows` has committed."""
    for blob in plan.blobs:
        (blobs_dir.parent / blob[3]).unlink(missing_ok=True)
    for path in plan.stray_files:
        path.unlink(missing_ok=True)


def cleanup_stored_media(db: "Database", blobs_dir: Path) -> CleanupPlan:
    """Plan and delete under the write lock, then remove the files. Used at app start."""
    with db.write_tx() as conn:
        plan = plan_cleanup(conn, blobs_dir)
        drop_rows(conn, plan)
    remove_files(blobs_dir, plan)
    if plan.blobs or plan.stray_files or plan.upload_jobs or plan.studio_sessions:
        logger.info("Stored media cleanup: %s", "; ".join(report(plan)))
    for rel in plan.missing_files:
        logger.warning("Stored media in use but missing from disk: %s", rel)
    return plan


def report(plan: CleanupPlan) -> list[str]:
    lines = [
        f"finished uploads to drop: {len(plan.upload_jobs)}",
        f"finished Studio sessions to drop: {len(plan.studio_sessions)}",
    ]
    by_kind: dict[str, list[int]] = {}
    for blob in plan.blobs:
        by_kind.setdefault(blob[1], []).append(blob[2])
    for kind, sizes in sorted(by_kind.items()):
        lines.append(f"unused {kind}: {len(sizes)} files, {sum(sizes) / 1048576:.1f} MiB")
    if plan.stray_files:
        lines.append(f"files on disk with no record: {len(plan.stray_files)}")
    for rel in plan.missing_files:
        lines.append(f"in use but missing from disk: {rel}")
    if not plan.blobs and not plan.stray_files:
        lines.append("no unused files")
    return lines


def main() -> None:
    from talking_head.config import load_config
    from talking_head.db.database import Database

    parser = argparse.ArgumentParser(description="Remove stored media nothing uses")
    parser.add_argument("--config", default=None, help="Path to talking-head.toml")
    parser.add_argument("--delete", action="store_true", help="Delete; without it, only list")
    parser.add_argument("--upload-cache-hours", type=float, default=UPLOAD_CACHE_HOURS)
    args = parser.parse_args()

    data_dir = Path(load_config(args.config).storage.data_dir)
    db = Database(data_dir / "talking_head.db")
    blobs_dir = data_dir / "blobs"
    try:
        with db.read_conn() as conn:
            plan = plan_cleanup(conn, blobs_dir, upload_cache_hours=args.upload_cache_hours)
        for line in report(plan):
            print(line)
        if args.delete:
            with db.write_tx() as conn:
                # Re-plan under the write lock: the app may have saved something since.
                plan = plan_cleanup(conn, blobs_dir, upload_cache_hours=args.upload_cache_hours)
                drop_rows(conn, plan)
            remove_files(blobs_dir, plan)
            print("deleted")
        else:
            print("dry run: nothing deleted (pass --delete)")
    finally:
        db.close()


if __name__ == "__main__":
    main()
