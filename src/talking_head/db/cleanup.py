"""Remove stored media nothing uses: unchosen video frames, old upload videos and their audio,
portraits no character keeps.

Media is stored once per content hash (`db/blobs.py`), so exact copies never pile up; files that
nothing points at do. Two steps:

1. Finished upload jobs older than `UPLOAD_CACHE_HOURS` are dropped. A job is a cache (the same
   video uploaded again reuses it), and it pins its source video, the audio pulled from it and
   every candidate frame. A character made from an upload keeps its own copies of the portrait
   and voice clip it chose. Finished Character Studio sessions are dropped the same way.
2. A stored file is deleted when none of the authoritative FK columns refer to it:
   `character_versions.{primary_portrait_sha256, voice_ref_sha256}`, `character_poses.blob_sha256`,
   `ingest_jobs.source_blob_sha256`, `ingest_artifacts.blob_sha256`, and
   `guided_sessions.{portrait_sha256, full_frame_sha256, voice_ref_sha256}`.
   Projection caches (`registered_voices`, `portrait_mirrors`) use `ON DELETE CASCADE` and never
   pin blobs.

Nothing younger than the cache window is touched: a file is written before its row, and an
upload's frames before the job that refers to them, so a fresh file can look unused for a moment.

Run from the repo root (the default is a dry run that only lists what would go):
    .venv/bin/python -m talking_head.db.cleanup --config talking-head.toml
    .venv/bin/python -m talking_head.db.cleanup --config talking-head.toml --delete
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from talking_head.db.database import Database

logger = logging.getLogger(__name__)

# How long a finished upload stays cached, so the Studio can go back to its frames the same day.
# Reasoned, not measured.
UPLOAD_CACHE_HOURS = 24.0

# Studio sessions in these states are finished; anything else may still be in use.
FINISHED_STUDIO_STATES = ("completed", "abandoned")


@dataclass
class CleanupPlan:
    upload_jobs: list[str] = field(default_factory=list)
    studio_sessions: list[str] = field(default_factory=list)
    blobs: list[tuple[str, str, int, str]] = field(default_factory=list)  # sha, kind, bytes, rel_path
    remote_voices: list[tuple[str, str]] = field(default_factory=list)  # (tts_model, voice_name)
    stray_files: list[Path] = field(default_factory=list)
    # Records still in use whose file is gone: nothing to delete, but the owner should know.
    missing_files: list[str] = field(default_factory=list)

    @property
    def blob_bytes(self) -> int:
        return sum(b[2] for b in self.blobs)


def _referenced(conn: sqlite3.Connection, skip_jobs: set[str], skip_sessions: set[str]) -> set[str]:
    """Return blob SHA-256 hashes referenced by authoritative FK columns (excluding dropped caches)."""
    refs: set[str] = set()

    for col in ("primary_portrait_sha256", "voice_ref_sha256"):
        for r in conn.execute(
            f"SELECT DISTINCT {col} FROM character_versions WHERE {col} IS NOT NULL"
        ):
            refs.add(str(r[0]))

    for r in conn.execute("SELECT DISTINCT blob_sha256 FROM character_poses WHERE blob_sha256 IS NOT NULL"):
        refs.add(str(r[0]))

    for r in conn.execute(
        "SELECT id, source_blob_sha256 FROM ingest_jobs WHERE source_blob_sha256 IS NOT NULL"
    ):
        if str(r[0]) not in skip_jobs:
            refs.add(str(r[1]))

    for r in conn.execute(
        "SELECT job_id, blob_sha256 FROM ingest_artifacts WHERE blob_sha256 IS NOT NULL"
    ):
        if str(r[0]) not in skip_jobs:
            refs.add(str(r[1]))

    for r in conn.execute(
        """
        SELECT id, portrait_sha256, full_frame_sha256, voice_ref_sha256
        FROM guided_sessions
        WHERE portrait_sha256 IS NOT NULL
           OR full_frame_sha256 IS NOT NULL
           OR voice_ref_sha256 IS NOT NULL
        """
    ):
        if str(r[0]) in skip_sessions:
            continue
        for val in r[1:]:
            if val:
                refs.add(str(val))

    return refs


def _only_archived_characters_use(conn: sqlite3.Connection, sha: str) -> bool:
    """True when characters use this file and every one of them is archived."""
    rows = conn.execute(
        """
        SELECT c.archived_at FROM character_versions v JOIN characters c ON c.id = v.character_id
         WHERE v.primary_portrait_sha256 = :s OR v.voice_ref_sha256 = :s
        UNION ALL
        SELECT c.archived_at FROM character_poses p
          JOIN character_versions v ON v.id = p.version_id
          JOIN characters c ON c.id = v.character_id
         WHERE p.blob_sha256 = :s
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
        str(r[0])
        for r in conn.execute(
            "SELECT id FROM ingest_jobs WHERE status IN ('succeeded', 'failed') "
            "AND COALESCE(finished_at, created_at) < ?",
            (cutoff,),
        )
    ]
    marks = ",".join("?" * len(FINISHED_STUDIO_STATES))
    plan.studio_sessions = [
        str(r[0])
        for r in conn.execute(
            f"SELECT id FROM guided_sessions WHERE status IN ({marks}) "
            "AND COALESCE(updated_at, created_at) < ?",
            (*FINISHED_STUDIO_STATES, cutoff),
        )
    ]
    refs = _referenced(conn, set(plan.upload_jobs), set(plan.studio_sessions))
    plan.blobs = [
        (str(r[0]), str(r[1]), int(r[2] or 0), str(r[3]))
        for r in conn.execute(
            "SELECT sha256, kind, byte_size, rel_path FROM media_blobs WHERE created_at < ?",
            (cutoff,),
        )
        if str(r[0]) not in refs
    ]
    doomed_shas = [b[0] for b in plan.blobs]
    if doomed_shas:
        ph = ", ".join("?" for _ in doomed_shas)
        voice_rows = conn.execute(
            f"""
            SELECT DISTINCT rv.tts_model, rv.voice_name
            FROM registered_voices rv
            WHERE rv.source_blob_sha256 IN ({ph})
              AND NOT EXISTS (
                  SELECT 1 FROM character_versions cv
                  WHERE LOWER(cv.voice_id) = LOWER(rv.voice_name)
                    AND cv.voice_source IN ('recorded_clone', 'voice_design')
              )
            """,
            doomed_shas,
        ).fetchall()
        plan.remote_voices = sorted((str(r[0]), str(r[1])) for r in voice_rows)

    known = {str(r[0]) for r in conn.execute("SELECT rel_path FROM media_blobs")}
    data_dir = blobs_dir.parent
    going = {b[3] for b in plan.blobs}
    rel_to_sha = {str(r[1]): str(r[0]) for r in conn.execute("SELECT sha256, rel_path FROM media_blobs")}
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
    """Delete the planned files and prune empty shard dirs; call only after `drop_rows` commits."""
    for blob in plan.blobs:
        (blobs_dir.parent / blob[3]).unlink(missing_ok=True)
    for path in plan.stray_files:
        path.unlink(missing_ok=True)
    if blobs_dir.is_dir():
        for shard_dir in sorted(blobs_dir.iterdir()):
            if shard_dir.is_dir():
                try:
                    shard_dir.rmdir()
                except OSError:
                    pass


async def delete_remote_voices(llm: Any, remote_voices: list[tuple[str, str]]) -> int:
    """Best-effort, offline-safe cleanup of orphaned remote voices after DB commit."""
    if not remote_voices or not getattr(llm, "supports_voice_registry", False):
        return 0
    delete_fn = getattr(llm, "delete_voice", None)
    if delete_fn is None:
        return 0
    removed = 0
    seen_pairs: set[tuple[str, str]] = set()
    for tts_model, voice_name in remote_voices:
        model_key = str(tts_model or "").strip()
        voice_key = str(voice_name or "").strip().lower()
        pair = (model_key, voice_key)
        if not voice_key or pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        try:
            await delete_fn(tts_model, voice_name)
            removed += 1
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                continue
            logger.warning(
                "Could not delete orphaned remote voice %s on %s (continuing): %s",
                voice_name,
                tts_model,
                exc,
            )
    return removed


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
    if plan.remote_voices:
        lines.append(f"orphaned remote voices to delete: {len(plan.remote_voices)}")
    if plan.stray_files:
        lines.append(f"files on disk with no record: {len(plan.stray_files)}")
    for rel in plan.missing_files:
        lines.append(f"in use but missing from disk: {rel}")
    if not plan.blobs and not plan.stray_files:
        lines.append("no unused files")
    return lines


def _resolve_cli_data_dir(config_path: str | None) -> Path:
    from talking_head.config import StorageConfig, load_config

    cfg = load_config(config_path)
    env_data_dir = os.environ.get("TALKING_HEAD_DATA_DIR", "").strip()
    default_data_dir = StorageConfig.model_fields["data_dir"].default
    if (
        env_data_dir
        and cfg.storage.data_dir == default_data_dir
        and not cfg.is_explicit("storage", "data_dir")
    ):
        return Path(env_data_dir)
    return Path(cfg.storage.data_dir)


def _cleanup_remote_voices_cli(
    config_path: str | None, remote_voices: list[tuple[str, str]]
) -> None:
    import asyncio

    from talking_head.clients.heylook import create_llm_client
    from talking_head.config import load_config

    cfg = load_config(config_path)
    if cfg.heylook.backend == "mock":
        return

    async def _run() -> int:
        llm = create_llm_client(cfg.heylook)
        try:
            return await delete_remote_voices(llm, remote_voices)
        finally:
            await llm.aclose()

    try:
        removed = asyncio.run(_run())
        print(f"deleted {removed} orphaned remote voice(s) on heylook")
    except Exception as exc:
        logger.warning("Remote voice cleanup on heylook failed: %s", exc)
        print(f"warning: remote voice cleanup on heylook failed: {exc}")


def main(argv: list[str] | None = None) -> int:
    import sys
    from talking_head.db.database import Database, IncompatibleSchemaError

    parser = argparse.ArgumentParser(description="Remove stored media nothing uses")
    parser.add_argument("--config", default=None, help="Path to talking-head.toml")
    parser.add_argument("--delete", action="store_true", help="Delete; without it, only list")
    parser.add_argument("--upload-cache-hours", type=float, default=UPLOAD_CACHE_HOURS)
    args = parser.parse_args(argv)

    data_dir = _resolve_cli_data_dir(args.config)
    db_file = data_dir / "talking_head.db"
    if not db_file.is_file():
        print(f"Database file not found: {db_file}", file=sys.stderr)
        return 2
    db = Database(db_file)
    blobs_dir = data_dir / "blobs"
    try:
        try:
            db.assert_compatible_schema()
        except IncompatibleSchemaError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        with db.read_conn() as conn:
            plan = plan_cleanup(conn, blobs_dir, upload_cache_hours=args.upload_cache_hours)
        for line in report(plan):
            print(line)
        if args.delete:
            with db.write_tx() as conn:
                plan = plan_cleanup(conn, blobs_dir, upload_cache_hours=args.upload_cache_hours)
                drop_rows(conn, plan)
            remove_files(blobs_dir, plan)
            print("deleted")
            if plan.remote_voices:
                _cleanup_remote_voices_cli(args.config, plan.remote_voices)
        else:
            print("dry run: nothing deleted (pass --delete)")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    main()
