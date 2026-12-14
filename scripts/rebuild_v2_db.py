#!/usr/bin/env python3
"""Rebuild a clean-slate v2 SQLite database + blob store from a v1 `data/` backup.

Reads the source v1 database strictly read-only (`PRAGMA query_only = ON`, compatible with
closed WAL DBs), carries over:
  - All `profiles`
  - All active `characters` (`archived_at IS NULL`) at their active version snapshot (reset
    to `version_num = 1`), preserving built-in update-tracking provenance via v2 `origin`
  - All `character_poses` for carried versions (skipping any missing blob files safely)
  - All active `character_memories` (`active = 1`) + `memory_embeddings`
  - Referenced `media_blobs` (re-ingested through v2 `BlobStore` to repair missing dimensions,
    WAV duration/sample_rate, and MIME types; missing blob files are tolerated with warnings)
  - Referenced `registered_voices` and `portrait_mirrors` (migrated from `derived_caches`)

Usage:
    .venv/bin/python scripts/rebuild_v2_db.py --from-backup data.v1.bak --data-dir data
    .venv/bin/python scripts/rebuild_v2_db.py --data-dir data --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from talking_head.db import BlobStore, Database, Repository  # noqa: E402
from talking_head.db.repository import (  # noqa: E402
    _PERSONA_UPDATE_KEPT_NOTE,
    _SEED_NOTE,
    _SHEET_UPDATE_KEPT_NOTE,
    _SHEET_UPDATE_NOTE,
    _clean_custom_extras,
    _clean_float_or_none,
    _clean_tts_prosody,
    _clean_tts_sampling,
    _json_loads_safe,
    _resolve_voice_source,
    canonical_version_content_sha256,
)

_V1_SHIPPED_NOTES = frozenset({_SEED_NOTE, _SHEET_UPDATE_NOTE})
_V1_SHEET_BASELINE_NOTES = _V1_SHIPPED_NOTES | {_SHEET_UPDATE_KEPT_NOTE}
_V1_PERSONA_BASELINE_NOTES = _V1_SHEET_BASELINE_NOTES | {_PERSONA_UPDATE_KEPT_NOTE}


def _open_v1_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"Source v1 database not found: {db_path}")
    conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _v1_sheet_tuple(row: sqlite3.Row) -> tuple[str, str, str, str, str]:
    keys = set(row.keys())
    ov_raw = row["v_engine_overrides_json"] if "v_engine_overrides_json" in keys else row["engine_overrides_json"]
    ov = _json_loads_safe(ov_raw, {})
    qtts = (ov.get("qwen3_tts") if isinstance(ov, dict) else {}) or {}
    return (
        str((row["v_name"] if "v_name" in keys else row["name"]) or "").strip(),
        str((row["v_tagline"] if "v_tagline" in keys else row["tagline"]) or "").strip(),
        str((row["v_badge"] if "v_badge" in keys else row["badge"]) or "").strip(),
        str((row["v_system_prompt"] if "v_system_prompt" in keys else row["system_prompt"]) or "").strip(),
        str(qtts.get("instruct") or "").strip(),
    )


def _v1_builtin_origin(conn: sqlite3.Connection, char_id: str, ver_row: sqlite3.Row) -> str:
    keys = set(ver_row.keys())
    note = str((ver_row["v_change_note"] if "v_change_note" in keys else ver_row["change_note"]) or "")
    if note == _SEED_NOTE:
        return "builtin_seed"
    if note == _SHEET_UPDATE_NOTE:
        return "builtin_update"

    sheet = _v1_sheet_tuple(ver_row)
    p_notes = sorted(_V1_PERSONA_BASELINE_NOTES)
    p_marks = ",".join("?" for _ in p_notes)
    p_base = conn.execute(
        f"""
        SELECT name, tagline, badge, system_prompt, engine_overrides_json
        FROM character_versions
        WHERE character_id = ? AND change_note IN ({p_marks})
        ORDER BY version_num DESC LIMIT 1
        """,
        (char_id, *p_notes),
    ).fetchone()
    persona_unedited = p_base is not None and sheet[:4] == _v1_sheet_tuple(p_base)[:4]
    if not persona_unedited:
        return "user_edit"

    s_notes = sorted(_V1_SHEET_BASELINE_NOTES)
    s_marks = ",".join("?" for _ in s_notes)
    s_base = conn.execute(
        f"""
        SELECT name, tagline, badge, system_prompt, engine_overrides_json
        FROM character_versions
        WHERE character_id = ? AND change_note IN ({s_marks})
        ORDER BY version_num DESC LIMIT 1
        """,
        (char_id, *s_notes),
    ).fetchone()
    style_unedited = s_base is not None and sheet[4] == _v1_sheet_tuple(s_base)[4]
    return "builtin_update_kept_other" if style_unedited else "builtin_update_kept_style"


def _infer_nonbuiltin_origin(change_note: str, voice_source: str) -> str:
    low = (change_note or "").lower()
    if voice_source == "recorded_clone" and "cloned" in low:
        return "voice_clone"
    if voice_source == "voice_design" and "designed" in low:
        return "voice_design"
    if "imported bundle" in low:
        return "bundle_import"
    if "mirror pass" in low:
        return "mirror_pass"
    if "synced prompt" in low:
        return "preset_sync"
    return "user_edit"


def rebuild_v2_database(
    *,
    src_dir: Path,
    dst_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build a clean v2 database + blob store in staging from `src_dir`, then swap into `dst_dir`."""
    src_db_path = src_dir / "talking_head.db"
    src_conn = _open_v1_readonly(src_db_path)

    src_tables = {
        str(r[0])
        for r in src_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    has_character_inputs = "character_inputs" in src_tables
    has_derived_caches = "derived_caches" in src_tables
    has_memory_embeddings = "memory_embeddings" in src_tables

    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{dst_dir.name}.v2.staging.", dir=str(dst_dir.parent))
    )
    warnings: list[str] = []
    missing_blobs: list[str] = []
    carried_blobs: dict[str, str] = {}
    db: Database | None = None

    try:
        db = Database(staging / "talking_head.db")
        db.migrate()
        blobs = BlobStore(staging, db)
        repo = Repository(db, blobs)

        v1_blobs: dict[str, sqlite3.Row] = {
            str(r["sha256"]): r
            for r in src_conn.execute("SELECT * FROM media_blobs").fetchall()
        }

        def _copy_blob(sha: str | None, *, fallback_kind: str) -> str | None:
            if not sha:
                return None
            if sha in carried_blobs:
                return carried_blobs[sha]
            brow = v1_blobs.get(sha)
            if brow is None:
                warnings.append(f"Missing media_blobs row for {sha[:12]}")
                missing_blobs.append(sha)
                return None
            rel = str(brow["rel_path"] or "")
            src_file = src_dir / rel
            if not src_file.is_file():
                warnings.append(f"Missing blob file on disk ({rel}); dropping stale reference")
                missing_blobs.append(sha)
                return None
            kind = str(brow["kind"] or fallback_kind)
            if kind not in ("portrait", "pose", "video_mp4", "audio_raw", "audio_isolated"):
                kind = fallback_kind
            new_sha = blobs.put_bytes(
                src_file.read_bytes(),
                kind=kind,
                mime_type=str(brow["mime_type"] or "application/octet-stream"),
                ext=str(brow["ext"] or src_file.suffix.lstrip(".") or "bin"),
                width=brow["width"],
                height=brow["height"],
                duration_ms=brow["duration_ms"],
                sample_rate=brow["sample_rate"],
                meta=_json_loads_safe(brow["meta_json"], {}),
            )
            if brow["created_at"]:
                with db.write_tx() as wconn:
                    wconn.execute(
                        "UPDATE media_blobs SET created_at = ? WHERE sha256 = ?",
                        (str(brow["created_at"]), new_sha),
                    )
            carried_blobs[sha] = new_sha
            return new_sha

        # 1. Profiles
        v1_profiles = src_conn.execute("SELECT * FROM profiles ORDER BY created_at ASC").fetchall()
        carried_profile_ids: set[str] = set()
        with db.write_tx() as wconn:
            for pr in v1_profiles:
                wconn.execute(
                    """
                    INSERT INTO profiles(
                        id, display_name, role, external_sub, email, prefs_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pr["id"],
                        pr["display_name"],
                        pr["role"],
                        pr["external_sub"],
                        pr["email"],
                        pr["prefs_json"] or "{}",
                        pr["created_at"],
                        pr["updated_at"],
                    ),
                )
                carried_profile_ids.add(str(pr["id"]))
        if "family" not in carried_profile_ids:
            repo.ensure_default_profile()
            carried_profile_ids.add("family")

        # 2. Active characters (latest active version only, reset to version_num=1)
        active_chars = src_conn.execute(
            """
            SELECT c.*,
                   v.id AS v_id, v.version_num AS v_num, v.change_note AS v_change_note,
                   v.generator_model AS v_generator_model, v.name AS v_name,
                   v.tagline AS v_tagline, v.badge AS v_badge, v.greeting AS v_greeting,
                   v.system_prompt AS v_system_prompt,
                   v.primary_portrait_sha256 AS v_portrait_sha,
                   v.voice_mode AS v_voice_mode, v.voice_id AS v_voice_id,
                   v.voice_ref_sha256 AS v_voice_ref_sha, v.voice_ref_text AS v_voice_ref_text,
                   v.speech_speed AS v_speed, v.speech_pitch_semitones AS v_pitch,
                   v.voice_fx_preset AS v_fx,
                   v.engine_overrides_json AS v_engine_overrides_json,
                   v.starter_hooks_json AS v_starter_hooks_json,
                   v.extras_json AS v_extras_json,
                   v.created_at AS v_created_at
            FROM characters c
            JOIN character_versions v ON v.id = c.active_version_id
            WHERE c.archived_at IS NULL
            ORDER BY c.is_builtin DESC, c.created_at ASC
            """
        ).fetchall()

        carried_char_ids: set[str] = set()
        carried_slugs: list[str] = []
        archived_skipped = int(
            src_conn.execute("SELECT COUNT(*) FROM characters WHERE archived_at IS NOT NULL").fetchone()[0]
        )

        for cr in active_chars:
            cid = str(cr["id"])
            slug = str(cr["slug"])
            carried_char_ids.add(cid)
            carried_slugs.append(slug)

            # Pull lightweight input provenance if character_inputs exists.
            input_kind = "builtin" if cr["is_builtin"] else "manual"
            raw_idea_text = ""
            guided_session_id: str | None = None
            if has_character_inputs:
                inp = src_conn.execute(
                    "SELECT input_kind, raw_idea_text, extras_json FROM character_inputs "
                    "WHERE character_id = ? ORDER BY created_at DESC LIMIT 1",
                    (cid,),
                ).fetchone()
                if inp is not None:
                    cand_kind = str(inp["input_kind"] or input_kind)
                    if cand_kind in (
                        "manual", "text", "photo", "video", "audio", "mixed",
                        "webcam_snap", "mp4_clip", "fork", "toml_import", "builtin",
                    ):
                        input_kind = cand_kind
                    raw_idea_text = str(inp["raw_idea_text"] or "")
                    iext = _json_loads_safe(inp["extras_json"], {})
                    if isinstance(iext, dict) and iext.get("guided_session_id"):
                        guided_session_id = str(iext["guided_session_id"]).strip() or None

            extras = _json_loads_safe(cr["v_extras_json"], {})
            if not isinstance(extras, dict):
                extras = {}
            overrides = _json_loads_safe(cr["v_engine_overrides_json"], {})
            if not isinstance(overrides, dict):
                overrides = {}
            qtts = overrides.get("qwen3_tts") if isinstance(overrides.get("qwen3_tts"), dict) else {}
            llm_ov = overrides.get("llm") if isinstance(overrides.get("llm"), dict) else {}

            portrait_sha = _copy_blob(cr["v_portrait_sha"], fallback_kind="portrait")
            voice_ref_sha = _copy_blob(cr["v_voice_ref_sha"], fallback_kind="audio_isolated")

            voice_mode = str(cr["v_voice_mode"] or "custom_voice")
            voice_id = str(cr["v_voice_id"] or "default").strip() or "default"
            voice_ref_text = str(cr["v_voice_ref_text"] or "")
            voice_design_prompt = str(extras.get("voice_design_description") or "").strip()
            voice_source = _resolve_voice_source(
                voice_mode=voice_mode,
                raw_voice_source=extras.get("voice_source"),
                voice_design_prompt=voice_design_prompt,
            )
            if voice_mode == "cloned_voice" and cr["v_voice_ref_sha"] and voice_ref_sha is None:
                warnings.append(
                    f"Clone audio missing for active character {slug!r}; reset to built-in default voice"
                )
                voice_source = "builtin"
                voice_id = "default"
                voice_design_prompt = ""

            appearance_summary = str(extras.get("appearance_summary") or "").strip()
            show_own_portrait = bool(extras.get("show_own_portrait", True))
            dumb_mode = bool(extras.get("dumb_mode", False))
            llm_temp = _clean_float_or_none(llm_ov.get("temperature"))
            tts_instruct = str((qtts or {}).get("instruct") or "").strip()
            tts_prosody = _clean_tts_prosody(overrides.get("tts_prosody"))
            tts_sampling = _clean_tts_sampling(qtts)
            raw_dyn = extras.get("dynamic_emotion_instruct")
            dyn_mood = raw_dyn if isinstance(raw_dyn, bool) else None
            starter_hooks = _json_loads_safe(cr["v_starter_hooks_json"], [])
            if not isinstance(starter_hooks, list):
                starter_hooks = []
            custom_extras = _clean_custom_extras(extras)

            if cr["is_builtin"]:
                origin = _v1_builtin_origin(src_conn, cid, cr)
            else:
                origin = _infer_nonbuiltin_origin(str(cr["v_change_note"] or ""), voice_source)

            # Copy poses from the v1 active version.
            poses_to_write: list[tuple[str, str, str, int]] = []
            for pr in src_conn.execute(
                "SELECT pose_key, blob_sha256, crop_json, sort_order FROM character_poses "
                "WHERE version_id = ? ORDER BY sort_order ASC, pose_key ASC",
                (cr["v_id"],),
            ).fetchall():
                copied_pose = _copy_blob(pr["blob_sha256"], fallback_kind="pose")
                if copied_pose is not None:
                    poses_to_write.append(
                        (
                            str(pr["pose_key"]),
                            copied_pose,
                            str(pr["crop_json"] or "{}"),
                            int(pr["sort_order"] or 0),
                        )
                    )
            if portrait_sha and not any(p[0] == "default" for p in poses_to_write):
                poses_to_write.insert(0, ("default", portrait_sha, "{}", 0))

            csha = canonical_version_content_sha256(
                name=str(cr["v_name"]).strip(),
                tagline=str(cr["v_tagline"] or "").strip(),
                badge=str(cr["v_badge"] or "LIVE").strip(),
                greeting=str(cr["v_greeting"] or "").strip(),
                system_prompt=str(cr["v_system_prompt"] or ""),
                appearance_summary=appearance_summary,
                show_own_portrait=show_own_portrait,
                dumb_mode=dumb_mode,
                llm_temperature=llm_temp,
                primary_portrait_sha256=portrait_sha,
                voice_source=voice_source,
                voice_id=voice_id,
                voice_ref_sha256=voice_ref_sha,
                voice_ref_text=voice_ref_text,
                voice_design_prompt=voice_design_prompt,
                tts_instruct=tts_instruct,
                tts_prosody=tts_prosody,
                tts_sampling=tts_sampling,
                dynamic_mood_enabled=dyn_mood,
                speech_speed=float(cr["v_speed"] or 1.0),
                speech_pitch_semitones=float(cr["v_pitch"] or 0.0),
                voice_fx_preset=str(cr["v_fx"] or "none"),
                starter_hooks=[str(h) for h in starter_hooks],
                custom_extras=custom_extras,
                poses=[(k, b, cjson, so) for k, b, cjson, so in poses_to_write],
            )

            new_ver_id = str(cr["v_id"])
            with db.write_tx() as wconn:
                wconn.execute(
                    """
                    INSERT INTO characters(
                        id, slug, display_name, active_version_id, is_builtin,
                        input_kind, raw_idea_text, guided_session_id,
                        heylook_preset_id, heylook_preset_name, heylook_preset_synced_sha256,
                        tags_json, memory_enabled, row_version,
                        archived_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        cid,
                        slug,
                        str(cr["v_name"]).strip() or str(cr["display_name"]),
                        new_ver_id,
                        int(cr["is_builtin"]),
                        input_kind,
                        raw_idea_text,
                        guided_session_id,
                        cr["heylook_preset_id"],
                        cr["heylook_preset_name"],
                        cr["heylook_preset_synced_sha256"],
                        str(cr["tags_json"] or "[]"),
                        int(cr["memory_enabled"]),
                        int(cr["row_version"] or 1),
                        str(cr["created_at"]),
                        str(cr["updated_at"]),
                    ),
                )
                wconn.execute(
                    """
                    INSERT INTO character_versions(
                        id, character_id, version_num, parent_version_id, origin, change_note,
                        content_sha256, generator_model, name, tagline, badge, greeting,
                        system_prompt, appearance_summary, show_own_portrait, dumb_mode,
                        llm_temperature, primary_portrait_sha256, voice_source, voice_id,
                        voice_ref_sha256, voice_ref_text, voice_design_prompt, tts_instruct,
                        tts_prosody_json, tts_sampling_json, dynamic_mood_enabled,
                        speech_speed, speech_pitch_semitones, voice_fx_preset,
                        starter_hooks_json, extras_json, created_at
                    ) VALUES (?, ?, 1, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_ver_id,
                        cid,
                        origin,
                        str(cr["v_change_note"] or "Rebuilt v2 baseline"),
                        csha,
                        cr["v_generator_model"],
                        str(cr["v_name"]).strip(),
                        str(cr["v_tagline"] or "").strip(),
                        str(cr["v_badge"] or "LIVE").strip(),
                        str(cr["v_greeting"] or "").strip(),
                        str(cr["v_system_prompt"] or ""),
                        appearance_summary,
                        1 if show_own_portrait else 0,
                        1 if dumb_mode else 0,
                        llm_temp,
                        portrait_sha,
                        voice_source,
                        voice_id,
                        voice_ref_sha,
                        voice_ref_text,
                        voice_design_prompt,
                        tts_instruct,
                        json.dumps(tts_prosody),
                        json.dumps(tts_sampling),
                        (1 if dyn_mood else 0) if dyn_mood is not None else None,
                        float(cr["v_speed"] or 1.0),
                        float(cr["v_pitch"] or 0.0),
                        str(cr["v_fx"] or "none"),
                        json.dumps(starter_hooks),
                        json.dumps(custom_extras),
                        str(cr["v_created_at"] or cr["created_at"]),
                    ),
                )
                for pkey, bsha, cjson, sorder in poses_to_write:
                    wconn.execute(
                        "INSERT INTO character_poses(version_id, pose_key, blob_sha256, crop_json, sort_order) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (new_ver_id, pkey, bsha, cjson, sorder),
                    )

        # 3. Active memories + memory_embeddings
        carried_memory_ids: set[str] = set()
        mem_rows = src_conn.execute(
            "SELECT * FROM character_memories WHERE active = 1 ORDER BY created_at ASC, id ASC"
        ).fetchall()
        with db.write_tx() as wconn:
            for mr in mem_rows:
                if str(mr["character_id"]) not in carried_char_ids:
                    continue
                if str(mr["profile_id"]) not in carried_profile_ids:
                    continue
                wconn.execute(
                    """
                    INSERT INTO character_memories(
                        id, character_id, profile_id, category, fact_text,
                        pinned, active, source_session_id, source_turn_id, superseded_by_id,
                        row_version, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, NULL, NULL, NULL, ?, ?, ?)
                    """,
                    (
                        mr["id"],
                        mr["character_id"],
                        mr["profile_id"],
                        mr["category"],
                        mr["fact_text"],
                        int(mr["pinned"] or 0),
                        int(mr["row_version"] or 1),
                        mr["created_at"],
                        mr["updated_at"],
                    ),
                )
                carried_memory_ids.add(str(mr["id"]))

            if has_memory_embeddings and carried_memory_ids:
                for er in src_conn.execute("SELECT * FROM memory_embeddings").fetchall():
                    if str(er["memory_id"]) not in carried_memory_ids:
                        continue
                    wconn.execute(
                        """
                        INSERT INTO memory_embeddings(
                            memory_id, model_id, runtime, dimensions, fact_sha256, vector_blob, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            er["memory_id"],
                            er["model_id"],
                            er["runtime"],
                            int(er["dimensions"]),
                            er["fact_sha256"],
                            er["vector_blob"],
                            er["created_at"],
                        ),
                    )

        # 4. Registered voices + portrait mirrors for carried blobs only
        voices_migrated = 0
        mirrors_migrated = 0
        if has_derived_caches:
            with db.write_tx() as wconn:
                for dc in src_conn.execute(
                    "SELECT * FROM derived_caches ORDER BY last_used_at ASC"
                ).fetchall():
                    new_sha = carried_blobs.get(str(dc["source_blob_sha256"]))
                    if not new_sha:
                        continue
                    ckey = str(dc["cache_key"] or "")
                    bid = str(dc["backend_id"] or "")
                    bver = str(dc["backend_version"] or "")
                    ext_ref = str(dc["external_ref"] or "")
                    meta = _json_loads_safe(dc["meta_json"], {})
                    if not isinstance(meta, dict):
                        meta = {}
                    status = str(dc["status"] or "ready")
                    if status not in ("ready", "stale", "failed"):
                        status = "ready"
                    if bid == "heylook_audio" or ckey.startswith("voice:"):
                        vname = ext_ref or str(meta.get("voice_name") or "")
                        if not bver or not vname:
                            continue
                        origin = (
                            "auto_sync"
                            if meta.get("auto_synced")
                            else ("voice_design" if meta.get("source") == "voice_design" else "upload")
                        )
                        wconn.execute(
                            """
                            INSERT INTO registered_voices(
                                tts_model, voice_name, source_blob_sha256, ref_text,
                                origin, status, created_at, last_used_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(tts_model, voice_name) DO UPDATE SET
                                source_blob_sha256 = excluded.source_blob_sha256,
                                ref_text = excluded.ref_text,
                                origin = excluded.origin,
                                status = excluded.status,
                                last_used_at = excluded.last_used_at
                            """,
                            (
                                bver,
                                vname,
                                new_sha,
                                str(meta.get("ref_text") or ""),
                                origin,
                                status,
                                str(dc["created_at"]),
                                str(dc["last_used_at"]),
                            ),
                        )
                        voices_migrated += 1
                    elif bid == "heylook_mirror" or ckey.startswith("mirror:"):
                        summary = str(meta.get("appearance_summary") or ext_ref).strip()
                        if not bver or not summary:
                            continue
                        wconn.execute(
                            """
                            INSERT INTO portrait_mirrors(
                                portrait_sha256, model_id, appearance_summary,
                                width, height, est_tokens, status, created_at, last_used_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(portrait_sha256, model_id) DO UPDATE SET
                                appearance_summary = excluded.appearance_summary,
                                status = excluded.status,
                                last_used_at = excluded.last_used_at
                            """,
                            (
                                new_sha,
                                bver,
                                summary,
                                meta.get("width"),
                                meta.get("height"),
                                meta.get("est_tokens"),
                                status,
                                str(dc["created_at"]),
                                str(dc["last_used_at"]),
                            ),
                        )
                        mirrors_migrated += 1

        # 5. Seed defaults (ensures built-ins present + updated cleanly) & integrity checks
        repo.seed_defaults()
        with db.read_conn() as rconn:
            ic = rconn.execute("PRAGMA integrity_check;").fetchone()[0]
            if str(ic).lower() != "ok":
                raise RuntimeError(f"Rebuilt v2 integrity_check failed: {ic}")
            fkc = rconn.execute("PRAGMA foreign_key_check;").fetchall()
            if fkc:
                raise RuntimeError(f"Rebuilt v2 foreign_key_check failed: {[tuple(r) for r in fkc]}")
            final_counts = {
                tbl: int(rconn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
                for tbl in (
                    "profiles",
                    "characters",
                    "character_versions",
                    "character_poses",
                    "character_memories",
                    "memory_embeddings",
                    "media_blobs",
                    "registered_voices",
                    "portrait_mirrors",
                )
            }
        db.close()
        db = None

        summary = {
            "dry_run": dry_run,
            "archived_characters_skipped": archived_skipped,
            "active_character_slugs": carried_slugs,
            "missing_blobs_count": len(missing_blobs),
            "voices_migrated": voices_migrated,
            "mirrors_migrated": mirrors_migrated,
            "warnings": warnings,
            "v2_counts": final_counts,
        }

        if dry_run:
            shutil.rmtree(staging, ignore_errors=True)
            return summary

        old_tmp: Path | None = None
        if dst_dir.exists():
            old_tmp = Path(
                tempfile.mkdtemp(prefix=f".{dst_dir.name}.v1.old.", dir=str(dst_dir.parent))
            )
            shutil.rmtree(old_tmp)
            os.replace(dst_dir, old_tmp)
        try:
            os.replace(staging, dst_dir)
        except BaseException:
            if old_tmp is not None and old_tmp.exists() and not dst_dir.exists():
                os.replace(old_tmp, dst_dir)
            raise
        if old_tmp is not None and old_tmp.exists():
            shutil.rmtree(old_tmp, ignore_errors=True)
        return summary
    except BaseException:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        src_conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument(
        "--from-backup",
        type=Path,
        default=None,
        help="Existing v1 backup directory to read from (instead of copying --data-dir first)",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Where to copy --data-dir before rebuilding when --from-backup is omitted",
    )
    parser.add_argument("--dry-run", action="store_true", help="Build in temp staging and discard")
    args = parser.parse_args(argv)

    data_dir = args.data_dir
    if args.from_backup is not None:
        src_dir = args.from_backup
    else:
        backup_dir = args.backup_dir or data_dir.with_name(f"{data_dir.name}.v1.bak")
        if args.dry_run:
            src_dir = data_dir
        else:
            if backup_dir.exists():
                print(
                    f"Error: backup directory {backup_dir} already exists; pass --from-backup {backup_dir} or choose --backup-dir",
                    file=sys.stderr,
                )
                return 2
            shutil.copytree(data_dir, backup_dir)
            src_dir = backup_dir

    result = rebuild_v2_database(src_dir=src_dir, dst_dir=data_dir, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
