"""Unit and integration tests for the clean-slate v2 SQLite schema, storage, and tooling."""

from __future__ import annotations

import base64
import io
import sqlite3
import sys
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from talking_head.db import BlobStore, Database, IncompatibleSchemaError, Repository
from talking_head.protocol import TurnMetrics

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import export_turn_telemetry, rebuild_v2_db  # noqa: E402

# Minimal valid 2x3 PNG encoded on the fly via base64 (1x1 transparent PNG) + 16kHz mono WAV builder.
_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def _make_wav_bytes(*, sample_rate: int = 16000, frames: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def test_legacy_v1_db_raises_incompatible_schema_error_without_mutation(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
    conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (1, '2026-01-01T00:00:00Z')")
    conn.execute("CREATE TABLE character_inputs (id TEXT PRIMARY KEY)")
    conn.execute("CREATE TABLE app_preset_seeds (preset_key TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()

    db = Database(db_path)
    try:
        with pytest.raises(IncompatibleSchemaError, match="rebuild_v2_db.py"):
            db.migrate()
        with db.read_conn() as rconn:
            assert int(rconn.execute("PRAGMA user_version;").fetchone()[0]) == 0
            vers = [r[0] for r in rconn.execute("SELECT version FROM schema_migrations").fetchall()]
            assert vers == [1]
    finally:
        db.close()


def test_blob_store_probes_headers_and_deduplicates_same_sha_extensions(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    try:
        # 1. Generic MIME + missing dims/timing get populated from headers automatically.
        img_sha = blobs.put_bytes(
            _PNG_1X1,
            kind="portrait",
            mime_type="application/octet-stream",
            ext="png",
        )
        img_meta = blobs.get_metadata(img_sha)
        assert img_meta is not None
        assert img_meta["mime_type"] == "image/png"
        assert img_meta["width"] == 1
        assert img_meta["height"] == 1

        wav_bytes = _make_wav_bytes(sample_rate=24000, frames=12000)  # 500 ms
        wav_sha = blobs.put_bytes(
            wav_bytes,
            kind="audio_isolated",
            mime_type="application/octet-stream",
            ext="wav",
        )
        wav_meta = blobs.get_metadata(wav_sha)
        assert wav_meta is not None
        assert wav_meta["mime_type"] == "audio/wav"
        assert wav_meta["sample_rate"] == 24000
        assert wav_meta["duration_ms"] == 500

        # 2. Same SHA uploaded again under a different ext reuses existing file without duplicate on disk.
        again_sha = blobs.put_bytes(
            _PNG_1X1,
            kind="portrait",
            mime_type="image/png",
            ext="bin",
        )
        assert again_sha == img_sha
        shard_files = list((tmp_path / "blobs" / img_sha[:2]).glob(f"{img_sha}.*"))
        assert len(shard_files) == 1
        assert shard_files[0].suffix == ".png"
    finally:
        db.close()


def test_patch_character_metadata_only_noop_and_content_hash(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    try:
        char = repo.create_character(
            name="Lyra",
            tagline="Acoustic tinkerer",
            system_prompt="You are Lyra.",
            tts_instruct="Bright warm tone.",
            tts_prosody={"warm": 0.4},
            dumb_mode=True,
        )
        assert char["version_count"] == 1
        v1_id = char["active_version_id"]
        v1_sha = char["active_version"]["content_sha256"]
        assert v1_sha

        # 1. Identical save is a complete no-op (does not mint version or bump row_version).
        noop = repo.patch_character(
            char["id"],
            row_version=char["row_version"],
            updates={"tagline": "Acoustic tinkerer", "tts_prosody": {"warm": 0.4}},
        )
        assert noop["row_version"] == 1
        assert noop["version_count"] == 1
        assert noop["active_version_id"] == v1_id

        # 2. Character-level metadata updates in place without minting a version.
        meta_upd = repo.patch_character(
            char["id"],
            row_version=noop["row_version"],
            updates={
                "tags": ["custom", "music"],
                "memory_enabled": False,
                "heylook_preset_id": "preset_lyra_1",
            },
        )
        assert meta_upd["row_version"] == 2
        assert meta_upd["version_count"] == 1
        assert meta_upd["active_version_id"] == v1_id
        assert meta_upd["tags"] == ["custom", "music"]
        assert meta_upd["memory_enabled"] is False
        assert meta_upd["heylook_preset_id"] == "preset_lyra_1"

        # 3. Promoted content change mints v2 with new canonical content_sha256.
        v2 = repo.patch_character(
            char["id"],
            row_version=meta_upd["row_version"],
            updates={"tts_prosody": {"warm": 0.7}, "dumb_mode": False},
        )
        assert v2["row_version"] == 3
        assert v2["version_count"] == 2
        assert v2["active_version_id"] != v1_id
        assert v2["active_version"]["content_sha256"] != v1_sha
        assert v2["active_version"]["tts_prosody"] == {"warm": 0.7}
        assert v2["active_version"]["dumb_mode"] is False
    finally:
        db.close()


def test_turns_fts_triggers_ephemeral_purge_and_fts5_rebuild_zero_residue(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    try:
        # 1. Ephemeral session stays excluded from turns_fts.
        repo.create_session(
            session_id="sess-eph-1",
            profile_id="family",
            character_id="dirk",
            ephemeral=True,
            active_llm_model="Qwen4-test",
        )
        repo.record_turn(
            turn_id="turn-eph-1",
            session_id="sess-eph-1",
            seq_num=1,
            character_version_id="ver-dirk-1",
            trigger_kind="text",
            user_text="secretzirconium question",
            assistant_text="secretzirconium answer",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(turn_id="turn-eph-1", started_at_ms=10.0, llm_ttft_ms=85.0),
        )
        with db.read_conn() as rconn:
            # External-content FTS5 `SELECT * FROM turns_fts` without MATCH reads `turns`,
            # so inspect the inverted index (`MATCH` + shadow tables `turns_fts_docsize`/`idx`).
            assert rconn.execute("SELECT COUNT(*) FROM turns_fts_docsize").fetchone()[0] == 0
            assert rconn.execute("SELECT COUNT(*) FROM turns_fts_idx").fetchone()[0] == 0
            assert rconn.execute("SELECT rowid FROM turns_fts WHERE turns_fts MATCH 'secretzirconium'").fetchall() == []
        assert repo.search_turns("secretzirconium") == []

        # 2. Promoting atomically indexes into turns_fts; editing + demoting updates FTS5 triggers cleanly.
        assert repo.promote_session_to_saved("sess-eph-1") is True
        assert len(repo.search_turns("secretzirconium", profile_id="family")) == 1

        # Exercise turns_fts_au_saved trigger.
        with db.write_tx() as wconn:
            wconn.execute(
                "UPDATE turns SET assistant_text = 'updatedplatina answer' WHERE id = 'turn-eph-1'"
            )
        assert repo.search_turns("updatedplatina", profile_id="family")
        assert repo.search_turns("secretzirconium", profile_id="family")  # user_text still matches

        # 3. Separate ephemeral session purged keeps anonymous turn_metrics & truncates WAL cleanly.
        repo.create_session(
            session_id="sess-eph-purge",
            profile_id="family",
            character_id="dirk",
            ephemeral=True,
            active_llm_model="Qwen4-test",
        )
        repo.record_turn(
            turn_id="turn-eph-purge",
            session_id="sess-eph-purge",
            seq_num=1,
            character_version_id="ver-dirk-1",
            trigger_kind="voice",
            user_text="burnafterreading token",
            assistant_text="ephemeral reply",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(
                turn_id="turn-eph-purge",
                started_at_ms=20.0,
                llm_ttft_ms=92.5,
                llm_cache_outcome="reused",
            ),
        )
        purge_res = repo.purge_ephemeral_sessions()
        assert purge_res["purged_sessions"] == 1
        assert purge_res["purged_turns"] == 1
        assert purge_res["wal_busy"] == 0
        with db.read_conn() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM turns WHERE id = 'turn-eph-purge'").fetchone()[0] == 0
            tm = rconn.execute(
                "SELECT turn_id, session_ephemeral, llm_ttft_ms FROM turn_metrics WHERE seq_num = 1 AND trigger_kind = 'voice'"
            ).fetchone()
            assert tm is not None and tm["turn_id"] is None and tm["session_ephemeral"] == 1
            assert tm["llm_ttft_ms"] == pytest.approx(92.5)

        # 4. Explicit delete_sessions & delete_memory rebuild FTS5 with zero plaintext residue in *_fts_data.
        mem = repo.add_memory("dirk", fact_text="Collects obsidianquartz rocks.")
        assert len(repo.search_memories("obsidianquartz", character_id="dirk")) == 1
        assert repo.delete_memory(mem["id"]) is True
        repo.delete_sessions(session_ids=["sess-eph-1"])

        with db.read_conn() as rconn:
            turns_blobs = b"".join(
                bytes(r[0]) for r in rconn.execute("SELECT block FROM turns_fts_data").fetchall()
            )
            mem_blobs = b"".join(
                bytes(r[0]) for r in rconn.execute("SELECT block FROM memories_fts_data").fetchall()
            )
        assert b"updatedplatina" not in turns_blobs
        assert b"secretzirconium" not in turns_blobs
        assert b"obsidianquartz" not in mem_blobs
    finally:
        db.close()


def test_list_memories_oldest_first_and_reap_stale_workflows(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    try:
        m_old = repo.add_memory("dirk", fact_text="Older unpinned fact", pinned=False)
        m_mid = repo.add_memory("dirk", fact_text="Newer pinned fact", pinned=True)
        m_new = repo.add_memory("dirk", fact_text="Newer unpinned fact", pinned=False)
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE character_memories SET created_at = '2026-01-01T00:00:00Z' WHERE id = ?",
                (m_old["id"],),
            )
            conn.execute(
                "UPDATE character_memories SET created_at = '2026-01-02T00:00:00Z' WHERE id = ?",
                (m_mid["id"],),
            )
            conn.execute(
                "UPDATE character_memories SET created_at = '2026-01-03T00:00:00Z' WHERE id = ?",
                (m_new["id"],),
            )
        ordered = repo.list_memories("dirk")
        assert [m["id"] for m in ordered] == [m_mid["id"], m_old["id"], m_new["id"]]

        stale_ts = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
        fresh_ts = datetime.now(timezone.utc).isoformat()
        with db.write_tx() as conn:
            conn.execute(
                "INSERT INTO dream_jobs(id, job_type, character_id, profile_id, status, started_at) "
                "VALUES ('dj-run', 'manual', 'dirk', 'family', 'running', ?)",
                (stale_ts,),
            )
            conn.execute(
                "INSERT INTO dream_jobs(id, job_type, character_id, profile_id, status, started_at) "
                "VALUES ('dj-done', 'manual', 'dirk', 'family', 'succeeded', ?)",
                (stale_ts,),
            )
            conn.execute(
                "INSERT INTO guided_sessions(id, profile_id, seed_idea, status, created_at, updated_at) "
                "VALUES ('gs-stale', 'family', 'Old wizard', 'in_progress', ?, ?)",
                (stale_ts, stale_ts),
            )
            conn.execute(
                "INSERT INTO guided_sessions(id, profile_id, seed_idea, status, created_at, updated_at) "
                "VALUES ('gs-fresh', 'family', 'New wizard', 'synthesized', ?, ?)",
                (fresh_ts, fresh_ts),
            )

        reaped = repo.reap_stale_workflows()
        assert reaped == {"reaped_dream_jobs": 1, "abandoned_guided_sessions": 1}
        with db.read_conn() as rconn:
            dj = rconn.execute("SELECT status, finished_at, error_text FROM dream_jobs WHERE id = 'dj-run'").fetchone()
            assert dj["status"] == "failed" and dj["finished_at"] and "restart" in dj["error_text"]
            assert rconn.execute("SELECT status FROM guided_sessions WHERE id = 'gs-stale'").fetchone()[0] == "abandoned"
            assert rconn.execute("SELECT status FROM guided_sessions WHERE id = 'gs-fresh'").fetchone()[0] == "synthesized"
    finally:
        db.close()


def test_rebuild_v2_db_and_export_turn_telemetry_end_to_end(tmp_path: Path) -> None:
    src_dir = tmp_path / "v1_backup"
    dst_dir = tmp_path / "v2_data"
    (src_dir / "blobs" / "aa").mkdir(parents=True)
    (src_dir / "blobs" / "bb").mkdir(parents=True)

    # Write real WAV and PNG files on disk; also leave one referenced portrait missing to test tolerance.
    import hashlib

    png_sha = hashlib.sha256(_PNG_1X1).hexdigest()
    png_rel = f"blobs/{png_sha[:2]}/{png_sha}.png"
    (src_dir / png_rel).parent.mkdir(parents=True, exist_ok=True)
    (src_dir / png_rel).write_bytes(_PNG_1X1)

    wav_bytes = _make_wav_bytes(sample_rate=16000, frames=3200)
    wav_sha = hashlib.sha256(wav_bytes).hexdigest()
    wav_rel = f"blobs/{wav_sha[:2]}/{wav_sha}.wav"
    (src_dir / wav_rel).parent.mkdir(parents=True, exist_ok=True)
    (src_dir / wav_rel).write_bytes(wav_bytes)

    missing_sha = "f" * 64

    v1_db_path = src_dir / "talking_head.db"
    v1_conn = sqlite3.connect(str(v1_db_path))
    v1_conn.executescript(
        f"""
        CREATE TABLE profiles (id TEXT PRIMARY KEY, display_name TEXT, role TEXT, external_sub TEXT, email TEXT, prefs_json TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE media_blobs (sha256 TEXT PRIMARY KEY, kind TEXT, mime_type TEXT, ext TEXT, byte_size INTEGER, width INTEGER, height INTEGER, duration_ms INTEGER, sample_rate INTEGER, rel_path TEXT, meta_json TEXT, created_at TEXT);
        CREATE TABLE characters (id TEXT PRIMARY KEY, slug TEXT, display_name TEXT, active_version_id TEXT, is_builtin INTEGER, tags_json TEXT, memory_enabled INTEGER, row_version INTEGER, archived_at TEXT, heylook_preset_id TEXT, heylook_preset_name TEXT, heylook_preset_synced_sha256 TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE character_inputs (id TEXT PRIMARY KEY, character_id TEXT, input_kind TEXT, raw_idea_text TEXT, extras_json TEXT, created_at TEXT);
        CREATE TABLE character_versions (
            id TEXT PRIMARY KEY, character_id TEXT, version_num INTEGER, change_note TEXT, generator_model TEXT,
            name TEXT, tagline TEXT, badge TEXT, greeting TEXT, system_prompt TEXT,
            primary_portrait_sha256 TEXT, voice_mode TEXT, voice_id TEXT, voice_ref_sha256 TEXT, voice_ref_text TEXT,
            speech_speed REAL, speech_pitch_semitones REAL, voice_fx_preset TEXT,
            engine_overrides_json TEXT, starter_hooks_json TEXT, extras_json TEXT, created_at TEXT
        );
        CREATE TABLE character_poses (version_id TEXT, pose_key TEXT, blob_sha256 TEXT, crop_json TEXT, sort_order INTEGER);
        CREATE TABLE character_memories (id TEXT PRIMARY KEY, character_id TEXT, profile_id TEXT, category TEXT, fact_text TEXT, pinned INTEGER, active INTEGER, row_version INTEGER, created_at TEXT, updated_at TEXT);
        CREATE TABLE memory_embeddings (memory_id TEXT, model_id TEXT, runtime TEXT, dimensions INTEGER, fact_sha256 TEXT, vector_blob BLOB, created_at TEXT);
        CREATE TABLE derived_caches (cache_key TEXT, source_blob_sha256 TEXT, backend_id TEXT, backend_version TEXT, external_ref TEXT, status TEXT, meta_json TEXT, created_at TEXT, last_used_at TEXT);

        INSERT INTO profiles VALUES ('family', 'Family', 'admin', NULL, NULL, '{{}}', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO profiles VALUES ('guest', 'Guest', 'member', 'sub-guest', 'guest@example.com', '{{}}', '2026-01-02T00:00:00Z', '2026-01-02T00:00:00Z');

        INSERT INTO media_blobs VALUES ('{png_sha}', 'portrait', 'application/octet-stream', 'png', {len(_PNG_1X1)}, NULL, NULL, NULL, NULL, '{png_rel}', '{{}}', '2026-01-01T00:00:00Z');
        INSERT INTO media_blobs VALUES ('{wav_sha}', 'audio_isolated', 'application/octet-stream', 'wav', {len(wav_bytes)}, NULL, NULL, NULL, NULL, '{wav_rel}', '{{}}', '2026-01-01T00:00:00Z');
        INSERT INTO media_blobs VALUES ('{missing_sha}', 'portrait', 'image/png', 'png', 100, 10, 10, NULL, NULL, 'blobs/ff/{missing_sha}.png', '{{}}', '2026-01-01T00:00:00Z');

        INSERT INTO characters VALUES ('dirk', 'dirk', 'Dirk', 'ver-dirk-v1', 1, '["builtin"]', 1, 1, NULL, NULL, NULL, NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO character_versions VALUES ('ver-dirk-v1', 'dirk', 1, 'Seeded built-in persona', NULL, 'Dirk', 'Original buddy', 'DIRK · LIVE', 'Hey!', 'You are Dirk.', NULL, 'custom_voice', 'ryan', NULL, '', 1.0, 0.0, 'none', '{{"qwen3_tts": {{"instruct": "Warm."}}}}', '[]', '{{}}', '2026-01-01T00:00:00Z');

        INSERT INTO characters VALUES ('nova', 'nova', 'Nova', 'ver-nova-v2', 0, '["space"]', 1, 2, NULL, NULL, NULL, NULL, '2026-01-03T00:00:00Z', '2026-01-04T00:00:00Z');
        INSERT INTO character_inputs VALUES ('in-nova', 'nova', 'text', 'Space navigator', '{{"guided_session_id": "gs-1"}}', '2026-01-03T00:00:00Z');
        INSERT INTO character_versions VALUES ('ver-nova-v1', 'nova', 1, 'Initial version', NULL, 'Nova', 'V1', 'LIVE', 'Hi', 'Old prompt', '{missing_sha}', 'custom_voice', 'default', NULL, '', 1.0, 0.0, 'none', '{{}}', '[]', '{{}}', '2026-01-03T00:00:00Z');
        INSERT INTO character_versions VALUES ('ver-nova-v2', 'nova', 2, 'Updated in Workshop', NULL, 'Nova', 'Navigator', 'NOVA', 'Ready!', 'You are Nova.', '{png_sha}', 'cloned_voice', 'nova_voice', '{wav_sha}', 'Sample line.', 1.0, 0.0, 'none', '{{"tts_prosody": {{"warm": 0.35}}}}', '["Ready to launch?"]', '{{"voice_source": "recording", "dumb_mode": true}}', '2026-01-04T00:00:00Z');
        INSERT INTO character_poses VALUES ('ver-nova-v2', 'default', '{png_sha}', '{{}}', 0);

        INSERT INTO characters VALUES ('archived-bot', 'archived-bot', 'Old Bot', 'ver-arch-1', 0, '[]', 1, 1, '2026-01-05T00:00:00Z', NULL, NULL, NULL, '2026-01-02T00:00:00Z', '2026-01-05T00:00:00Z');
        INSERT INTO character_versions VALUES ('ver-arch-1', 'archived-bot', 1, 'Initial version', NULL, 'Old Bot', '', 'ARCH', '', 'Prompt', '{missing_sha}', 'custom_voice', 'default', NULL, '', 1.0, 0.0, 'none', '{{}}', '[]', '{{}}', '2026-01-02T00:00:00Z');

        INSERT INTO character_memories VALUES ('mem-1', 'nova', 'guest', 'fact', 'Prefers jazz during flights.', 0, 1, 1, '2026-01-04T00:00:00Z', '2026-01-04T00:00:00Z');
        INSERT INTO character_memories VALUES ('mem-inactive', 'nova', 'guest', 'fact', 'Archived inactive note.', 0, 0, 1, '2026-01-04T00:00:00Z', '2026-01-04T00:00:00Z');
        INSERT INTO memory_embeddings VALUES ('mem-1', 'embeddinggemma2', 'cuda', 4, 'facthash', X'0000803f000000000000000000000000', '2026-01-04T00:00:00Z');

        INSERT INTO derived_caches VALUES ('voice:qwen-tts:nova_voice', '{wav_sha}', 'heylook_audio', 'qwen-tts', 'nova_voice', 'ready', '{{"voice_name": "nova_voice", "ref_text": "Sample line.", "source": "recording"}}', '2026-01-04T00:00:00Z', '2026-01-04T00:00:00Z');
        """
    )
    v1_conn.commit()
    v1_conn.close()

    summary = rebuild_v2_db.rebuild_v2_database(src_dir=src_dir, dst_dir=dst_dir)
    assert summary["archived_characters_skipped"] == 1
    assert "nova" in summary["active_character_slugs"]
    assert summary["voices_migrated"] == 1
    assert summary["v2_counts"]["profiles"] == 2
    assert summary["v2_counts"]["character_memories"] == 1
    assert summary["v2_counts"]["memory_embeddings"] == 1

    # Verify rebuilt DB enforces v2 schema & repaired blob headers, and supports closed-WAL telemetry export.
    v2_db = Database(dst_dir / "talking_head.db")
    v2_blobs = BlobStore(dst_dir, v2_db)
    v2_repo = Repository(v2_db, v2_blobs)
    try:
        nova = v2_repo.get_character("nova")
        assert nova is not None
        assert nova["active_version"]["version_num"] == 1
        assert nova["active_version"]["voice_source"] == "recorded_clone"
        assert nova["active_version"]["tts_prosody"] == {"warm": 0.35}
        assert nova["active_version"]["dumb_mode"] is True
        repaired_img = v2_blobs.get_metadata(png_sha)
        repaired_wav = v2_blobs.get_metadata(wav_sha)
        assert repaired_img is not None and repaired_img["width"] == 1 and repaired_img["mime_type"] == "image/png"
        assert repaired_wav is not None and repaired_wav["duration_ms"] == 200 and repaired_wav["sample_rate"] == 16000

        # Record an ephemeral turn, purge it, close DB cleanly, then export read-only telemetry.
        v2_repo.create_session(
            session_id="sess-anon-export",
            profile_id="guest",
            character_id="nova",
            ephemeral=True,
            active_llm_model="Qwen4-test",
        )
        v2_repo.record_turn(
            turn_id="turn-anon-export",
            session_id="sess-anon-export",
            seq_num=1,
            character_version_id=nova["active_version_id"],
            trigger_kind="voice",
            user_text="Private question",
            assistant_text="Private answer",
            thinking_text="",
            status="completed",
            abort_reason=None,
            metrics=TurnMetrics(
                turn_id="turn-anon-export",
                started_at_ms=5.0,
                llm_ttft_ms=77.0,
                llm_total_ms=310.0,
                e2e_first_frame_ms=145.0,
                llm_cache_outcome="reused",
            ),
        )
        v2_repo.purge_ephemeral_sessions()
    finally:
        v2_db.close()

    # Remove -shm if lingering to guarantee closed-WAL export works without ?mode=ro errors.
    shm = dst_dir / "talking_head.db-shm"
    if shm.exists():
        shm.unlink()

    record, _ = export_turn_telemetry.export_telemetry(dst_dir / "talking_head.db")
    assert record["kind"] == "turn_telemetry_export"
    assert len(record["turns"]) == 1
    assert record["turns"][0]["llm_ttft_ms"] == pytest.approx(77.0)
    assert record["turns"][0]["session_ephemeral"] == 1
    assert record["summary"]["completed_caller_turns"]["turns"] == 1
