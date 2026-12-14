"""Stored media cleanup: what is kept, what goes, and that a fresh file is never taken."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from talking_head.db import BlobStore, Database, Repository
from talking_head.db.cleanup import drop_rows, plan_cleanup, remove_files

OLD = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()


def _setup(data_dir: Path) -> tuple[Database, BlobStore, Repository]:
    db = Database(data_dir / "talking_head.db")
    db.migrate()
    blobs = BlobStore(data_dir, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    return db, blobs, repo


def _put(blobs: BlobStore, name: str, kind: str = "portrait", ext: str = "jpg") -> str:
    return blobs.put_bytes(name.encode() * 40, kind=kind, mime_type="application/octet-stream", ext=ext)


def _age_everything(db: Database, data_dir: Path) -> None:
    with db.write_tx() as conn:
        conn.execute("UPDATE media_blobs SET created_at = ?", (OLD,))
    past = time.time() - 3 * 86400
    for p in (data_dir / "blobs").rglob("*"):
        if p.is_file():
            os.utime(p, (past, past))


def _upload_job(db: Database, job_id: str, video: str, frames: list[str], *, when: str) -> None:
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO ingest_jobs(id, source_blob_sha256, stage, params_hash, status, created_at,"
            " finished_at) VALUES (?, ?, 'demux', 'p', 'succeeded', ?, ?)",
            (job_id, video, when, when),
        )
        for i, sha in enumerate(frames):
            conn.execute(
                "INSERT INTO ingest_artifacts(job_id, artifact_key, blob_sha256) VALUES (?, ?, ?)",
                (job_id, f"frame{i}", sha),
            )


def test_old_upload_goes_but_the_frame_a_character_chose_stays(tmp_path: Path) -> None:
    db, blobs, repo = _setup(tmp_path)
    video = _put(blobs, "video", "video_mp4", "mp4")
    audio = _put(blobs, "audio", "audio_raw", "wav")
    chosen, unchosen = _put(blobs, "frame-a"), _put(blobs, "frame-b")
    voice = _put(blobs, "voice", "audio_isolated", "wav")
    repo.create_character(
        name="Ana", system_prompt="You are Ana.", primary_portrait_sha256=chosen, voice_ref_sha256=voice
    )
    _upload_job(db, "ing-old", video, [audio, chosen, unchosen], when=OLD)
    _age_everything(db, tmp_path)

    with db.write_tx() as conn:
        plan = plan_cleanup(conn, tmp_path / "blobs")
        drop_rows(conn, plan)
    remove_files(tmp_path / "blobs", plan)

    assert plan.upload_jobs == ["ing-old"]
    assert {b[0] for b in plan.blobs} == {video, audio, unchosen}
    for sha in (chosen, voice):
        assert blobs.read_bytes(sha) is not None
    for sha in (video, audio, unchosen):
        assert blobs.get_metadata(sha) is None
        assert not list((tmp_path / "blobs").rglob(f"{sha}.*"))


def test_recent_uploads_authoritative_fks_projections_and_remote_voices(tmp_path: Path) -> None:
    db, blobs, repo = _setup(tmp_path)
    recent_video = _put(blobs, "recent-video", "video_mp4", "mp4")
    full_frame_kept = _put(blobs, "full-frame-fk")
    error_only_sha = _put(blobs, "unpinned-error-json-sha")
    unused_proj_audio = _put(blobs, "unused-proj-audio", "audio_isolated", "wav")
    used_voice_audio = _put(blobs, "used-voice-audio", "audio_isolated", "wav")
    unused_mirror_img = _put(blobs, "unused-mirror-img", "portrait", "jpg")

    _upload_job(db, "ing-new", recent_video, [], when=datetime.now(timezone.utc).isoformat())
    repo.create_character(
        name="Keeper",
        system_prompt="You keep your cloned voice.",
        voice_source="recorded_clone",
        voice_id="keeper_clone",
        voice_ref_sha256=used_voice_audio,
    )
    repo.upsert_registered_voice(
        tts_model="qwen-tts",
        voice_name="orphaned_clone",
        source_blob_sha256=unused_proj_audio,
        ref_text="Old clip",
    )
    repo.upsert_registered_voice(
        tts_model="qwen-tts",
        voice_name="keeper_clone",
        source_blob_sha256=unused_proj_audio,
        ref_text="In use by Keeper",
    )
    repo.upsert_portrait_mirror(
        portrait_sha256=unused_mirror_img,
        model_id="qwen4",
        appearance_summary="Cached mirror summary",
    )

    with db.write_tx() as conn:
        # Full-frame artifact FK keeps the blob alive under a recent job.
        conn.execute(
            "INSERT INTO ingest_artifacts(job_id, artifact_key, blob_sha256) VALUES (?, ?, ?)",
            ("ing-new", "full_frame_0", full_frame_kept),
        )
        # Hashes only mentioned in free-form error_text do NOT pin blobs in v2.
        conn.execute(
            "UPDATE ingest_jobs SET error_text = ? WHERE id = 'ing-new'",
            (f'{{"picked": "{error_only_sha}"}}',),
        )
    _age_everything(db, tmp_path)
    fresh = _put(blobs, "just-written")  # created now: may not have its owner yet
    stray_old = tmp_path / "blobs" / "zz" / "old-stray.jpg"
    stray_old.parent.mkdir(parents=True)
    stray_old.write_bytes(b"x")
    past = time.time() - 3 * 86400
    os.utime(stray_old, (past, past))
    stray_new = tmp_path / "blobs" / "zz" / "new-stray.jpg"
    stray_new.write_bytes(b"x")

    with db.read_conn() as conn:
        plan = plan_cleanup(conn, tmp_path / "blobs")

    planned_shas = {b[0] for b in plan.blobs}
    assert plan.upload_jobs == []
    assert planned_shas == {error_only_sha, unused_proj_audio, unused_mirror_img}
    assert plan.remote_voices == [("qwen-tts", "orphaned_clone")]
    assert plan.stray_files == [stray_old]
    assert fresh not in planned_shas
    assert full_frame_kept not in planned_shas

    with db.write_tx() as conn:
        drop_rows(conn, plan)
    remove_files(tmp_path / "blobs", plan)
    # Empty shard directory for deleted unused blob should be pruned cleanly.
    for sha in (error_only_sha, unused_proj_audio, unused_mirror_img):
        shard = tmp_path / "blobs" / sha[:2]
        if shard.exists():
            assert list(shard.iterdir()) != []


def test_in_progress_studio_session_keeps_its_portrait(tmp_path: Path) -> None:
    db, blobs, _repo = _setup(tmp_path)
    portrait, finished = _put(blobs, "studio-live"), _put(blobs, "studio-done")
    with db.write_tx() as conn:
        for sid, sha, status in (("g1", portrait, "in_progress"), ("g2", finished, "completed")):
            conn.execute(
                "INSERT INTO guided_sessions(id, portrait_sha256, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (sid, sha, status, OLD, OLD),
            )
    _age_everything(db, tmp_path)

    with db.read_conn() as conn:
        plan = plan_cleanup(conn, tmp_path / "blobs")

    assert plan.studio_sessions == ["g2"]
    assert {b[0] for b in plan.blobs} == {finished}


def test_a_used_file_missing_from_disk_is_reported_not_deleted(tmp_path: Path) -> None:
    db, blobs, repo = _setup(tmp_path)
    portrait = _put(blobs, "lost-portrait")
    repo.create_character(name="Ana", system_prompt="You are Ana.", primary_portrait_sha256=portrait)
    path = blobs.get_path(portrait)
    assert path is not None
    path.unlink()
    _age_everything(db, tmp_path)

    with db.read_conn() as conn:
        plan = plan_cleanup(conn, tmp_path / "blobs")

    assert plan.blobs == []
    assert plan.missing_files == [path.relative_to(tmp_path).as_posix()]


def test_startup_cleanup_deletes_unused_media_and_keeps_used(tmp_path: Path) -> None:
    from talking_head.db.cleanup import cleanup_stored_media

    db, blobs, repo = _setup(tmp_path)
    used, unused = _put(blobs, "used"), _put(blobs, "unused")
    repo.create_character(name="Ana", system_prompt="You are Ana.", primary_portrait_sha256=used)
    _age_everything(db, tmp_path)

    plan = cleanup_stored_media(db, blobs.blobs_dir)

    assert {b[0] for b in plan.blobs} == {unused}
    assert blobs.read_bytes(used) is not None
    assert blobs.get_metadata(unused) is None


def test_a_missing_file_of_an_archived_character_is_not_reported(tmp_path: Path) -> None:
    db, blobs, repo = _setup(tmp_path)
    portrait = _put(blobs, "archived-portrait")
    char = repo.create_character(name="Bo", system_prompt="You are Bo.", primary_portrait_sha256=portrait)
    path = blobs.get_path(portrait)
    assert path is not None
    path.unlink()
    repo.archive_character(char["id"], row_version=char["row_version"])

    with db.read_conn() as conn:
        plan = plan_cleanup(conn, tmp_path / "blobs")

    assert plan.missing_files == []
    assert plan.blobs == []  # archived characters keep their records


def test_cleanup_cli_delete_invokes_remote_voice_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from talking_head.db import cleanup as cleanup_mod

    db, blobs, repo = _setup(tmp_path)
    wav_sha = _put(blobs, "orphan-voice-wav")
    repo.upsert_registered_voice("custom-tts", "orphan_v", source_blob_sha256=wav_sha, ref_text="hi")
    _age_everything(db, tmp_path)
    # `orphan_v` is not referenced by any character_versions row -> becomes an orphan remote voice.
    db.close()

    cfg_path = tmp_path / "th.toml"
    cfg_path.write_text(
        '[heylook]\nbackend = "heylook_messages"\nbase_url = "https://hl.example.test"\n'
        f'[storage]\ndata_dir = "{tmp_path.as_posix()}"\n',
        encoding="utf-8",
    )

    deleted_calls: list[tuple[str, str]] = []

    class _FakeLLM:
        supports_voice_registry = True

        async def delete_voice(self, model_id: str, voice_name: str) -> dict[str, bool]:
            deleted_calls.append((model_id, voice_name))
            return {"deleted": True}

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr("talking_head.clients.heylook.create_llm_client", lambda _cfg: _FakeLLM())

    cleanup_mod.main(["--config", str(cfg_path), "--delete"])

    assert deleted_calls == [("custom-tts", "orphan_v")]
