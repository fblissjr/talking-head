"""Regression tests for Round-2 hardening, packaging, DB, orchestrator, and client fixes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from starlette.requests import Request

from talking_head.auth import RequestAuthResolver
from talking_head.clients.embeddings import FailoverEmbedder
from talking_head.clients.heylook import (
    HeylookModelInfo,
    MockHeylookClient,
    select_best_stt_model,
)
from talking_head.config import AuthConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.db.admin_sql import execute_admin_sql
from talking_head.db.cleanup import main as cleanup_main
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.renderer.mock_backend import MockAvatarBackend


_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _fake_request(*, host: str, origin: str, scheme: str = "http") -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/admin/sql/query",
        "scheme": scheme,
        "client": ("127.0.0.1", 12345),
        "headers": [
            (b"host", host.encode("ascii")),
            (b"origin", origin.encode("ascii")),
        ],
    }
    return Request(scope)


def test_database_migrate_fails_closed_when_migrations_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_dir = tmp_path / "empty_migrations"
    empty_dir.mkdir()
    monkeypatch.setattr("talking_head.db.database._MIGRATIONS_DIR", empty_dir)
    db = Database(tmp_path / "app.db")
    try:
        with pytest.raises(RuntimeError, match="No SQL migration files found"):
            db.migrate()
    finally:
        db.close()


def test_pose_only_bundle_import_mints_new_version_and_removes_deleted_poses(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "talking_head.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    try:
        repo.seed_defaults()
        portrait_sha = blobs.put_bytes(_PNG_1X1, kind="portrait", mime_type="image/png", ext="png")
        pose_a = _PNG_1X1 + b"\x00A"
        pose_b = _PNG_1X1 + b"\x00B"
        pose_a_sha = blobs.put_bytes(pose_a, kind="pose", mime_type="image/png", ext="png")
        created = repo.create_character(
            name="Pose Tester",
            slug="pose-tester",
            system_prompt="You test poses.",
            primary_portrait_sha256=portrait_sha,
        )
        ver1_id = str(created["active_version_id"])
        repo.upsert_character_pose(ver1_id, "waving", pose_a_sha, sort_order=1)

        bundle_dir = tmp_path / "exported_pose_bundle"
        repo.export_character_bundle("pose-tester", bundle_dir, include_memories=False)
        for pfile in (bundle_dir / "poses").glob("waving.*"):
            pfile.unlink()
        (bundle_dir / "poses" / "thumbs_up.png").write_bytes(pose_b)

        imp_res = repo.import_character_bundle(
            bundle_dir,
            on_conflict="update",
            include_memories=False,
        )
        assert imp_res["import_action"] == "updated"
        ver2_id = str(imp_res["active_version_id"])
        assert ver2_id != ver1_id

        # Ver1 remains immutable with waving; Ver2 has thumbs_up only (waving deleted).
        with db.read_conn() as rconn:
            p1 = {
                str(r["pose_key"])
                for r in rconn.execute(
                    "SELECT pose_key FROM character_poses WHERE version_id = ?", (ver1_id,)
                ).fetchall()
            }
            p2 = {
                str(r["pose_key"])
                for r in rconn.execute(
                    "SELECT pose_key FROM character_poses WHERE version_id = ?", (ver2_id,)
                ).fetchall()
            }
        assert p1 == {"default", "waving"}
        assert p2 == {"default", "thumbs_up"}
    finally:
        db.close()


def test_reimport_builtin_update_kept_style_skips_as_unchanged(tmp_path: Path) -> None:
    db = Database(tmp_path / "talking_head.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    try:
        repo.seed_defaults()
        dirk = repo.get_character("dirk")
        assert dirk is not None
        patched = repo.patch_character(
            "dirk",
            row_version=int(dirk["row_version"]),
            updates={"tts_instruct": "Custom speaking cadence."},
            origin="builtin_update_kept_style",
            change_note="Custom style kept",
        )
        assert (patched.get("active_version") or {}).get("origin") == "builtin_update_kept_style"

        bundle_dir = tmp_path / "dirk_bundle"
        repo.export_character_bundle("dirk", bundle_dir, include_memories=False)
        res = repo.import_character_bundle(bundle_dir, on_conflict="update", include_memories=False)
        assert res["import_action"] == "skipped"
        assert res["skip_reason"] == "unchanged"
    finally:
        db.close()


def test_admin_sql_updating_characters_memory_enabled_triggers_callback(tmp_path: Path) -> None:
    db = Database(tmp_path / "talking_head.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    mutated = 0

    def _bump() -> None:
        nonlocal mutated
        mutated += 1

    try:
        res = execute_admin_sql(
            db,
            "UPDATE characters SET memory_enabled = 0 WHERE slug = 'dirk'",
            allow_writes=True,
            on_memories_mutated=_bump,
        )
        assert res["rows_affected"] == 1
        assert mutated == 1
    finally:
        db.close()


def test_auth_same_origin_rejects_bad_ports_and_scheme_mismatch() -> None:
    resolver = RequestAuthResolver(AuthConfig(mode="none"), None)  # type: ignore[arg-type]
    assert resolver.is_same_origin(
        _fake_request(host="127.0.0.1:8765", origin="http://127.0.0.1:99999")
    ) is False
    assert resolver.is_same_origin(
        _fake_request(host="app.example.test:443", origin="http://app.example.test:443", scheme="https")
    ) is False
    assert resolver.is_same_origin(
        _fake_request(host="app.example.test:443", origin="https://app.example.test:443", scheme="https")
    ) is True


def test_stt_model_selection_ignores_tts_prosody_and_mock_sync_presets() -> None:
    parakeet_plain = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-1",
            "capabilities": ["stt", "transcription"],
            "engine": {"audio": {"kind": "stt", "compute": "mlx"}},
        }
    )
    parakeet_with_tts_prosody = HeylookModelInfo.from_api_dict(
        {
            "id": "parakeet-2",
            "capabilities": ["stt", "transcription", "tts_prosody"],
            "engine": {"audio": {"kind": "stt", "compute": "mlx", "supports_prosody": True}},
        }
    )
    assert parakeet_with_tts_prosody.supports_tts_prosody is True
    chosen = select_best_stt_model([parakeet_plain, parakeet_with_tts_prosody])
    assert chosen is not None and chosen.id == "parakeet-1"

    client = MockHeylookClient()
    res = asyncio.run(
        client.sync_presets(
            [{"external_key": "talking-head/system/test", "name": "Talking Head System: Test", "system_prompt": "hi"}]
        )
    )
    assert res["results"][0]["action"] == "create"


def test_mock_avatar_backend_emits_turn_final_on_empty_flush() -> None:
    async def _run() -> list[Any]:
        backend = MockAvatarBackend(target_fps=25, pace_realtime=False)
        pcm = np.zeros(1600, dtype="<i2").tobytes()
        events = []
        async for ev in backend.render_audio_chunk(
            turn_id="t1", chunk_index=0, pcm16=pcm, sample_rate=16000, is_final=False
        ):
            events.append(ev)
        async for ev in backend.render_audio_chunk(
            turn_id="t1", chunk_index=1, pcm16=b"", sample_rate=16000, is_final=True
        ):
            events.append(ev)
        return events

    events = asyncio.run(_run())
    assert events[-1].is_settle is True
    assert events[-1].is_turn_final is True


def test_failover_embedder_isolates_audio_failure_from_healthy_vision() -> None:
    class _BrokenAudioPrimary:
        backend_name = "local_cuda"
        audio_backend_name = "local_cuda"
        supports_audio = True
        supports_video_frames = True
        dimensions = 4
        prompt_name = "Retrieval-query"

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            _ = (jpeg_b64, request_id)
            return np.ones(4, dtype=np.float32)

        async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None) -> np.ndarray:
            _ = (texts, prompt_name)
            return np.ones((1, 4), dtype=np.float32)

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            _ = (wav_bytes, request_id)
            raise RuntimeError("audio tower disabled")

    class _AneSecondary:
        backend_name = "heylook_ane"
        audio_backend_name = "heylook_ane"
        supports_audio = True
        supports_video_frames = True
        dimensions = 4
        prompt_name = "Retrieval-query"

        async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
            _ = (jpeg_b64, request_id)
            raise AssertionError("vision should stay on primary local_cuda")

        async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None) -> np.ndarray:
            _ = (texts, prompt_name)
            raise AssertionError("text should stay on primary local_cuda")

        async def embed_audio(self, wav_bytes: bytes, *, request_id: str | None = None) -> np.ndarray:
            _ = (wav_bytes, request_id)
            return np.full(4, 2.0, dtype=np.float32)

    async def _run() -> tuple[np.ndarray, np.ndarray]:
        fe = FailoverEmbedder(_BrokenAudioPrimary(), _AneSecondary())  # type: ignore[arg-type]
        aud = await fe.embed_audio(b"RIFF")
        img = await fe.embed_image("abc")
        return aud, img

    aud, img = asyncio.run(_run())
    assert float(aud[0]) == 2.0
    assert float(img[0]) == 1.0


def test_turn_manager_system_prewarm_keeps_all_retained_media_turns() -> None:
    warm_calls: list[list[dict[str, Any]]] = []

    class _CapturingLLM(MockHeylookClient):
        async def warm_cache(
            self,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            model: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            _ = (system_prompt, model, kwargs)
            warm_calls.append(messages)
            return {"ok": True}

    async def _run() -> None:
        mgr = TurnManager(
            llm=_CapturingLLM(),
            stt=None,  # type: ignore[arg-type]
            tts=None,  # type: ignore[arg-type]
            renderer=None,  # type: ignore[arg-type]
            emit=lambda _ev: asyncio.sleep(0),
            max_retained_media_turns=2,
        )
        mgr.history = [
            {"role": "user", "content": [{"type": "image", "source": {"data": "A"}}, {"type": "text", "text": "one"}]},
            {"role": "assistant", "content": "one"},
            {"role": "user", "content": [{"type": "image", "source": {"data": "B"}}, {"type": "text", "text": "two"}]},
            {"role": "assistant", "content": "two"},
        ]
        await mgr._run_system_prewarm()

    asyncio.run(_run())
    assert len(warm_calls) == 1
    img_msgs = [m for m in warm_calls[0] if isinstance(m.get("content"), list)]
    assert len(img_msgs) == 2


def test_cleanup_main_exits_2_without_creating_missing_db(tmp_path: Path) -> None:
    cfg_path = tmp_path / "th.toml"
    data_dir = tmp_path / "missing_data"
    data_dir.mkdir()
    cfg_path.write_text(f'[storage]\ndata_dir = "{data_dir.as_posix()}"\n', encoding="utf-8")
    rc = cleanup_main(["--config", str(cfg_path)])
    assert rc == 2
    assert not (data_dir / "talking_head.db").exists()
