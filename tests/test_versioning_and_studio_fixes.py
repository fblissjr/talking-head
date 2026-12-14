"""Tests for Commit 3a: max_character_versions cap/pruning, version deletion, no-op save, and SmartVisionObserver."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig, AuthConfig, StorageConfig, load_config
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vision_observer import SmartVisionObserver
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


def _jpeg_b64(val: int = 80) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (val, val, val)).save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_storage_config_max_character_versions_defaults_and_parses(tmp_path: Path) -> None:
    assert StorageConfig().max_character_versions == 20
    example_cfg = load_config(Path("talking-head.example.toml"), load_tuned=False)
    assert example_cfg.storage.max_character_versions == 20

    custom_toml = tmp_path / "custom.toml"
    custom_toml.write_text("[storage]\nmax_character_versions = 15\n", encoding="utf-8")
    custom_cfg = load_config(custom_toml, load_tuned=False)
    assert custom_cfg.storage.max_character_versions == 15


def test_noop_save_repeated_10_times_creates_zero_extra_versions(tmp_path: Path) -> None:
    cfg = AppConfig(storage=StorageConfig(max_character_versions=20)).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "noop_data")
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Bram",
                "tagline": "Night owl",
                "greeting": "Hoo goes there?",
                "badge": "OWL · LIVE",
                "system_prompt": "You are Bram.",
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_instruct": "Calm and dry.",
                "tts_prosody": {"warm": 0.3},
                "tts_overrides": {"subtalker_temperature": 0.4},
                "llm_temperature": 0.75,
                "tags": ["owl", "librarian"],
                "starter_hooks": ["Ask about rare books"],
                "dynamic_emotion_instruct": True,
            },
        ).json()
        cid = created["id"]
        ver = created["active_version"]
        assert ver["version_num"] == 1

        # Save identical payload 10 times: zero new versions and row_version stays put.
        for _ in range(10):
            res = client.patch(
                f"/api/characters/{cid}",
                json={
                    "row_version": created["row_version"],
                    "name": "Bram",
                    "tagline": "Night owl",
                    "greeting": "Hoo goes there?",
                    "badge": "OWL · LIVE",
                    "system_prompt": "You are Bram.",
                    "voice_mode": "custom_voice",
                    "voice_id": "ryan",
                    "tts_instruct": "Calm and dry.",
                    "tts_prosody": {"warm": 0.3},
                    "tts_overrides": {"subtalker_temperature": 0.4},
                    "llm_temperature": 0.75,
                    "tags": ["owl", "librarian"],
                    "starter_hooks": ["Ask about rare books"],
                    "dynamic_emotion_instruct": True,
                    "change_note": "Workshop save",
                },
            )
            assert res.status_code == 200, res.text
            body = res.json()
            assert body["no_changes"] is True
            assert body["version_created"] is False
            assert body["row_version"] == created["row_version"]

        versions = client.get(f"/api/characters/{cid}/versions").json()["versions"]
        assert len(versions) == 1


def test_version_cap_prunes_oldest_while_protecting_seed_active_and_live_call(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(storage=StorageConfig(max_character_versions=3)).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "prune_data")
    with TestClient(app) as client:
        # 1. Custom character: 5 edits with cap=3 keeps only newest 3 versions.
        c = client.post(
            "/api/characters",
            json={"name": "Nova", "system_prompt": "v1 prompt."},
        ).json()
        cid = c["id"]
        rv = c["row_version"]
        for i in range(2, 6):
            p = client.patch(
                f"/api/characters/{cid}",
                json={"row_version": rv, "system_prompt": f"v{i} prompt."},
            )
            assert p.status_code == 200, p.text
            rv = p.json()["row_version"]

        vers = client.get(f"/api/characters/{cid}/versions").json()["versions"]
        assert [v["version_num"] for v in vers] == [5, 4, 3]

        # 2. Protect a pinned live-call version (v3) even when more edits arrive.
        v3_id = next(v["id"] for v in vers if v["version_num"] == 3)

        class _PinnedCall:
            character_id = cid
            character_version_id = v3_id

        app.state.calls.register("live-pinned-call", _PinnedCall())
        try:
            p6 = client.patch(
                f"/api/characters/{cid}",
                json={"row_version": rv, "system_prompt": "v6 prompt."},
            )
            assert p6.status_code == 200
            vers_after = client.get(f"/api/characters/{cid}/versions").json()["versions"]
            kept_nums = [v["version_num"] for v in vers_after]
            assert len(kept_nums) == 3
            assert 3 in kept_nums and 6 in kept_nums and 5 in kept_nums and 4 not in kept_nums
        finally:
            app.state.calls.unregister("live-pinned-call")

        # 3. Built-in character protects its original origin='builtin_seed' version.
        dirk = client.get("/api/characters/dirk").json()
        drv = dirk["row_version"]
        for i in range(2, 6):
            dp = client.patch(
                "/api/characters/dirk",
                json={"row_version": drv, "tagline": f"Tagline edit {i}"},
            )
            assert dp.status_code == 200, dp.text
            drv = dp.json()["row_version"]
        dirk_vers = client.get("/api/characters/dirk/versions").json()["versions"]
        assert len(dirk_vers) == 3
        assert any(v["origin"] == "builtin_seed" for v in dirk_vers)


def test_delete_version_guards_and_cross_character_remote_voice_cleanup(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        storage=StorageConfig(max_character_versions=20),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["127.0.0.1/32", "testclient"],
            proxy_secret="sec",
        ),
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "delver_data")
    repo = app.state.services.repo
    llm = app.state.services.llm
    deleted_remote: list[tuple[str, str]] = []

    llm.supports_voice_registry = True  # type: ignore[misc]

    async def _fake_delete_voice(model_id: str, voice_name: str) -> None:
        deleted_remote.append((model_id, voice_name))

    llm.delete_voice = _fake_delete_voice  # type: ignore[method-assign]

    admin_h = {"X-Proxy-Secret": "sec", "Remote-User": "admin", "Remote-Groups": "admins"}
    member_h = {"X-Proxy-Secret": "sec", "Remote-User": "alice", "Remote-Groups": "family"}

    with TestClient(app) as client:
        # Built-in edit by admin creates v2; non-admin gets 403 trying to delete v1.
        dirk = client.get("/api/characters/dirk", headers=admin_h).json()
        d2 = client.patch(
            "/api/characters/dirk",
            headers=admin_h,
            json={"row_version": dirk["row_version"], "tagline": "Updated built-in"},
        ).json()
        d_vers = client.get("/api/characters/dirk/versions", headers=admin_h).json()["versions"]
        v1_dirk_id = next(v["id"] for v in d_vers if not v["is_active"])
        assert (
            client.delete(
                f"/api/characters/dirk/versions/{v1_dirk_id}", headers=member_h
            ).status_code
            == 403
        )

        # Custom characters A and B share a cloned voice name on v1, then switch A -> builtin.
        wav_sha = app.state.services.blobs.put_bytes(
            b"RIFF\x00\x00\x00\x00WAVEfmt ", kind="audio_isolated", mime_type="audio/wav", ext="wav"
        )
        char_a = client.post(
            "/api/characters",
            headers=member_h,
            json={"name": "SharedCloneA", "system_prompt": "A."},
        ).json()
        char_a = repo.patch_character(
            char_a["id"],
            row_version=char_a["row_version"],
            updates={
                "voice_mode": "cloned_voice",
                "voice_id": "SharedClone_Voice",
                "voice_ref_sha256": wav_sha,
                "extras": {"voice_source": "recording"},
            },
            origin="voice_clone",
            change_note="Clone shared",
        )
        repo.upsert_registered_voice(
            "custom-tts",
            "SharedClone_Voice",
            source_blob_sha256=wav_sha,
            origin="upload",
        )
        char_b = client.post(
            "/api/characters",
            headers=member_h,
            json={"name": "SharedCloneB", "system_prompt": "B."},
        ).json()
        char_b = repo.patch_character(
            char_b["id"],
            row_version=char_b["row_version"],
            updates={
                "voice_mode": "cloned_voice",
                "voice_id": "sharedclone_voice",
                "voice_ref_sha256": wav_sha,
                "extras": {"voice_source": "recording"},
            },
            origin="voice_clone",
            change_note="Clone shared B",
        )

        # Move A away from SharedClone_Voice (v3), then try deleting active v3 (409) & live-call v2 (409).
        char_a = client.patch(
            f"/api/characters/{char_a['id']}",
            headers=member_h,
            json={
                "row_version": char_a["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
            },
        ).json()
        a_vers = client.get(f"/api/characters/{char_a['id']}/versions", headers=member_h).json()["versions"]
        v_active = next(v["id"] for v in a_vers if v["is_active"])
        v_clone_a = next(v["id"] for v in a_vers if v["voice_id"] == "SharedClone_Voice")

        assert (
            client.delete(
                f"/api/characters/{char_a['id']}/versions/{v_active}", headers=member_h
            ).status_code
            == 409
        )

        class _LivePin:
            character_id = char_a["id"]
            character_version_id = v_clone_a

        app.state.calls.register("live-pin", _LivePin())
        try:
            assert (
                client.delete(
                    f"/api/characters/{char_a['id']}/versions/{v_clone_a}", headers=member_h
                ).status_code
                == 409
            )
        finally:
            app.state.calls.unregister("live-pin")

        # Delete A's clone version while B still uses sharedclone_voice -> remote voice MUST NOT be deleted!
        del_a = client.delete(
            f"/api/characters/{char_a['id']}/versions/{v_clone_a}", headers=member_h
        )
        assert del_a.status_code == 200
        assert del_a.json()["remaining_versions"] == 2
        assert del_a.json()["removed_remote_voices"] == 0
        assert deleted_remote == []
        assert repo.list_registered_voices(tts_model="custom-tts") != []

        # Now move B off sharedclone_voice and delete B's clone version -> remote voice IS deleted!
        char_b = client.patch(
            f"/api/characters/{char_b['id']}",
            headers=member_h,
            json={
                "row_version": char_b["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": "aiden",
            },
        ).json()
        b_vers = client.get(f"/api/characters/{char_b['id']}/versions", headers=member_h).json()["versions"]
        v_clone_b = next(v["id"] for v in b_vers if v["voice_id"].lower() == "sharedclone_voice")
        del_b = client.delete(
            f"/api/characters/{char_b['id']}/versions/{v_clone_b}", headers=member_h
        )
        assert del_b.status_code == 200
        assert del_b.json()["removed_remote_voices"] == 1
        assert deleted_remote == [("custom-tts", "SharedClone_Voice")]
        assert repo.list_registered_voices(tts_model="custom-tts") == []


def test_smart_vision_observer_unchanged_cue_reaches_turn_manager_user_message() -> None:
    async def _run() -> None:
        obs = SmartVisionObserver(diff_threshold=0.08, heartbeat_s=30.0)
        frame1 = _jpeg_b64(40)
        frame2 = _jpeg_b64(42)

        d1 = await obs.inspect_turn(latest_jpeg_b64=frame1, vision_enabled=True, mode="smart_kv", now=100.0)
        assert d1.attach_image_b64 == frame1

        d2 = await obs.inspect_turn(latest_jpeg_b64=frame2, vision_enabled=True, mode="smart_kv", now=102.0)
        assert d2.attach_image_b64 is None
        assert d2.visual_summary.startswith("[Live camera cues:")

        seen_msgs: list[list[dict[str, Any]]] = []

        class _SpyLLM:
            async def list_models(self) -> list[str]:
                return ["m"]

            async def stream_turn(self, **kw: Any) -> AsyncIterator[LLMStreamEvent]:
                seen_msgs.append(list(kw.get("messages") or []))
                yield LLMStreamEvent(kind="text", text="Still see you!")
                yield LLMStreamEvent(kind="done")

            async def abort_request(self, _req_id: str) -> bool:
                return True

        renderer = InProcessRendererClient(MockAvatarBackend())
        mgr = TurnManager(
            llm=_SpyLLM(),
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=renderer,
            persona=DEFAULT_PERSONAS["dirk"],
            emit=lambda _ev: asyncio.sleep(0),
            vision_enabled=True,
            vision_mode="smart_kv",
            vision_observer=obs,
        )
        try:
            obs.reset()
            mgr.update_webcam_frame(frame1)
            await mgr.start_text_turn("First turn")
            await mgr.wait_active_turn()

            mgr.update_webcam_frame(frame2)
            await mgr.start_text_turn("Second static turn")
            await mgr.wait_active_turn()

            second_user_msg = seen_msgs[-1][-1]["content"]
            assert isinstance(second_user_msg, str)
            assert "[Live camera cues: Camera frame unchanged" in second_user_msg
            assert "Second static turn" in second_user_msg
        finally:
            await renderer.aclose()

    asyncio.run(_run())


def test_patch_preserves_voice_source_and_noop_guard_across_clone_and_design(tmp_path: Path) -> None:
    from talking_head.audio_utils import pcm16_to_wav_bytes

    cfg = AppConfig(storage=StorageConfig(max_character_versions=20)).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "vsrc_data")

    with TestClient(app) as client:
        repo = app.state.services.repo
        blobs = app.state.services.blobs

        wav = pcm16_to_wav_bytes(b"\x00" * 800, sample_rate=16000)
        wav_sha = blobs.put_bytes(wav, kind="audio_raw", mime_type="audio/wav", ext="wav")

        # 1. recorded_clone carrying a non-empty voice_design_description must NOT flip to voice_design on PATCH.
        clone_char = repo.create_character(
            name="Captain Clone",
            system_prompt="You are Captain Clone.",
            tagline="Sea-worthy friend",
            voice_source="recorded_clone",
            voice_mode="cloned_voice",
            voice_id="captain_clone_v1",
            voice_ref_sha256=wav_sha,
            voice_design_description="Playful mid-range sea captain voice",
        )
        # 2. voice_design with an empty voice_design_description must NOT flip to recorded_clone on PATCH.
        design_char = repo.create_character(
            name="Teacher Design",
            system_prompt="You are Teacher Design.",
            tagline="Warm teacher",
            voice_source="voice_design",
            voice_mode="cloned_voice",
            voice_id="teacher_vd_v1",
            voice_ref_sha256=wav_sha,
            voice_design_description="",
        )

        # No-op PATCH on clone with design description must keep voice_source="recorded_clone" and mint nothing.
        noop_clone = client.patch(
            f"/api/characters/{clone_char['id']}",
            json={"row_version": clone_char["row_version"], "tagline": "Sea-worthy friend"},
        )
        assert noop_clone.status_code == 200, noop_clone.text
        noop_body = noop_clone.json()
        assert noop_body["no_changes"] is True
        assert noop_body["active_version"]["voice_source"] == "recorded_clone"
        assert noop_body["active_version"]["version_num"] == 1

        # Real edit (e.g. toggling dynamic mood) must preserve voice_source="recorded_clone".
        mood_clone = client.patch(
            f"/api/characters/{clone_char['id']}",
            json={
                "row_version": noop_body["row_version"],
                "dynamic_emotion_instruct": True,
                "change_note": "Enable mood",
            },
        )
        assert mood_clone.status_code == 200, mood_clone.text
        mood_body = mood_clone.json()
        assert mood_body["no_changes"] is False
        assert mood_body["active_version"]["voice_source"] == "recorded_clone"
        assert mood_body["active_version"]["dynamic_mood_enabled"] is True

        # Edit on voice_design with blank voice_design_prompt must keep voice_source="voice_design".
        edit_design = client.patch(
            f"/api/characters/{design_char['id']}",
            json={
                "row_version": design_char["row_version"],
                "tagline": "Still warm teacher",
                "change_note": "Tagline update",
            },
        )
        assert edit_design.status_code == 200, edit_design.text
        assert edit_design.json()["active_version"]["voice_source"] == "voice_design"
