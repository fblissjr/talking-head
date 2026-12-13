from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from talking_head.characters_cli import run_cli
from talking_head.clients.heylook import VOICE_NAME_RE, HeylookMessagesClient
from talking_head.config import AppConfig, AuthConfig, HeylookConfig, TTSConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.protocol import DEFAULT_PERSONAS

_PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_FAKE_WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0]\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"


def _make_mock_heylook_transport(
    *,
    registered_voices: list[str] | None = None,
    offline: bool = False,
) -> tuple[httpx.MockTransport, dict[str, Any]]:
    state: dict[str, Any] = {
        "voices": list(registered_voices or []),
        "register_calls": [],
        "offline": offline,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if state["offline"]:
            raise httpx.ConnectError("mock heylook offline", request=request)
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-Base-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "base",
                                    "supports_ref_audio": True,
                                    "voices": list(state["voices"]),
                                    "sample_rate": 24000,
                                }
                            },
                        },
                        {
                            "id": "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16",
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "tts_instruct"],
                            "engine": {
                                "audio": {
                                    "tts_model_type": "custom_voice",
                                    "voices": ["ryan", "serena"],
                                    "sample_rate": 24000,
                                }
                            },
                        },
                    ],
                    "models": [],
                },
            )
        if path == "/v1/audio/voices" and request.method == "POST":
            body_text = request.content.decode("utf-8", errors="ignore")
            state["register_calls"].append(body_text)
            return httpx.Response(200, json={"status": "ok"})
        if path == "/v1/presets" and request.method == "GET":
            return httpx.Response(200, json={"presets": [], "total": 0})
        return httpx.Response(404, json={"error": {"message": f"unhandled {request.method} {path}"}})

    return httpx.MockTransport(_handler), state


def _find_repo(app: Any) -> Repository:
    return app.state.services.repo


def test_single_character_zip_export_and_import_roundtrip_into_fresh_db(
    tmp_path: Path,
) -> None:
    src_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "src_data",
    )
    src_repo = _find_repo(src_app)

    with TestClient(src_app) as src_client:
        portrait_sha = src_repo._blobs.put_bytes(_PNG_1X1, kind="portrait", mime_type="image/png", ext="png")
        pose_sha = src_repo._blobs.put_bytes(_PNG_1X1, kind="pose", mime_type="image/png", ext="png")
        voice_sha = src_repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
        barry = src_repo.create_character(
            name="Barry",
            slug="barry",
            tagline="Neighborhood pizza chef",
            badge="BARRY · LIVE",
            greeting="Fresh pie out of the oven!",
            system_prompt="You are Barry, lively brick-oven pizza chef.",
            tags=["chef", "neighbor"],
            primary_portrait_sha256=portrait_sha,
            voice_mode="cloned_voice",
            voice_id="barry_clip_1234",
            voice_ref_sha256=voice_sha,
            voice_ref_text="Hot pizza coming right up.",
            speech_speed=1.08,
            speech_pitch_semitones=-0.5,
            voice_fx_preset="warm",
            extras={"dumb_mode": True, "voice_source": "recording"},
            heylook_preset_id="preset_barry_1",
            heylook_preset_name="Talking Head: Barry",
            heylook_preset_synced_sha256="sha_barry_baseline",
        )
        src_repo.upsert_character_pose(barry["active_version_id"], "full_frame", pose_sha, sort_order=1)
        src_repo.create_profile(display_name="Alice", role="member", profile_id="alice")
        src_repo.add_memory("barry", fact_text="Prefers basil pizza.", profile_id="family", category="preference", pinned=True)
        src_repo.add_memory("barry", fact_text="Alice collects vintage aprons.", profile_id="alice", category="fact")

        z_resp = src_client.get(f"/api/characters/{barry['id']}/export.zip")
        assert z_resp.status_code == 200
        assert z_resp.headers["content-type"] == "application/zip"
        assert 'filename="barry.talking-head.zip"' in z_resp.headers["content-disposition"]
        zip_bytes = z_resp.content

    # Fresh destination DB
    dst_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "dst_data",
    )
    dst_repo = _find_repo(dst_app)
    with TestClient(dst_app) as dst_client:
        imp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=zip_bytes,
            headers={"Content-Type": "application/zip"},
        )
        assert imp.status_code == 200
        body = imp.json()
        assert body["created"] == 1
        assert body["errors"] == []

        loaded = dst_repo.get_character("barry")
        assert loaded is not None
        ver = loaded["active_version"]
        assert ver["system_prompt"] == "You are Barry, lively brick-oven pizza chef."
        assert ver["primary_portrait_sha256"] == portrait_sha
        assert ver["voice_mode"] == "cloned_voice"
        assert ver["voice_id"] == "barry_clip_1234"
        assert ver["voice_ref_sha256"] == voice_sha
        assert ver["voice_ref_text"] == "Hot pizza coming right up."
        assert ver["speech_speed"] == pytest.approx(1.08)
        assert ver["speech_pitch_semitones"] == pytest.approx(-0.5)
        assert ver["voice_fx_preset"] == "warm"
        assert ver["extras"].get("dumb_mode") is True
        assert ver["extras"].get("voice_source") == "recording"
        assert loaded["tags"] == ["chef", "neighbor"]
        assert loaded["heylook_preset_id"] == "preset_barry_1"
        assert loaded["heylook_preset_name"] == "Talking Head: Barry"
        assert loaded["heylook_preset_synced_sha256"] is None
        assert {p["pose_key"] for p in loaded["poses"]} == {"default", "full_frame"}

        fam_mem = dst_repo.list_memories("barry", profile_id="family")
        alice_mem = dst_repo.list_memories("barry", profile_id="alice")
        assert len(fam_mem) == 1 and bool(fam_mem[0]["pinned"]) is True
        assert len(alice_mem) == 1 and alice_mem[0]["fact_text"] == "Alice collects vintage aprons."


def test_bulk_export_and_import_updates_builtins_in_place_and_deduplicates_memories(
    tmp_path: Path,
) -> None:
    src_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "bulk_src",
    )
    src_repo = _find_repo(src_app)
    with TestClient(src_app) as src_client:
        voice_sha = src_repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
        teacher = src_repo.get_character("teacher")
        assert teacher is not None
        src_repo.patch_character(
            "teacher",
            row_version=teacher["row_version"],
            updates={
                "voice_mode": "cloned_voice",
                "voice_id": "teacher_vd_48d57c",
                "voice_ref_sha256": voice_sha,
                "voice_ref_text": "Hello class!",
            },
            change_note="Designed voice",
        )
        src_repo.create_character(
            name="Barry",
            slug="barry",
            system_prompt="You are Barry.",
        )
        src_repo.add_memory("teacher", fact_text="Likes astronomy quizzes.", profile_id="family")

        all_zip_res = src_client.get("/api/characters/export-all.zip")
        assert all_zip_res.status_code == 200
        archive_bytes = all_zip_res.content

    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "bundle.json" in names
        assert "characters/teacher/character.toml" in names
        assert "characters/barry/character.toml" in names

    # Fresh seeded DB -> bulk restore updates built-in 'teacher' in place (no duplicate teacher-2)
    dst_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "bulk_dst",
    )
    dst_repo = _find_repo(dst_app)
    with TestClient(dst_app) as dst_client:
        first_imp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=archive_bytes,
            headers={"Content-Type": "application/zip"},
        ).json()
        assert first_imp["created"] >= 1
        assert first_imp["updated"] >= 1
        assert first_imp["skipped"] >= 4
        assert first_imp["errors"] == []

        slugs = [c["slug"] for c in dst_repo.list_characters()]
        assert "teacher" in slugs and "barry" in slugs
        assert not any(s.startswith("teacher-") for s in slugs)
        restored_teacher = dst_repo.get_character("teacher")
        assert restored_teacher is not None
        assert restored_teacher["active_version"]["voice_id"] == "teacher_vd_48d57c"
        assert restored_teacher["active_version"]["voice_mode"] == "cloned_voice"

        # Repeated identical import is a no-op (no extra version) and deduplicates memories
        teacher_vcount = dst_repo.get_character("teacher")["version_count"]
        second_imp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=archive_bytes,
            headers={"Content-Type": "application/zip"},
        ).json()
        assert second_imp["updated"] == 0
        assert second_imp["skipped"] >= 6
        assert dst_repo.get_character("teacher")["version_count"] == teacher_vcount
        assert len(dst_repo.list_memories("teacher", profile_id="family")) == 1

        # Built-in overwrite can be blocked when allow_builtin_overwrite=False
        bundle_dir = tmp_path / "direct_teacher"
        dst_repo.export_character_bundle("teacher", bundle_dir)
        guarded = dst_repo.import_character_bundle(
            bundle_dir, on_conflict="update", allow_builtin_overwrite=False
        )
        assert guarded["import_action"] == "skipped"
        assert guarded["skip_reason"] == "builtin_requires_admin"


def test_import_conflict_modes_skip_and_create(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()

    repo.create_character(name="Nova", slug="nova", system_prompt="Nova original.")
    bundle_dir = tmp_path / "nova_bundle"
    repo.export_character_bundle("nova", bundle_dir)
    # Modify exported bundle prompt
    toml_txt = (bundle_dir / "character.toml").read_text(encoding="utf-8")
    (bundle_dir / "character.toml").write_text(
        toml_txt.replace("Nova original.", "Nova updated."), encoding="utf-8"
    )

    skipped = repo.import_character_bundle(bundle_dir, on_conflict="skip")
    assert skipped["import_action"] == "skipped"
    assert repo.get_character("nova")["active_version"]["system_prompt"] == "Nova original."

    cloned = repo.import_character_bundle(bundle_dir, on_conflict="create")
    assert cloned["import_action"] == "created"
    assert cloned["slug"].startswith("nova-")
    assert cloned["active_version"]["system_prompt"] == "Nova updated."
    db.close()


def test_import_security_path_traversal_system_preset_and_rbac(tmp_path: Path) -> None:
    # 1. Zip-slip traversal rejected with 400
    slip_buf = io.BytesIO()
    with zipfile.ZipFile(slip_buf, "w") as zf:
        zf.writestr("../evil.txt", "pwned")
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "sec_data"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        r_slip = client.post("/api/characters/import", content=slip_buf.getvalue())
        assert r_slip.status_code == 400

        # 2. Symlink entry inside zip rejected with 400
        sym_buf = io.BytesIO()
        with zipfile.ZipFile(sym_buf, "w") as zf:
            zi = zipfile.ZipInfo("characters/bad/portrait.png")
            zi.create_system = 3
            zi.external_attr = (0o120777 << 16)
            zf.writestr(zi, "/etc/passwd")
        r_sym = client.post("/api/characters/import", content=sym_buf.getvalue())
        assert r_sym.status_code == 400

        # 3. character.toml referencing traversal portrait + reserved system preset strips both safely
        bad_toml = (
            'slug = "safe-import"\n'
            'name = "Safe Import"\n'
            'system_prompt = "Safe prompt."\n'
            'portrait = "../../etc/passwd"\n'
            'heylook_preset_id = "sys_123"\n'
            'heylook_preset_name = "talking head system: Character Draft"\n'
            '[voice]\n'
            'mode = "custom_voice"\n'
            'voice_id = "default"\n'
        )
        safe_buf = io.BytesIO()
        with zipfile.ZipFile(safe_buf, "w") as zf:
            zf.writestr("character.toml", bad_toml)
        r_safe = client.post("/api/characters/import", content=safe_buf.getvalue())
        assert r_safe.status_code == 200
        imported = repo.get_character("safe-import")
        assert imported is not None
        assert imported["active_version"]["primary_portrait_sha256"] is None
        assert imported["heylook_preset_id"] is None
        assert imported["heylook_preset_name"] is None

    # 4. Admin RBAC under trusted_proxy
    app_rbac = create_orchestrator_app(
        AppConfig(
            auth=AuthConfig(
                mode="trusted_proxy",
                trusted_proxy_ips=["testclient"],
                proxy_secret="sec-b",
                admin_group="admins",
            )
        ).with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "rbac_data",
    )
    member_h = {"X-Proxy-Secret": "sec-b", "Remote-User": "kid", "Remote-Groups": "family"}
    admin_h = {"X-Proxy-Secret": "sec-b", "Remote-User": "dad", "Remote-Groups": "admins"}
    with TestClient(app_rbac) as c_rbac:
        assert c_rbac.get("/api/characters/dirk/export.zip", headers=member_h).status_code == 403
        assert c_rbac.get("/api/characters/export-all.zip", headers=member_h).status_code == 403
        assert c_rbac.post("/api/characters/import", headers=member_h, content=safe_buf.getvalue()).status_code == 403
        assert c_rbac.get("/api/characters/export-all.zip", headers=admin_h).status_code == 200


def test_import_reregisters_cloned_voice_on_heylook_and_survives_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build source zip with cloned_voice + voice_ref.wav
    src_app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "v_src"
    )
    src_repo = _find_repo(src_app)
    with TestClient(src_app) as src_c:
        voice_sha = src_repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
        src_repo.create_character(
            name="Voice Carrier",
            slug="voice-carrier",
            system_prompt="You carry a cloned voice.",
            voice_mode="cloned_voice",
            voice_id="carrier_v1",
            voice_ref_sha256=voice_sha,
            voice_ref_text="Testing voice transfer.",
        )
        carrier_zip = src_c.get("/api/characters/voice-carrier/export.zip").content

    transport, state = _make_mock_heylook_transport(registered_voices=[])

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(
        heylook=HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", model="chat", preload_on_start=False),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-Base-bf16"),
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-Base-bf16"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False

    dst_app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "v_dst")
    with TestClient(dst_app) as dst_c:
        imp_ok = dst_c.post("/api/characters/import", content=carrier_zip)
        assert imp_ok.status_code == 200
        assert len(state["register_calls"]) == 1
        assert "carrier_v1" in state["register_calls"][0]

        # Modified import still succeeds when heylook is offline
        state["offline"] = True
        mod_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(carrier_zip), "r") as zin, zipfile.ZipFile(mod_buf, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "character.toml":
                    data = data.decode("utf-8").replace(
                        "You carry a cloned voice.", "You carry an updated cloned voice."
                    ).encode("utf-8")
                zout.writestr(item, data)
        imp_off = dst_c.post("/api/characters/import", content=mod_buf.getvalue())
        assert imp_off.status_code == 200
        assert imp_off.json()["updated"] == 1


def test_cli_export_and_import_zip_and_directory_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src_data = tmp_path / "cli_src"
    db = Database(src_data / "talking_head.db")
    db.migrate()
    blobs = BlobStore(src_data, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()
    repo.seed_defaults()
    repo.create_character(name="CLI Chef", slug="cli-chef", system_prompt="You cook soup.")
    repo.add_memory("cli-chef", fact_text="Likes miso.", profile_id="family")
    db.close()

    zip_out = tmp_path / "all.zip"
    assert run_cli(["export", "--data-dir", str(src_data), "--out", str(zip_out)]) == 0
    assert zip_out.is_file()

    dir_out = tmp_path / "custom_only_dir"
    assert run_cli(["export", "--data-dir", str(src_data), "--custom-only", "--out", str(dir_out)]) == 0
    assert (dir_out / "characters" / "cli-chef" / "character.toml").is_file()
    assert not (dir_out / "characters" / "dirk").exists()

    dst_data = tmp_path / "cli_dst"
    assert run_cli(["import", str(zip_out), "--data-dir", str(dst_data)]) == 0
    capsys.readouterr()

    db2 = Database(dst_data / "talking_head.db")
    db2.migrate()
    repo2 = Repository(db2, BlobStore(dst_data, db2))
    chef = repo2.get_character("cli-chef")
    assert chef is not None
    assert chef["active_version"]["system_prompt"] == "You cook soup."
    assert len(repo2.list_memories("cli-chef", profile_id="family")) == 1
    db2.close()


def test_import_create_rescopes_colliding_cloned_voice_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport, state = _make_mock_heylook_transport(registered_voices=[])

    def _fake_create_llm(cfg: HeylookConfig) -> HeylookMessagesClient:
        c = HeylookMessagesClient(cfg)
        c._client = httpx.AsyncClient(base_url="http://heylook.test", transport=transport)
        return c

    monkeypatch.setattr("talking_head.orchestrator.app.create_llm_client", _fake_create_llm)

    cfg = AppConfig(
        heylook=HeylookConfig(backend="heylook_messages", base_url="http://heylook.test", model="chat", preload_on_start=False),
        tts=TTSConfig(backend="heylook_audio", model="Qwen3-TTS-12Hz-1.7B-Base-bf16"),
    ).with_mock_mode()
    cfg.heylook.backend = "heylook_messages"
    cfg.heylook.base_url = "http://heylook.test"
    cfg.tts.backend = "heylook_audio"
    cfg.tts.model = "Qwen3-TTS-12Hz-1.7B-Base-bf16"
    cfg.orchestrator.auto_tune_runtime = False
    cfg.orchestrator.sync_system_presets = False

    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "rescope_data")
    repo = _find_repo(app)
    with TestClient(app) as client:
        voice_sha = repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
        repo.create_character(
            name="Barry",
            slug="barry",
            system_prompt="You are Barry.",
            voice_mode="cloned_voice",
            voice_id="barry_clip_1234",
            voice_ref_sha256=voice_sha,
            voice_ref_text="Hot pizza.",
        )
        barry_zip = client.get("/api/characters/barry/export.zip").content

        imp = client.post("/api/characters/import?on_conflict=create", content=barry_zip)
        assert imp.status_code == 200
        body = imp.json()
        assert body["created"] == 1
        assert body["errors"] == []

        copied_slug = body["characters"][0]["slug"]
        assert copied_slug.startswith("barry-")
        copied = repo.get_character(copied_slug)
        assert copied is not None
        copy_voice_id = copied["active_version"]["voice_id"]
        assert copy_voice_id != "barry_clip_1234"
        assert VOICE_NAME_RE.match(copy_voice_id)
        assert not repo.is_voice_owned_by_other_character(copy_voice_id, exclude_character_id=copied["id"])

        original = repo.get_character("barry")
        assert original is not None
        assert original["active_version"]["voice_id"] == "barry_clip_1234"

        assert len(state["register_calls"]) == 1
        form_lines = state["register_calls"][0].splitlines()
        assert copy_voice_id in form_lines
        assert "barry_clip_1234" not in form_lines


def test_import_strips_reserved_system_preset_by_id(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "preset_id_data"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        repo.upsert_app_preset_seed(
            "character_draft",
            preset_name="Talking Head System: Character Draft",
            preset_id="sys_renamed_99",
            seeded_sha256="abc",
        )
        renamed_toml = (
            'slug = "renamed-sys-import"\n'
            'name = "Renamed Sys Import"\n'
            'system_prompt = "Safe prompt."\n'
            'heylook_preset_id = "sys_renamed_99"\n'
            'heylook_preset_name = "My Renamed Draft"\n'
            '[voice]\n'
            'mode = "custom_voice"\n'
            'voice_id = "default"\n'
        )
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("character.toml", renamed_toml)
        r = client.post("/api/characters/import", content=zbuf.getvalue())
        assert r.status_code == 200
        imported = repo.get_character("renamed-sys-import")
        assert imported is not None
        assert imported["heylook_preset_id"] is None
        assert imported["heylook_preset_name"] is None

        # Direct repo import also strips live-only reserved preset IDs passed by caller
        live_dir = tmp_path / "live_only_bundle"
        live_dir.mkdir(parents=True, exist_ok=True)
        (live_dir / "character.toml").write_text(
            (
                'slug = "live-sys-import"\n'
                'name = "Live Sys Import"\n'
                'system_prompt = "Safe prompt."\n'
                'heylook_preset_id = "sys_live_only_42"\n'
                'heylook_preset_name = "Custom Draft Label"\n'
                '[voice]\n'
                'mode = "custom_voice"\n'
                'voice_id = "default"\n'
            ),
            encoding="utf-8",
        )
        res = repo.import_character_bundle(live_dir, reserved_preset_ids={"sys_live_only_42"})
        assert res["heylook_preset_id"] is None
        assert res["heylook_preset_name"] is None


def test_import_preserves_existing_media_and_guards_missing_clone_wav(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "media_keep"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        portrait_sha = repo._blobs.put_bytes(_PNG_1X1, kind="portrait", mime_type="image/png", ext="png")
        voice_sha = repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
        repo.create_character(
            name="Mina",
            slug="mina",
            system_prompt="Original Mina.",
            primary_portrait_sha256=portrait_sha,
            voice_mode="cloned_voice",
            voice_id="mina_clip_1",
            voice_ref_sha256=voice_sha,
            voice_ref_text="Original ref text.",
        )

        # Updating Mina without portrait/ref_audio preserves existing portrait, WAV, and transcript
        update_toml = (
            'slug = "mina"\n'
            'name = "Mina"\n'
            'system_prompt = "Updated Mina prompt."\n'
            'portrait = ""\n'
            '[voice]\n'
            'mode = "cloned_voice"\n'
            'voice_id = "mina_clip_1"\n'
            'ref_audio = ""\n'
            'ref_text = ""\n'
        )
        z_upd = io.BytesIO()
        with zipfile.ZipFile(z_upd, "w") as zf:
            zf.writestr("character.toml", update_toml)
        r_upd = client.post("/api/characters/import?on_conflict=update", content=z_upd.getvalue())
        assert r_upd.status_code == 200
        mina = repo.get_character("mina")
        assert mina is not None
        ver = mina["active_version"]
        assert ver["system_prompt"] == "Updated Mina prompt."
        assert ver["primary_portrait_sha256"] == portrait_sha
        assert ver["voice_mode"] == "cloned_voice"
        assert ver["voice_id"] == "mina_clip_1"
        assert ver["voice_ref_sha256"] == voice_sha
        assert ver["voice_ref_text"] == "Original ref text."

        # Creating a cloned_voice character with no sample falls back to built-in voice with warning
        orphan_toml = (
            'slug = "orphan-clone"\n'
            'name = "Orphan Clone"\n'
            'system_prompt = "Hello."\n'
            '[voice]\n'
            'mode = "cloned_voice"\n'
            'voice_id = "orphan_clip"\n'
            'ref_audio = ""\n'
        )
        z_new = io.BytesIO()
        with zipfile.ZipFile(z_new, "w") as zf:
            zf.writestr("character.toml", orphan_toml)
        r_new = client.post("/api/characters/import?on_conflict=update", content=z_new.getvalue())
        assert r_new.status_code == 200
        body = r_new.json()
        assert body["created"] == 1
        assert body["characters"][0].get("warnings")
        orphan = repo.get_character("orphan-clone")
        assert orphan is not None
        assert orphan["active_version"]["voice_mode"] == "custom_voice"
        assert orphan["active_version"]["voice_id"] == "default"


def test_import_rejects_non_finite_speed_and_pitch_and_clamps_bounds(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "float_bounds"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        for idx, expr in enumerate(("speed = inf", "speed = nan", "pitch_semitones = inf"), start=1):
            bad_toml = (
                f'slug = "bad-num-{idx}"\n'
                f'name = "Bad Num {idx}"\n'
                'system_prompt = "Test."\n'
                '[voice]\n'
                'mode = "custom_voice"\n'
                'voice_id = "ryan"\n'
                f'{expr}\n'
            )
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr("character.toml", bad_toml)
            resp = client.post("/api/characters/import", content=zbuf.getvalue())
            assert resp.status_code == 200
            data = resp.json()
            assert data["created"] == 0
            assert len(data["errors"]) == 1
            assert repo.get_character(f"bad-num-{idx}") is None

        # Catalog endpoint must still serialize valid JSON
        assert client.get("/api/characters").status_code == 200

        # Out-of-bounds finite speed/pitch and unknown fx_preset clamp safely
        clamp_toml = (
            'slug = "clamped-voice"\n'
            'name = "Clamped"\n'
            'system_prompt = "Clamp test."\n'
            '[voice]\n'
            'mode = "custom_voice"\n'
            'voice_id = "ryan"\n'
            'speed = 2.5\n'
            'pitch_semitones = -12.0\n'
            'fx_preset = "bogus"\n'
        )
        z_clamp = io.BytesIO()
        with zipfile.ZipFile(z_clamp, "w") as zf:
            zf.writestr("character.toml", clamp_toml)
        r_clamp = client.post("/api/characters/import", content=z_clamp.getvalue())
        assert r_clamp.status_code == 200
        assert r_clamp.json()["created"] == 1
        clamped = repo.get_character("clamped-voice")
        assert clamped is not None
        assert clamped["active_version"]["speech_speed"] == pytest.approx(1.35)
        assert clamped["active_version"]["speech_pitch_semitones"] == pytest.approx(-6.0)
        assert clamped["active_version"]["voice_fx_preset"] == "none"


def test_import_corrupted_zip_returns_400_and_cli_exits_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zbuf = io.BytesIO()
    payload = ("slug = \"bad\"\nname = \"Bad\"\nsystem_prompt = \"" + ("abc " * 200) + "\"\n")
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("character.toml", payload)
    corrupted = bytearray(zbuf.getvalue())
    marker = corrupted.index(b"character.toml") + len(b"character.toml") + 2
    corrupted[marker : marker + 8] = b"\xff" * 8
    corrupted_bytes = bytes(corrupted)

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "corrupt_api"
    )
    with TestClient(app) as client:
        r = client.post("/api/characters/import", content=corrupted_bytes)
        assert r.status_code == 400
        assert "bundle" in r.json()["detail"].lower()

    corrupt_path = tmp_path / "corrupt.zip"
    corrupt_path.write_bytes(corrupted_bytes)
    cli_data = tmp_path / "corrupt_cli"
    rc = run_cli(["import", str(corrupt_path), "--data-dir", str(cli_data)])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err


def test_import_capitalized_slug_updates_existing_character(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))
    repo.ensure_default_profile()
    repo.create_character(name="Barry", slug="barry", system_prompt="Barry v1.")

    bdir = tmp_path / "BarryBundle"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "character.toml").write_text(
        'slug = "Barry"\nname = "Barry"\nsystem_prompt = "Barry v2."\n',
        encoding="utf-8",
    )
    res = repo.import_characters_bundle(bdir, on_conflict="update")
    assert res["updated"] == 1
    assert res["created"] == 0
    assert [c["slug"] for c in repo.list_characters()] == ["barry"]
    assert repo.get_character("barry")["active_version"]["system_prompt"] == "Barry v2."
    db.close()


def test_import_voice_ownership_parity_and_malformed_memories_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))
    repo.ensure_default_profile()
    voice_sha = repo._blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
    repo.create_character(
        name="Owner",
        slug="owner",
        system_prompt="Owns a clone.",
        voice_mode="cloned_voice",
        voice_id="owner_clip_v1",
        voice_ref_sha256=voice_sha,
    )

    ext_dir = tmp_path / "ext_thief"
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / "character.toml").write_text(
        'slug = "ext-thief"\nname = "Thief"\nsystem_prompt = "Hi."\n[voice]\nmode = "external"\nvoice_id = "owner_clip_v1"\n',
        encoding="utf-8",
    )
    ext_res = repo.import_characters_bundle(ext_dir, on_conflict="update")
    assert ext_res["created"] == 0
    assert len(ext_res["errors"]) == 1
    assert repo.get_character("ext-thief") is None

    cust_dir = tmp_path / "cust_bad_mem"
    cust_dir.mkdir(parents=True, exist_ok=True)
    (cust_dir / "character.toml").write_text(
        'slug = "cust-ok"\nname = "Cust OK"\nsystem_prompt = "Hi."\n[voice]\nmode = "custom_voice"\nvoice_id = "owner_clip_v1"\n',
        encoding="utf-8",
    )
    (cust_dir / "memories.json").write_text('["not", "an", "object"]', encoding="utf-8")
    cust_res = repo.import_characters_bundle(cust_dir, on_conflict="update")
    assert cust_res["created"] == 1
    assert cust_res["errors"] == []
    assert len(cust_res["characters"][0]["warnings"]) == 2
    cust = repo.get_character("cust-ok")
    assert cust is not None
    assert cust["active_version"]["voice_id"] == "default"
    db.close()


def test_import_dry_run_preview_lists_changes_without_mutating(tmp_path: Path) -> None:
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "dry_run_data"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        before_dirk = repo.get_character("dirk")
        assert before_dirk is not None
        before_rv = before_dirk["row_version"]

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr(
                "characters/dirk/character.toml",
                'slug = "dirk"\nname = "Dirk"\nsystem_prompt = "Updated."\n',
            )
            zf.writestr(
                "characters/preview-new/character.toml",
                'slug = "preview-new"\nname = "Preview New"\nsystem_prompt = "New."\n',
            )
            zf.writestr(
                "characters/bad-entry/character.toml",
                'slug = "bad-entry"\nname = "Bad"\nsystem_prompt = "Oops."\n[voice]\nspeed = inf\n',
            )

        r = client.post("/api/characters/import?dry_run=true", content=zbuf.getvalue())
        assert r.status_code == 200
        preview = r.json()
        assert preview["dry_run"] is True
        assert [c["slug"] for c in preview["will_update"]] == ["dirk"]
        assert [c["slug"] for c in preview["will_create"]] == ["preview-new"]
        assert len(preview["errors"]) == 1 and preview["errors"][0]["dir"] == "bad-entry"

        # DB must be completely untouched
        assert repo.get_character("preview-new") is None
        after_dirk = repo.get_character("dirk")
        assert after_dirk is not None and after_dirk["row_version"] == before_rv


def test_unedited_backup_restored_over_locally_edited_builtin_resumes_shipped_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Edition 1 source exports unedited dirk sheet + custom voice
    db1 = Database(tmp_path / "src_ed1" / "talking_head.db")
    db1.migrate()
    r1 = Repository(db1, BlobStore(tmp_path / "src_ed1", db1))
    r1.ensure_default_profile()
    r1.seed_defaults()
    r1.patch_character("dirk", row_version=r1.get_character("dirk")["row_version"], updates={"voice_id": "aiden"})
    backup_dir = tmp_path / "ed1_dirk_backup"
    r1.export_character_bundle("dirk", backup_dir)
    assert "sheet_unedited = true" in (backup_dir / "character.toml").read_text(encoding="utf-8")
    db1.close()

    # Target DB starts on edition 1, user edits dirk prompt locally, then app upgrades to edition 2
    db2 = Database(tmp_path / "dst" / "talking_head.db")
    db2.migrate()
    r2 = Repository(db2, BlobStore(tmp_path / "dst", db2))
    r2.ensure_default_profile()
    r2.seed_defaults()
    r2.patch_character(
        "dirk",
        row_version=r2.get_character("dirk")["row_version"],
        updates={"system_prompt": "Local custom Dirk."},
    )
    monkeypatch.setitem(
        DEFAULT_PERSONAS,
        "dirk",
        DEFAULT_PERSONAS["dirk"].model_copy(update={"system_prompt": "Dirk edition 2."}),
    )
    r2.seed_defaults()
    assert r2.get_character("dirk")["active_version"]["system_prompt"] == "Local custom Dirk."

    # Restoring the unedited backup adopts edition 2 shipped sheet and sets a current baseline
    imp = r2.import_character_bundle(backup_dir, on_conflict="update")
    assert imp["active_version"]["system_prompt"] == "Dirk edition 2."
    assert imp["active_version"]["voice_id"] == "aiden"
    assert r2._is_builtin_sheet_unedited("dirk") is True

    # Edition 3 ships -> restored dirk keeps receiving shipped updates while preserving voice
    monkeypatch.setitem(
        DEFAULT_PERSONAS,
        "dirk",
        DEFAULT_PERSONAS["dirk"].model_copy(update={"system_prompt": "Dirk edition 3."}),
    )
    r2.seed_defaults()
    assert r2.get_character("dirk")["active_version"]["system_prompt"] == "Dirk edition 3."
    assert r2.get_character("dirk")["active_version"]["voice_id"] == "aiden"
    db2.close()


def test_import_checks_historical_clone_ownership_and_avoids_orphan_blobs(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()

    voice_sha = blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
    owner = repo.create_character(
        name="Historic Owner",
        slug="historic-owner",
        system_prompt="Was cloned.",
        voice_mode="cloned_voice",
        voice_id="hist_clone_1",
        voice_ref_sha256=voice_sha,
    )
    # Switch owner away to a built-in speaker in v2; hist_clone_1 stays in v1 history
    repo.patch_character(
        owner["id"],
        row_version=owner["row_version"],
        updates={"voice_mode": "custom_voice", "voice_id": "ryan"},
    )

    new_bundle = tmp_path / "borrow_hist"
    new_bundle.mkdir(parents=True, exist_ok=True)
    (new_bundle / "voice_ref.wav").write_bytes(_FAKE_WAV + b"\x00\x00")
    (new_bundle / "character.toml").write_text(
        (
            'slug = "borrower"\n'
            'name = "Borrower"\n'
            'system_prompt = "Borrows voice."\n'
            '[voice]\n'
            'mode = "cloned_voice"\n'
            'voice_id = "hist_clone_1"\n'
            'ref_audio = "voice_ref.wav"\n'
        ),
        encoding="utf-8",
    )
    res = repo.import_character_bundle(new_bundle, on_conflict="update")
    assert res["active_version"]["voice_id"] != "hist_clone_1"
    assert res["active_version"]["voice_id"].startswith("hist_clone_1_")

    # Refused external import must leave zero new blobs on disk or in media_blobs
    with db.read_conn() as conn:
        blobs_before = conn.execute("SELECT COUNT(*) AS n FROM media_blobs").fetchone()["n"]
    refused_dir = tmp_path / "refused_external"
    refused_dir.mkdir(parents=True, exist_ok=True)
    unique_png = _PNG_1X1 + b"\x00extra_marker"
    (refused_dir / "portrait.png").write_bytes(unique_png)
    (refused_dir / "character.toml").write_text(
        (
            'slug = "steal-hist"\n'
            'name = "Steal"\n'
            'system_prompt = "No."\n'
            'portrait = "portrait.png"\n'
            '[voice]\n'
            'mode = "external"\n'
            'voice_id = "hist_clone_1"\n'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="belongs to another character"):
        repo.import_character_bundle(refused_dir, on_conflict="update")
    with db.read_conn() as conn:
        blobs_after = conn.execute("SELECT COUNT(*) AS n FROM media_blobs").fetchone()["n"]
    assert blobs_after == blobs_before
    db.close()


def test_import_warns_on_missing_ref_audio_without_clobbering_transcript_or_voice_id(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.ensure_default_profile()

    voice_sha = blobs.put_bytes(_FAKE_WAV, kind="audio_isolated", mime_type="audio/wav", ext="wav")
    repo.create_character(
        name="Mina",
        slug="mina",
        system_prompt="Mina v1.",
        voice_mode="cloned_voice",
        voice_id="mina_clip_orig",
        voice_ref_sha256=voice_sha,
        voice_ref_text="Original preserved transcript.",
    )

    bdir = tmp_path / "mina_broken_ref"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "character.toml").write_text(
        (
            'slug = "mina"\n'
            'name = "Mina"\n'
            'system_prompt = "Mina v2."\n'
            '[voice]\n'
            'mode = "cloned_voice"\n'
            'voice_id = "mismatched_new_id"\n'
            'ref_audio = "missing.wav"\n'
            'ref_text = "Wrong transcript for old wav"\n'
        ),
        encoding="utf-8",
    )
    res = repo.import_character_bundle(bdir, on_conflict="update")
    ver = res["active_version"]
    assert ver["system_prompt"] == "Mina v2."
    assert ver["voice_ref_sha256"] == voice_sha
    assert ver["voice_ref_text"] == "Original preserved transcript."
    assert ver["voice_id"] == "mina_clip_orig"
    assert any("missing.wav" in w for w in res["import_warnings"])
    db.close()


def test_duplicate_slugs_in_bulk_zip_rejected_for_update_and_skip_but_allowed_for_create(
    tmp_path: Path,
) -> None:
    zbuf2 = io.BytesIO()
    with zipfile.ZipFile(zbuf2, "w") as zf:
        zf.writestr(
            "characters/a/character.toml",
            'slug = "dup-char"\nname = "First"\nsystem_prompt = "First wins."\n',
        )
        zf.writestr(
            "characters/b/character.toml",
            'slug = "Dup-Char"\nname = "Second"\nsystem_prompt = "Second."\n',
        )
    dup_zip = zbuf2.getvalue()

    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "dup_data"
    )
    repo = _find_repo(app)
    with TestClient(app) as client:
        prev = client.post("/api/characters/import?on_conflict=update&dry_run=true", content=dup_zip)
        assert prev.status_code == 200
        pb = prev.json()
        assert [c["slug"] for c in pb["will_create"]] == ["dup-char"]
        assert len(pb["errors"]) == 1 and pb["errors"][0]["dir"] == "b"

        imp = client.post("/api/characters/import?on_conflict=update", content=dup_zip)
        assert imp.status_code == 200
        ib = imp.json()
        assert ib["created"] == 1
        assert len(ib["errors"]) == 1 and ib["errors"][0]["dir"] == "b"
        assert repo.get_character("dup-char")["active_version"]["system_prompt"] == "First wins."

        # Same archive under on_conflict=skip also rejects duplicate b by name
        imp_skip = client.post("/api/characters/import?on_conflict=skip", content=dup_zip).json()
        assert imp_skip["skipped"] == 1
        assert len(imp_skip["errors"]) == 1 and imp_skip["errors"][0]["dir"] == "b"

        # Under on_conflict=create, both are created cleanly
        imp_create = client.post("/api/characters/import?on_conflict=create", content=dup_zip).json()
        assert imp_create["created"] == 2
        assert imp_create["errors"] == []


def test_safe_extract_zip_propagates_disk_write_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import errno
    from talking_head.db.bundles import BundleError, safe_extract_zip

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("character.toml", 'slug = "x"\nname = "X"\nsystem_prompt = "Hi."\n')

    real_open = builtins.open

    class _FullDiskFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    def _fake_open(file, mode="r", *args, **kwargs):
        if "wb" in str(mode) and "character.toml" in str(file):
            return _FullDiskFile()
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _fake_open)
    with pytest.raises(OSError) as exc_info:
        safe_extract_zip(zbuf.getvalue(), tmp_path / "out")
    assert not isinstance(exc_info.value, BundleError)
    assert exc_info.value.errno == errno.ENOSPC


def test_bundle_roundtrip_preserves_extended_studio_and_illusion_fields(tmp_path: Path) -> None:
    src_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "src_ext",
    )
    with TestClient(src_app) as src_client:
        c = src_client.post(
            "/api/characters",
            json={
                "name": "Captain Ember",
                "tagline": "Skyship navigator",
                "badge": "EMBER · LIVE",
                "greeting": "All aboard the cloud deck!",
                "system_prompt": "You are Captain Ember.",
                "appearance_summary": "Brass goggles and a teal cloak.",
                "show_own_portrait": False,
                "starter_hooks": ["Plot a course!", "Show me the clouds."],
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
                "tts_instruct": "Crisp upbeat navigator tone.",
                "voice_design_description": "Young theatrical sky captain voice.",
                "dynamic_emotion_instruct": True,
                "tts_prosody": {"warm": 0.4, "energetic": 0.5},
                "tts_overrides": {
                    "language": "English",
                    "temperature": 0.82,
                    "top_k": 40,
                    "subtalker_temperature": 0.25,
                    "seed": 1234,
                },
                "llm_temperature": 0.92,
                "tags": ["skyship", "navigator"],
            },
        )
        assert c.status_code == 200
        created = c.json()
        exp = src_client.get(f"/api/characters/{created['id']}/export.zip")
        assert exp.status_code == 200
        zip_bytes = exp.content

    dst_app = create_orchestrator_app(
        AppConfig().with_mock_mode(),
        in_process_renderer=True,
        data_dir=tmp_path / "dst_ext",
    )
    dst_repo = _find_repo(dst_app)
    with TestClient(dst_app) as dst_client:
        imp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=zip_bytes,
            headers={"Content-Type": "application/zip"},
        )
        assert imp.status_code == 200
        assert imp.json()["created"] == 1

        loaded = dst_repo.get_character(created["slug"])
        assert loaded is not None
        ver = loaded["active_version"]
        assert ver["starter_hooks"] == ["Plot a course!", "Show me the clouds."]
        assert ver["extras"]["appearance_summary"] == "Brass goggles and a teal cloak."
        assert ver["extras"]["show_own_portrait"] is False
        assert ver["extras"]["voice_design_description"] == "Young theatrical sky captain voice."
        assert ver["extras"]["dynamic_emotion_instruct"] is True
        assert ver["engine_overrides"]["tts_prosody"] == {"warm": 0.4, "energetic": 0.5}
        assert ver["engine_overrides"]["qwen3_tts"]["instruct"] == "Crisp upbeat navigator tone."
        assert ver["engine_overrides"]["qwen3_tts"]["language"] == "English"
        assert ver["engine_overrides"]["qwen3_tts"]["temperature"] == pytest.approx(0.82)
        assert ver["engine_overrides"]["qwen3_tts"]["top_k"] == 40
        assert ver["engine_overrides"]["qwen3_tts"]["subtalker_temperature"] == pytest.approx(0.25)
        assert ver["engine_overrides"]["qwen3_tts"]["seed"] == 1234
        assert ver["engine_overrides"]["llm"]["temperature"] == pytest.approx(0.92)
        assert loaded["tags"] == ["skyship", "navigator"]

        # Re-importing the exact same bundle skips as unchanged (verifying tts_overrides equality).
        reimp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=zip_bytes,
            headers={"Content-Type": "application/zip"},
        )
        assert reimp.status_code == 200
        assert reimp.json()["skipped"] == 1
        assert reimp.json()["updated"] == 0

        # Mutating tts_overrides in character.toml triggers an update and applies the new value.
        mut_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zin, zipfile.ZipFile(
            mut_buf, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for item in zin.infolist():
                raw_bytes = zin.read(item.filename)
                if item.filename.endswith("character.toml"):
                    toml_text = raw_bytes.decode("utf-8")
                    assert "[voice.overrides]" in toml_text
                    raw_bytes = toml_text.replace("seed = 1234", "seed = 5678").encode("utf-8")
                zout.writestr(item, raw_bytes)
        upd = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=mut_buf.getvalue(),
            headers={"Content-Type": "application/zip"},
        )
        assert upd.status_code == 200
        assert upd.json()["updated"] == 1
        refreshed = dst_repo.get_character(created["slug"])
        assert refreshed is not None
        qtts_after = refreshed["active_version"]["engine_overrides"]["qwen3_tts"]
        assert qtts_after["seed"] == 5678
        assert qtts_after["instruct"] == "Crisp upbeat navigator tone."


def test_safe_extract_zip_enforces_max_files_max_bytes_backslash_and_finder_wrapper(
    tmp_path: Path,
) -> None:
    """safe_extract_zip must reject zip bombs, file floods, Windows paths, and unwrap Finder folders."""
    from talking_head.db.bundles import BundleError, safe_extract_zip

    # 1. File count limit (max_files)
    buf_files = io.BytesIO()
    with zipfile.ZipFile(buf_files, "w") as zf:
        for i in range(4):
            zf.writestr(f"f{i}.txt", "ok")
    with pytest.raises(BundleError, match="maximum file count"):
        safe_extract_zip(buf_files.getvalue(), tmp_path / "out_files", max_files=3)

    # 2. Decompressed byte limit (zip bomb guard)
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.txt", b"A" * 2048)
    with pytest.raises(BundleError, match="maximum extracted size"):
        safe_extract_zip(buf_bomb.getvalue(), tmp_path / "out_bomb", max_bytes=1024)

    # 3. Backslash and Windows drive-letter entries rejected
    for bad_name in ("sub\\evil.txt", "C:evil.txt"):
        buf_bad = io.BytesIO()
        with zipfile.ZipFile(buf_bad, "w") as zf:
            zf.writestr(bad_name, "nope")
        with pytest.raises(BundleError):
            safe_extract_zip(buf_bad.getvalue(), tmp_path / f"out_{abs(hash(bad_name))}")

    # 4. __MACOSX metadata ignored and single top-level Finder wrapper directory unwrapped
    buf_finder = io.BytesIO()
    with zipfile.ZipFile(buf_finder, "w") as zf:
        zf.writestr("__MACOSX/._character.toml", "junk")
        zf.writestr("MyCharBundle/character.toml", 'name = "Finder"\n')
    extracted_root = safe_extract_zip(buf_finder.getvalue(), tmp_path / "out_finder")
    assert extracted_root.name == "MyCharBundle"
    assert (extracted_root / "character.toml").is_file()
    assert not (tmp_path / "out_finder" / "__MACOSX").exists()
