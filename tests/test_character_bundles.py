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
    for route in app.routes:
        if getattr(route, "path", None) == "/api/characters":
            for cell in route.endpoint.__closure__ or ():
                if isinstance(cell.cell_contents, Repository):
                    return cell.cell_contents
    raise AssertionError("Repository closure not found")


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
        assert first_imp["updated"] >= 5
        assert first_imp["errors"] == []

        slugs = [c["slug"] for c in dst_repo.list_characters()]
        assert "teacher" in slugs and "barry" in slugs
        assert not any(s.startswith("teacher-") for s in slugs)
        restored_teacher = dst_repo.get_character("teacher")
        assert restored_teacher is not None
        assert restored_teacher["active_version"]["voice_id"] == "teacher_vd_48d57c"
        assert restored_teacher["active_version"]["voice_mode"] == "cloned_voice"

        # Repeated import deduplicates memories
        second_imp = dst_client.post(
            "/api/characters/import?on_conflict=update",
            content=archive_bytes,
            headers={"Content-Type": "application/zip"},
        ).json()
        assert second_imp["updated"] >= 6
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

        # Import still succeeds when heylook is offline
        state["offline"] = True
        imp_off = dst_c.post("/api/characters/import", content=carrier_zip)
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
