"""A character's stored voice must always be able to speak.

The Workshop once stored `voice_mode = custom_voice` together with a clone-style voice id
(`dirk_ff5aeb`) and a reference recording, because a plain save sent the mode select, the
free-text voice id and a pending recording independently. The built-in TTS model was then
asked for a speaker it does not have and every turn failed. These tests pin the server-side
rules that make that combination impossible to store, however the request is shaped.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from talking_head.audio_utils import pcm16_to_wav_bytes
from talking_head.clients.heylook import HeylookMessagesClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import (
    AppConfig,
    HeylookConfig,
    OrchestratorConfig,
    RendererConfig,
    STTConfig,
    TTSConfig,
)
from talking_head.db import BlobStore, Repository
from talking_head.orchestrator.app import create_orchestrator_app

CUSTOM_MODEL = "Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
BASE_MODEL = "Qwen3-TTS-12Hz-1.7B-Base-bf16"
DESIGN_MODEL = "Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"
SPEAKERS = ["aiden", "ryan", "serena"]


def _wav(seed: int = 1) -> bytes:
    return pcm16_to_wav_bytes(bytes([seed % 251, 3]) * 4800, sample_rate=24000)


def _wav_b64(seed: int = 1) -> str:
    return base64.b64encode(_wav(seed)).decode("ascii")


def _mock_app(tmp_path: Path) -> Any:
    """No speech server: the built-in speaker list cannot be verified."""
    return create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )


def _heylook_app(tmp_path: Path, *, with_base: bool = True, with_design: bool = False) -> Any:
    """A speech server that lists its models, so built-in speakers can be verified."""
    registered: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/models":
            data: list[dict[str, Any]] = [
                {"id": "Qwen4-test", "provider": "mlx", "capabilities": ["chat"]},
                {
                    "id": CUSTOM_MODEL,
                    "provider": "mlx",
                    "capabilities": ["tts", "tts_streaming", "tts_instruct"],
                    "engine": {
                        "audio": {
                            "kind": "tts",
                            "tts_model_type": "custom_voice",
                            "supports_instruct": True,
                            "voices": SPEAKERS,
                        }
                    },
                },
            ]
            if with_base:
                data.append(
                    {
                        "id": BASE_MODEL,
                        "provider": "mlx",
                        "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                        "engine": {
                            "audio": {
                                "kind": "tts",
                                "tts_model_type": "base",
                                "supports_instruct": False,
                                "voices": list(registered),
                            }
                        },
                    }
                )
            if with_design:
                data.append(
                    {
                        "id": DESIGN_MODEL,
                        "provider": "mlx",
                        "capabilities": ["tts", "tts_instruct"],
                        "engine": {
                            "audio": {
                                "kind": "tts",
                                "tts_model_type": "voice_design",
                                "supports_instruct": True,
                                "voices": [],
                            }
                        },
                    }
                )
            return httpx.Response(200, json={"data": data})
        if path == "/v1/audio/voices" and request.method == "POST":
            body = request.content.decode("latin-1")
            marker = 'name="name"\r\n\r\n'
            if marker in body:
                registered.append(body.split(marker, 1)[1].split("\r\n", 1)[0])
            return httpx.Response(200, json={"ok": True})
        if path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {}})
        return httpx.Response(404)

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_tune_runtime=False, auto_dream_on_close=False),
        heylook=HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model="Qwen4-test",
            preload_on_start=False,
        ),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(backend="mock", model=CUSTOM_MODEL, voice="ryan"),
        renderer=RendererConfig(backend="mock"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    hl = app.state.services.llm
    assert isinstance(hl, HeylookMessagesClient)
    hl._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )
    return app


def _create(client: TestClient, name: str = "Barry", **extra: Any) -> dict[str, Any]:
    resp = client.post(
        "/api/characters", json={"name": name, "system_prompt": f"You are {name}.", **extra}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _voice(char: dict[str, Any]) -> tuple[str, str, str | None]:
    v = char["active_version"]
    return v["voice_mode"], v["voice_id"], v["voice_ref_sha256"]


def _put_recording(app: Any, seed: int = 1) -> str:
    blobs = app.state.services.blobs
    return blobs.put_bytes(_wav(seed), kind="audio_isolated", mime_type="audio/wav", ext="wav")


# ── The reported failure ────────────────────────────────────────────────


def test_plain_save_with_a_pending_recording_keeps_the_builtin_voice(tmp_path: Path) -> None:
    """The exact save that broke: mode select on custom_voice, a recording riding along."""
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client)
        ref = _put_recording(app)

        resp = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": char["row_version"],
                "name": "Barry",
                "voice_mode": "custom_voice",
                "voice_id": "default",
                "voice_ref_sha256": ref,
                "voice_ref_text": "hello there",
                "change_note": "Workshop save",
            },
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()
        # The recording is kept on file, but the voice stays a speaker the model has.
        assert _voice(saved) == ("custom_voice", "default", ref)
        assert saved["voice_notice"] is None


def test_builtin_mode_with_a_clone_style_id_falls_back_to_default(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, name="Dirk")
        ref = _put_recording(app)
        clone_style_id = f"dirk_{ref[:6]}"

        resp = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": char["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": clone_style_id,
                "voice_ref_sha256": ref,
            },
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()
        assert _voice(saved) == ("custom_voice", "default", ref)
        assert clone_style_id in saved["voice_notice"]
        assert "not one of the built-in speakers" in saved["voice_notice"]


def test_clone_style_id_is_caught_even_when_the_speaker_list_is_unavailable(tmp_path: Path) -> None:
    app = _mock_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, name="Dirk")
        ref = _put_recording(app)

        resp = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": char["row_version"],
                "voice_id": f"{char['slug']}_{ref[:6]}",
                "voice_ref_sha256": ref,
            },
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()
        assert _voice(saved) == ("custom_voice", "default", ref)
        assert "cloned-voice name" in saved["voice_notice"]

        # A plausible speaker name cannot be checked without the list, so it is kept.
        kept = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": saved["row_version"], "voice_id": "serena"},
        ).json()
        assert _voice(kept)[:2] == ("custom_voice", "serena")
        assert kept["voice_notice"] is None


# ── Built-in source ─────────────────────────────────────────────────────


def test_builtin_speaker_is_validated_against_the_models_speakers(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, voice_id="Serena")
        # Stored with the speaker's own spelling.
        assert _voice(char)[:2] == ("custom_voice", "serena")

        bad = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": char["row_version"], "voice_id": "morgan"},
        ).json()
        assert _voice(bad)[:2] == ("custom_voice", "default")
        assert "morgan" in bad["voice_notice"] and "aiden, ryan, serena" in bad["voice_notice"]

        created_bad = _create(client, name="Typo", voice_id="ryann")
        assert _voice(created_bad)[:2] == ("custom_voice", "default")
        assert "ryann" in created_bad["voice_notice"]


def test_builtin_mode_with_this_characters_registered_clone_is_stored_as_cloned(
    tmp_path: Path,
) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, name="Nova")
        cloned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={"row_version": char["row_version"], "voice_name": "nova_v1", "wav_b64": _wav_b64()},
        )
        assert cloned.status_code == 200, cloned.text
        cloned_char = cloned.json()
        mode, clone_id, ref = _voice(cloned_char)
        assert (mode, clone_id) == ("cloned_voice", "nova_v1") and ref
        assert cloned_char["registered_model"] == BASE_MODEL

        # Switch to a built-in voice: the clone name must not come along.
        builtin = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": cloned_char["row_version"], "voice_mode": "custom_voice"},
        ).json()
        assert _voice(builtin) == ("custom_voice", "default", ref)

        # A save that pairs the built-in mode with the clone's name is a clone.
        resp = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": builtin["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": clone_id,
            },
        )
        assert resp.status_code == 200, resp.text
        saved = resp.json()
        assert _voice(saved) == ("cloned_voice", clone_id, ref)
        assert "saved as a cloned voice" in saved["voice_notice"]


# ── Text saves never move the voice ─────────────────────────────────────


def test_saving_text_fields_never_changes_the_voice_source(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        builtin = _create(client, name="Ada", voice_id="aiden")
        after = client.patch(
            f"/api/characters/{builtin['id']}",
            json={"row_version": builtin["row_version"], "tagline": "Systems tutor"},
        ).json()
        assert _voice(after) == _voice(builtin)
        assert after["voice_notice"] is None

        char = _create(client, name="Echo")
        cloned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={"row_version": char["row_version"], "voice_name": "echo_v1", "wav_b64": _wav_b64(2)},
        ).json()
        assert cloned["active_version"]["extras"]["voice_source"] == "recording"
        edited = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": cloned["row_version"],
                "name": "Echo the Second",
                "greeting": "Hello again.",
                "system_prompt": "You are Echo.",
                "speech_speed": 1.1,
            },
        )
        assert edited.status_code == 200, edited.text
        edited_char = edited.json()
        assert _voice(edited_char) == _voice(cloned)
        assert edited_char["voice_notice"] is None
        # Where the voice came from survives into later versions.
        assert edited_char["active_version"]["extras"]["voice_source"] == "recording"


# ── Cloned source ───────────────────────────────────────────────────────


def test_cloned_mode_needs_a_recording_or_a_named_voice(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, name="Ghost")

        no_recording = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": char["row_version"], "voice_mode": "cloned_voice"},
        )
        assert no_recording.status_code == 400
        assert "needs a recording" in no_recording.json()["detail"]

        created = client.post(
            "/api/characters",
            json={"name": "Wisp", "system_prompt": "You are Wisp.", "voice_mode": "cloned_voice"},
        )
        assert created.status_code == 400

        # Nothing was stored by the rejected requests.
        assert _voice(client.get(f"/api/characters/{char['id']}").json()) == _voice(char)
        names = [c["display_name"] for c in client.get("/api/characters").json()["characters"]]
        assert "Wisp" not in names

        missing = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": char["row_version"],
                "voice_mode": "cloned_voice",
                "voice_ref_sha256": "0" * 64,
            },
        )
        assert missing.status_code == 400
        assert "not in the library" in missing.json()["detail"]

        unknown_mode = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": char["row_version"], "voice_mode": "clone_voice"},
        )
        assert unknown_mode.status_code == 400


def test_switching_back_to_a_recording_on_file_restores_its_registered_name(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        char = _create(client, name="Piper")
        cloned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={"row_version": char["row_version"], "voice_name": "piper_v1", "wav_b64": _wav_b64(3)},
        ).json()
        ref = cloned["active_version"]["voice_ref_sha256"]
        builtin = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": cloned["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": "ryan",
            },
        ).json()
        assert _voice(builtin) == ("custom_voice", "ryan", ref)

        back = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": builtin["row_version"], "voice_mode": "cloned_voice"},
        )
        assert back.status_code == 200, back.text
        assert _voice(back.json()) == ("cloned_voice", "piper_v1", ref)

        # A new recording on a cloned character gets its own name: the old name is still
        # registered on the speech server with the old audio.
        new_ref = _put_recording(app, seed=9)
        replaced = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": back.json()["row_version"], "voice_ref_sha256": new_ref},
        ).json()
        mode, name, stored_ref = _voice(replaced)
        assert (mode, stored_ref) == ("cloned_voice", new_ref)
        assert name != "piper_v1" and name.endswith(new_ref[:6])


# ── Restoring an old version ────────────────────────────────────────────


def test_restoring_a_version_with_a_broken_voice_repairs_it(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    repo = app.state.services.repo
    with TestClient(app) as client:
        char = _create(client, name="Dirk")
        ref = _put_recording(app)
        # Write the broken combination straight into storage, as the old save path did.
        broken = repo.patch_character(
            char["id"],
            row_version=char["row_version"],
            updates={
                "voice_mode": "custom_voice",
                "voice_id": f"dirk_{ref[:6]}",
                "voice_ref_sha256": ref,
            },
            change_note="Workshop save",
        )
        broken_version_id = broken["active_version_id"]
        fixed = client.patch(
            f"/api/characters/{char['id']}",
            json={"row_version": broken["row_version"], "tagline": "Repaired by a save"},
        ).json()
        # Any later save heals it and says so.
        assert _voice(fixed) == ("custom_voice", "default", ref)
        assert f"dirk_{ref[:6]}" in fixed["voice_notice"]

        restored = client.post(
            f"/api/characters/{char['id']}/versions/{broken_version_id}/activate",
            json={"row_version": fixed["row_version"]},
        )
        assert restored.status_code == 200, restored.text
        body = restored.json()
        assert _voice(body) == ("custom_voice", "default", ref)
        assert body["voice_notice"]
        assert body["active_version_id"] != broken_version_id

        versions = client.get(f"/api/characters/{char['id']}/versions").json()["versions"]
        assert versions[0]["is_active"] and versions[0]["change_note"].startswith("Voice repaired")


# ── What the Workshop voice picker is told ──────────────────────────────


def test_voice_catalog_lists_speakers_and_explains_missing_sources(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path / "full", with_base=True, with_design=True)
    with TestClient(app) as client:
        cat = client.get("/api/voices").json()
        assert cat["reachable"] is True
        assert cat["default_voice"] == "ryan"
        assert cat["builtin"]["voices"] == SPEAKERS and cat["builtin"]["verified"] is True
        assert cat["builtin"]["model"] == CUSTOM_MODEL
        assert cat["clone"] == {
            "available": True,
            "model": BASE_MODEL,
            "supports_style": True,
            "max_style_chars": 512,
            "reason": "",
        }
        assert cat["design"]["available"] is True and cat["design"]["model"] == DESIGN_MODEL

    bare = _heylook_app(tmp_path / "bare", with_base=False, with_design=False)
    with TestClient(bare) as client:
        cat = client.get("/api/voices").json()
        assert cat["builtin"]["voices"] == SPEAKERS
        assert cat["clone"]["available"] is False and "voice-cloning" in cat["clone"]["reason"]
        assert cat["design"]["available"] is False and "voice-design" in cat["design"]["reason"]

    with TestClient(_mock_app(tmp_path / "mock")) as client:
        cat = client.get("/api/voices").json()
        assert cat["builtin"]["voices"] == [] and cat["builtin"]["verified"] is False
        assert cat["clone"]["available"] is True and cat["design"]["available"] is True


def test_test_voice_refuses_a_speaker_the_model_does_not_have(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    clients = app.state.services.clients
    spoken: list[dict[str, Any]] = []
    real_stream = clients["tts"].synthesize_stream

    def _recording_stream(text: str, **kwargs: Any) -> Any:
        spoken.append({"text": text, **kwargs})
        return real_stream(text, **kwargs)

    clients["tts"].synthesize_stream = _recording_stream
    with TestClient(app) as client:
        char = _create(client, name="Tess")
        ok = client.post(
            f"/api/characters/{char['id']}/audition",
            json={"text": "Hi.", "voice_mode": "custom_voice", "voice_id": "Aiden"},
        )
        assert ok.status_code == 200, ok.text
        assert spoken[-1]["voice"] == "aiden" and spoken[-1]["model"] == CUSTOM_MODEL

        bad = client.post(
            f"/api/characters/{char['id']}/audition",
            json={"text": "Hi.", "voice_mode": "custom_voice", "voice_id": "dirk_ff5aeb"},
        )
        assert bad.status_code == 400
        assert "not one of the built-in speakers" in bad.json()["detail"]
        assert len(spoken) == 1


# ── Designed voices ─────────────────────────────────────────────────────


def test_keeping_a_designed_voice_registers_the_sample_that_was_heard(tmp_path: Path) -> None:
    app = _mock_app(tmp_path)
    clients = app.state.services.clients
    takes: list[bytes] = []

    async def _fresh_take(text: str, **kwargs: Any) -> bytes:
        # Every synthesis is a different voice, as with the real VoiceDesign model.
        takes.append(_wav(seed=20 + len(takes)))
        return takes[-1]

    clients["tts"].synthesize_wav = _fresh_take
    with TestClient(app) as client:
        char = _create(client, name="Mara")
        preview = client.post(
            f"/api/characters/{char['id']}/voice-design",
            json={"instruct": "Calm older woman", "sample_text": "Hello from the sample."},
        )
        assert preview.status_code == 200
        sample_id = preview.headers["X-Voice-Sample-Id"]
        assert sample_id and preview.content == takes[0]

        kept = client.post(
            f"/api/characters/{char['id']}/voice-design",
            json={
                "instruct": "Calm older woman",
                "sample_text": "Hello from the sample.",
                "lock_to_base": True,
                "row_version": char["row_version"],
                "sample_id": sample_id,
            },
        )
        assert kept.status_code == 200, kept.text
        body = kept.json()
        assert body["kept_previewed_sample"] is True
        assert len(takes) == 1, "keeping must not synthesize a second, different voice"
        v = body["active_version"]
        assert v["voice_mode"] == "cloned_voice" and v["extras"]["voice_source"] == "description"
        assert v["extras"]["voice_design_description"] == "Calm older woman"
        assert v["tts_instruct"] != "Calm older woman"
        assert v["voice_ref_text"] == "Hello from the sample."
        assert client.get(f"/api/blobs/{v['voice_ref_sha256']}").content == takes[0]

        # Another character cannot claim this sample; without a held sample a new take is made.
        other = _create(client, name="Odd")
        fresh = client.post(
            f"/api/characters/{other['id']}/voice-design",
            json={
                "instruct": "Calm older woman",
                "lock_to_base": True,
                "row_version": other["row_version"],
                "sample_id": sample_id,
            },
        )
        assert fresh.status_code == 200, fresh.text
        assert fresh.json()["kept_previewed_sample"] is False
        assert len(takes) == 2


# ── The external source cannot borrow another character's clone ─────────────


def test_restoring_a_version_whose_voice_now_belongs_to_someone_else_still_succeeds(
    tmp_path: Path,
) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        other = _create(client, name="Orion")
        # Orion uses an outside voice name while nobody owns it, then moves on.
        ext = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": other["row_version"], "voice_mode": "external", "voice_id": "nova_v1"},
        )
        assert ext.status_code == 200, ext.text
        old_version_id = ext.json()["active_version_id"]
        moved = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": ext.json()["row_version"], "voice_mode": "custom_voice", "voice_id": "default"},
        )
        assert moved.status_code == 200, moved.text

        # Nova then clones a voice under that very name.
        owner = _create(client, name="Nova")
        cloned = client.post(
            f"/api/characters/{owner['id']}/voice",
            json={"row_version": owner["row_version"], "voice_name": "nova_v1", "wav_b64": _wav_b64()},
        )
        assert cloned.status_code == 200, cloned.text

        restored = client.post(
            f"/api/characters/{other['id']}/versions/{old_version_id}/activate",
            json={"row_version": moved.json()["row_version"]},
        )
        # The restore is committed either way, so it must not be reported as a failure.
        assert restored.status_code == 200, restored.text
        body = restored.json()
        assert _voice(body)[:2] == ("custom_voice", "default")
        assert "nova_v1" in body["voice_notice"]
        # The row version handed back is current: the next save goes through.
        again = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": body["row_version"], "tagline": "Still editable"},
        )
        assert again.status_code == 200, again.text


def test_external_mode_cannot_name_another_characters_cloned_voice(tmp_path: Path) -> None:
    app = _heylook_app(tmp_path)
    with TestClient(app) as client:
        owner = _create(client, name="Nova")
        cloned = client.post(
            f"/api/characters/{owner['id']}/voice",
            json={"row_version": owner["row_version"], "voice_name": "nova_v1", "wav_b64": _wav_b64()},
        )
        assert cloned.status_code == 200, cloned.text
        owner_now = cloned.json()

        other = _create(client, name="Orion")
        borrowed = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": other["row_version"], "voice_mode": "external", "voice_id": "nova_v1"},
        )
        assert borrowed.status_code == 409, borrowed.text
        assert _voice(client.get(f"/api/characters/{other['id']}").json())[1] != "nova_v1"

        # A name nobody has cloned is still accepted, and the owner may use its own clone.
        plain = client.patch(
            f"/api/characters/{other['id']}",
            json={"row_version": other["row_version"], "voice_mode": "external", "voice_id": "studio_voice_7"},
        )
        assert plain.status_code == 200, plain.text
        own = client.patch(
            f"/api/characters/{owner['id']}",
            json={"row_version": owner_now["row_version"], "voice_mode": "external", "voice_id": "nova_v1"},
        )
        assert own.status_code == 200, own.text


def test_dual_capable_custom_voice_routes_clones_keeps_builtins_clean_and_exposes_style(
    tmp_path: Path,
) -> None:
    """heylook v2.0.351 CustomVoice handles clones + instruct without Base swaps or leaking clones into built-ins."""
    registered_by_model: list[tuple[str, str]] = []
    custom_registered: list[str] = ["existing_clone"]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "Qwen4-test", "provider": "mlx", "capabilities": ["chat"]},
                        {
                            "id": BASE_MODEL,
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "base",
                                    "supports_ref_audio": True,
                                    "supports_instruct": False,
                                    "voices": [],
                                    "builtin_voices": [],
                                    "registered_voices": [],
                                }
                            },
                        },
                        {
                            "id": CUSTOM_MODEL,
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning", "tts_instruct"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "custom_voice",
                                    "supports_ref_audio": True,
                                    "supports_instruct": True,
                                    "limits": {"max_instruct_chars": 400},
                                    "voices": [*SPEAKERS, *custom_registered],
                                    "builtin_voices": SPEAKERS,
                                    "registered_voices": list(custom_registered),
                                }
                            },
                        },
                    ]
                },
            )
        if path == "/v1/audio/voices" and request.method == "POST":
            body = request.content.decode("latin-1")
            model_m = body.split('name="model"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
            name_m = body.split('name="name"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
            assert name_m.lower() not in {s.lower() for s in SPEAKERS}, "Collided with built-in speaker"
            registered_by_model.append((model_m, name_m))
            custom_registered.append(name_m)
            return httpx.Response(200, json={"ok": True})
        if path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {}})
        return httpx.Response(404)

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_tune_runtime=False, auto_dream_on_close=False),
        heylook=HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model="Qwen4-test",
            preload_on_start=False,
        ),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(backend="heylook_audio", model=CUSTOM_MODEL, voice="ryan"),
        renderer=RendererConfig(backend="mock"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    hl = app.state.services.llm
    assert isinstance(hl, HeylookMessagesClient)
    hl._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )

    with TestClient(app) as client:
        # 1) /api/voices keeps built-in speakers clean (no 'existing_clone') and routes clones to CustomVoice with style enabled
        vc = client.get("/api/voices").json()
        assert vc["builtin"]["model"] == CUSTOM_MODEL
        assert vc["builtin"]["voices"] == SPEAKERS
        assert "existing_clone" not in vc["builtin"]["voices"]
        assert vc["clone"]["available"] is True
        assert vc["clone"]["model"] == CUSTOM_MODEL
        assert vc["clone"]["supports_style"] is True
        assert vc["clone"]["max_style_chars"] == 400

        # 2) /api/models exposes builtin_voices, registered_voices, and supports_voice_cloning
        models_body = client.get("/api/models").json()
        cv_row = next(m for m in models_body["tts_models"] if m["id"] == CUSTOM_MODEL)
        assert cv_row["builtin_voices"] == SPEAKERS
        assert cv_row["registered_voices"] == ["existing_clone"]
        assert cv_row["supports_voice_cloning"] is True
        assert cv_row["supports_instruct"] is True

        # 3) Cloning a voice registers directly on CustomVoice (not Base) and avoids built-in name collision ('ryan')
        char = _create(client, name="Mira")
        cloned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={"row_version": char["row_version"], "voice_name": "ryan", "wav_b64": _wav_b64(7)},
        )
        assert cloned.status_code == 200, cloned.text
        c_body = cloned.json()
        assert c_body["registered_model"] == CUSTOM_MODEL
        assert registered_by_model and registered_by_model[0][0] == CUSTOM_MODEL
        assert registered_by_model[0][1].startswith("ryan_")

        # 4) Saving a custom_voice character with 'existing_clone' rejects it as not a built-in speaker
        bad_builtin = client.patch(
            f"/api/characters/{char['id']}",
            json={
                "row_version": c_body["row_version"],
                "voice_mode": "custom_voice",
                "voice_id": "existing_clone",
            },
        )
        assert bad_builtin.status_code == 200, bad_builtin.text
        assert _voice(bad_builtin.json())[:2] == ("custom_voice", "default")
        assert bad_builtin.json()["voice_notice"]


def test_non_instruct_custom_voice_falls_back_to_base_for_cloning(tmp_path: Path) -> None:
    """0.6B CustomVoice (voice_cloning=True, supports_instruct=False) does not hijack cloning from Base."""
    small_cv = "Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16"
    small_base = "Qwen3-TTS-12Hz-0.6B-Base-bf16"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "Qwen4-test", "provider": "mlx", "capabilities": ["chat"]},
                        {
                            "id": small_cv,
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "custom_voice",
                                    "supports_ref_audio": True,
                                    "supports_instruct": False,
                                    "voices": ["ryan"],
                                    "builtin_voices": ["ryan"],
                                    "registered_voices": [],
                                }
                            },
                        },
                        {
                            "id": small_base,
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "base",
                                    "supports_ref_audio": True,
                                    "supports_instruct": False,
                                    "voices": [],
                                    "builtin_voices": [],
                                    "registered_voices": [],
                                }
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {}})
        return httpx.Response(404)

    cfg = AppConfig(
        orchestrator=OrchestratorConfig(auto_tune_runtime=False, auto_dream_on_close=False),
        heylook=HeylookConfig(
            backend="heylook_messages",
            base_url="http://heylook.test",
            model="Qwen4-test",
            preload_on_start=False,
        ),
        stt=STTConfig(backend="mock"),
        tts=TTSConfig(backend="heylook_audio", model=small_cv, voice="ryan"),
        renderer=RendererConfig(backend="mock"),
    )
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    hl = app.state.services.llm
    assert isinstance(hl, HeylookMessagesClient)
    hl._client = httpx.AsyncClient(
        base_url="http://heylook.test", transport=httpx.MockTransport(handler)
    )

    with TestClient(app) as client:
        vc = client.get("/api/voices").json()
        assert vc["clone"]["model"] == small_base
        assert vc["clone"]["supports_style"] is False


def test_prefer_base_for_clones_routes_clones_to_base_icl_and_keeps_builtins_on_custom_voice(
    tmp_path: Path,
) -> None:
    """With `[tts] prefer_base_for_clones = true`, cloned voices route to Base (full ICL) while built-ins stay on CustomVoice."""
    registered_by_model: list[tuple[str, str, str]] = []
    base_registered: list[str] = []

    def _build_app(sub: str, *, with_base: bool = True) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/v1/models":
                rows: list[dict[str, Any]] = [
                    {"id": "Qwen4-test", "provider": "mlx", "capabilities": ["chat"]},
                    {
                        "id": CUSTOM_MODEL,
                        "provider": "mlx",
                        "capabilities": ["tts", "tts_streaming", "voice_cloning", "tts_instruct", "tts_prosody"],
                        "engine": {
                            "audio": {
                                "kind": "tts",
                                "tts_model_type": "custom_voice",
                                "supports_ref_audio": True,
                                "supports_instruct": True,
                                "supports_prosody": True,
                                "prosody_axes": ["warm", "amused", "energetic"],
                                "voices": list(SPEAKERS),
                                "builtin_voices": list(SPEAKERS),
                                "registered_voices": [],
                            }
                        },
                    },
                ]
                if with_base:
                    rows.append(
                        {
                            "id": BASE_MODEL,
                            "provider": "mlx",
                            "capabilities": ["tts", "tts_streaming", "voice_cloning"],
                            "engine": {
                                "audio": {
                                    "kind": "tts",
                                    "tts_model_type": "base",
                                    "supports_ref_audio": True,
                                    "supports_instruct": False,
                                    "supports_prosody": False,
                                    "voices": list(base_registered),
                                    "builtin_voices": [],
                                    "registered_voices": list(base_registered),
                                }
                            },
                        }
                    )
                return httpx.Response(200, json={"data": rows})
            if path == "/v1/audio/voices" and request.method == "POST":
                body = request.content.decode("latin-1")
                model_m = body.split('name="model"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
                name_m = body.split('name="name"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
                ref_text_m = (
                    body.split('name="ref_text"\r\n\r\n', 1)[1].split("\r\n", 1)[0]
                    if 'name="ref_text"' in body
                    else ""
                )
                registered_by_model.append((model_m, name_m, ref_text_m))
                if model_m == BASE_MODEL and name_m not in base_registered:
                    base_registered.append(name_m)
                return httpx.Response(200, json={"ok": True})
            if path == "/v1/system/metrics":
                return httpx.Response(200, json={"models": {}})
            return httpx.Response(404)

        cfg = AppConfig(
            orchestrator=OrchestratorConfig(auto_tune_runtime=False, auto_dream_on_close=False),
            heylook=HeylookConfig(
                backend="heylook_messages",
                base_url="http://heylook.test",
                model="Qwen4-test",
                preload_on_start=False,
            ),
            stt=STTConfig(backend="mock"),
            tts=TTSConfig(
                backend="heylook_audio",
                model=CUSTOM_MODEL,
                voice="ryan",
                prefer_base_for_clones=True,
            ),
            renderer=RendererConfig(backend="mock"),
        )
        app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / sub)
        hl = app.state.services.llm
        assert isinstance(hl, HeylookMessagesClient)
        hl._client = httpx.AsyncClient(
            base_url="http://heylook.test", transport=httpx.MockTransport(handler)
        )
        return app

    app = _build_app("with_base", with_base=True)
    spoken: list[dict[str, Any]] = []
    mock_tts = MockTTSClient()

    async def _recording_stream(text: str, **kwargs: Any):
        spoken.append({"text": text, **kwargs})
        async for ch in mock_tts.synthesize_stream(text, **kwargs):
            yield ch

    app.state.services.clients["tts"].synthesize_stream = _recording_stream

    with TestClient(app) as client:
        vc = client.get("/api/voices").json()
        assert vc["builtin"]["model"] == CUSTOM_MODEL
        assert vc["builtin"]["supports_style"] is True
        assert vc["clone"]["available"] is True
        assert vc["clone"]["model"] == BASE_MODEL
        assert vc["clone"]["supports_style"] is False

        char = _create(client, name="CloneBase")
        cloned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={
                "row_version": char["row_version"],
                "voice_name": "clonebase_icl",
                "wav_b64": _wav_b64(3),
                "ref_text": "Clean reference line for ICL.",
            },
        )
        assert cloned.status_code == 200, cloned.text
        c_body = cloned.json()
        assert c_body["registered_model"] == BASE_MODEL
        assert c_body["voice_notice"] is None
        assert registered_by_model == [(BASE_MODEL, "clonebase_icl", "Clean reference line for ICL.")]

        # Audition routes to Base and gates off instruct & prosody automatically.
        aud = client.post(
            f"/api/characters/{char['id']}/audition",
            json={
                "text": "Testing Base ICL.",
                "tts_instruct": "Should be gated off on Base",
                "tts_prosody": {"warm": 0.6},
            },
        )
        assert aud.status_code == 200, aud.text
        assert spoken[-1]["model"] == BASE_MODEL
        assert spoken[-1]["voice"] == "clonebase_icl"
        assert spoken[-1]["instruct"] == ""
        assert "prosody" not in spoken[-1]

    # Graceful fallback when prefer_base_for_clones=True but only CustomVoice is installed.
    fallback_app = _build_app("no_base", with_base=False)
    with TestClient(fallback_app) as client:
        vc_fb = client.get("/api/voices").json()
        assert vc_fb["clone"]["available"] is True
        assert vc_fb["clone"]["model"] == CUSTOM_MODEL
        assert vc_fb["clone"]["supports_style"] is True


def test_register_character_voice_warns_and_resets_inherited_delivery_overrides(
    tmp_path: Path,
) -> None:
    """Cloning onto a character with pitch/speed/FX/style warns by default and can reset cleanly."""
    app = _mock_app(tmp_path)
    with TestClient(app) as client:
        created = client.post(
            "/api/characters",
            json={
                "name": "Clueless",
                "system_prompt": "You are Clueless.",
                "speech_speed": 1.15,
                "speech_pitch_semitones": 2.0,
                "voice_fx_preset": "warm",
                "tts_instruct": "Rapid enthusiastic theatrical energy.",
                "tts_overrides": {"seed": 77},
                "dumb_mode": True,
            },
        )
        assert created.status_code == 200, created.text
        char = created.json()

        # 1) Default register_character_voice warns about every active disguise/override.
        warned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={
                "row_version": char["row_version"],
                "wav_b64": _wav_b64(4),
                "ref_text": "Clean test recording.",
                "register_on_heylook": False,
            },
        )
        assert warned.status_code == 200, warned.text
        w_body = warned.json()
        notice = w_body["voice_notice"] or ""
        assert "pitch +2.0 st" in notice
        assert "speed 1.15x" in notice
        assert "warm effect" in notice
        assert "speaking style" in notice
        assert "Dumb AI mode" in notice
        assert "preserving voice identity" in notice

        # 2) Explicit reset_delivery_overrides=True resets DSP/style/prosody while preserving sampling overrides.
        cleaned = client.post(
            f"/api/characters/{char['id']}/voice",
            json={
                "row_version": w_body["row_version"],
                "wav_b64": _wav_b64(5),
                "ref_text": "Clean test recording two.",
                "register_on_heylook": False,
                "reset_delivery_overrides": True,
            },
        )
        assert cleaned.status_code == 200, cleaned.text
        cl_body = cleaned.json()
        av = cl_body["active_version"]
        assert av["speech_speed"] == 1.0
        assert av["speech_pitch_semitones"] == 0.0
        assert av["voice_fx_preset"] == "none"
        assert av["tts_instruct"] == ""
        qtts = (av.get("engine_overrides") or {}).get("qwen3_tts") or {}
        assert qtts.get("seed") == 77
        # Only an informational Dumb AI cadence note remains (not flagged as disguising the clone).
        clean_notice = cl_body["voice_notice"] or ""
        assert "Dumb AI mode is on" in clean_notice
        assert "preserving your voice identity" in clean_notice
        assert "disguise" not in clean_notice
        assert "pitch" not in clean_notice

        # 3) Neutral character gets voice_notice = None.
        neutral = _create(client, name="NeutralClone")
        ok = client.post(
            f"/api/characters/{neutral['id']}/voice",
            json={
                "row_version": neutral["row_version"],
                "wav_b64": _wav_b64(6),
                "register_on_heylook": False,
            },
        )
        assert ok.status_code == 200, ok.text
        assert ok.json()["voice_notice"] is None

