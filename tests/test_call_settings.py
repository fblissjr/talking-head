"""Layered call settings (orchestrator/call_settings.py) and the dumb-mode voice layer."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.call_settings import (
    CallModes,
    CallOverrides,
    ResolvedSettings,
    resolve_call_settings,
)
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import DUMB_VOICE_INSTRUCT, DUMB_VOICE_PROSODY
from talking_head.protocol import DEFAULT_PERSONAS, Persona
from talking_head.renderer.mock_backend import MockAvatarBackend

# Two TTS models: "full" has every prosody axis, "narrow" only `warm`.
_AXES = ["warm", "whisper", "energetic", "urgent", "amused", "tender", "sigh", "stern"]


def _prosody_policy(model: str | None) -> tuple[bool, list[str], float, float, int]:
    if model == "no-prosody":
        return False, [], -2.0, 2.0, 16
    return True, (["warm"] if model == "narrow" else list(_AXES)), -2.0, 2.0, 16


def _steering_policy(_model: str | None) -> tuple[bool, list[str], float, float]:
    return True, ["formal", "playful"], -2.0, 2.0


def _persona(**updates: Any) -> Persona:
    return DEFAULT_PERSONAS["dirk"].model_copy(update=updates, deep=True)


def _resolve(
    persona: Persona,
    *,
    overrides: CallOverrides | None = None,
    modes: CallModes | None = None,
    tts_model: str | None = "full",
    voice: str = "ryan",
) -> ResolvedSettings:
    return resolve_call_settings(
        persona=persona,
        tts_model=tts_model,
        voice=voice,
        overrides=overrides if overrides is not None else CallOverrides(),
        modes=modes or CallModes(),
        llm_model="llm",
        prosody_policy=_prosody_policy,
        steering_policy=_steering_policy,
        strict_caps=True,
        default_tts_model="config-tts",
        default_temperature=0.8,
        default_dynamic_emotion=False,
    )


def test_without_tweaks_the_character_saved_settings_apply() -> None:
    res = _resolve(_persona(llm_temperature=3.5, tts_prosody={"warm": 0.4}, dynamic_emotion_instruct=None))
    assert res.temperature == 2.0, "a saved temperature is clamped to the allowed range"
    assert res.temperature_from_caller is False
    assert res.tts_prosody == {"warm": 0.4}
    assert res.dynamic_emotion_instruct is False, "falls back to the config default"
    assert res.voice == "ryan" and res.persona.voice == "ryan"


def test_caller_tweaks_win_and_a_guest_ignores_them() -> None:
    ov = CallOverrides()
    ov.set("system_prompt", "Tweaked")
    ov.set("tts_voice", "vivian")
    ov.set("temperature", 0.3)
    res = _resolve(_persona(), overrides=ov)
    assert res.persona.system_prompt == "Tweaked"
    assert res.voice == "vivian" and res.persona.voice == "vivian"
    assert res.temperature == 0.3 and res.temperature_from_caller is True

    guest = resolve_call_settings(
        persona=_persona(),
        tts_model="full",
        voice="ryan",
        overrides=None,
        modes=CallModes(),
        llm_model="llm",
        prosody_policy=_prosody_policy,
        steering_policy=_steering_policy,
        strict_caps=True,
        default_tts_model=None,
        default_temperature=0.8,
        default_dynamic_emotion=False,
    )
    assert guest.voice == "ryan" and guest.persona.system_prompt != "Tweaked"


def test_temperature_set_to_server_default_is_not_a_caller_number() -> None:
    ov = CallOverrides()
    ov.set("temperature", None)
    res = _resolve(_persona(llm_temperature=0.4), overrides=ov)
    assert res.temperature is None
    assert res.temperature_from_caller is False


def test_clearing_a_voice_override_returns_the_characters_checked_voice() -> None:
    ov = CallOverrides()
    ov.set("tts_voice", "vivian")
    ov.unset("tts_voice")
    assert _resolve(_persona(), overrides=ov, voice="ryan").voice == "ryan"


def test_dumb_mode_is_call_wide_and_off_beats_a_saved_on() -> None:
    saved_dumb = _persona(dumb_mode=True)
    assert _resolve(saved_dumb).dumb_mode is True, "unset follows the character"
    assert _resolve(saved_dumb, modes=CallModes(dumb_mode=False)).dumb_mode is False
    assert _resolve(_persona(), modes=CallModes(dumb_mode=True)).dumb_mode is True
    # A guest without the caller's tweaks still gets the call-wide mode.
    guest = resolve_call_settings(
        persona=_persona(),
        tts_model="full",
        voice="ryan",
        overrides=None,
        modes=CallModes(dumb_mode=True),
        llm_model="llm",
        prosody_policy=_prosody_policy,
        steering_policy=_steering_policy,
        strict_caps=True,
        default_tts_model=None,
        default_temperature=0.8,
        default_dynamic_emotion=False,
    )
    assert guest.dumb_mode is True


def test_prosody_is_rechecked_against_the_tts_model_that_will_speak() -> None:
    ov = CallOverrides()
    ov.set("tts_prosody", {"warm": 0.3, "amused": 0.6})
    assert _resolve(_persona(), overrides=ov).tts_prosody == {"warm": 0.3, "amused": 0.6}
    ov.set("tts_model", "narrow")
    assert _resolve(_persona(), overrides=ov).tts_prosody == {"warm": 0.3}
    ov.set("tts_model", "no-prosody")
    assert _resolve(_persona(), overrides=ov).tts_prosody == {}


def test_tts_model_falls_back_to_the_configured_one() -> None:
    assert _resolve(_persona(), tts_model=None).tts_model == "config-tts"


def _manager(*, prosody: bool, instruct: bool) -> TurnManager:
    async def _noop(_ev: dict[str, Any]) -> None:
        return None

    return TurnManager(
        llm=object(),  # type: ignore[arg-type]
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=InProcessRendererClient(MockAvatarBackend()),
        emit=_noop,
        persona=_persona(tts_instruct="Thick Russian accent."),
        tts_model="tts",
        tts_prosody_policy=lambda _m: (prosody, list(_AXES) if prosody else [], -2.0, 2.0, 16),
        tts_instruct_policy=lambda _m: (instruct, 512),
    )


def test_dumb_voice_uses_prosody_and_blanks_the_style_text() -> None:
    mgr = _manager(prosody=True, instruct=True)
    assert mgr.effective_tts_instruct() == "Thick Russian accent."
    mgr.dumb_mode = True
    prosody = mgr.effective_tts_prosody()
    for axis, weight in DUMB_VOICE_PROSODY.items():
        assert prosody[axis] == weight
    assert mgr.effective_tts_instruct() == "", "stacked style text would cap the dumb prosody"
    mgr.tts_prosody = {"amused": 0.2}
    assert mgr.effective_tts_prosody()["amused"] == DUMB_VOICE_PROSODY["amused"] + 0.2


def test_dumb_voice_falls_back_to_style_text_without_prosody() -> None:
    mgr = _manager(prosody=False, instruct=True)
    mgr.dumb_mode = True
    assert mgr.effective_tts_prosody() == {}
    assert mgr.effective_tts_instruct() == f"Thick Russian accent. {DUMB_VOICE_INSTRUCT}"


def test_dumb_mode_keeps_a_temperature_the_caller_chose() -> None:
    calls: list[dict[str, Any]] = []

    class _SpyLLM:
        async def stream_turn(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            from talking_head.clients.heylook import LLMStreamEvent

            yield LLMStreamEvent(kind="text", text="Okay!")
            yield LLMStreamEvent(kind="usage", usage={})

        async def abort_request(self, _req_id: str) -> None:
            return None

    async def _run(from_caller: bool) -> float:
        calls.clear()
        renderer = InProcessRendererClient(MockAvatarBackend())
        await renderer.connect(lambda _ev: asyncio.sleep(0))
        mgr = TurnManager(
            llm=_SpyLLM(),  # type: ignore[arg-type]
            stt=MockSTTClient(),
            tts=MockTTSClient(),
            renderer=renderer,
            emit=lambda _ev: asyncio.sleep(0),
            temperature=0.3,
            dumb_mode=True,
        )
        mgr.temperature_from_caller = from_caller
        await mgr.start_text_turn("Hi")
        await mgr.wait_active_turn()
        await renderer.aclose()
        return float(calls[0]["temperature"])

    assert asyncio.run(_run(from_caller=False)) >= 1.05, "a config or saved temperature gets the floor"
    assert asyncio.run(_run(from_caller=True)) == 0.3


def _the_manager(app: Any) -> Any:
    for route in app.routes:
        for cell in getattr(getattr(route, "endpoint", None), "__closure__", None) or ():
            obj = cell.cell_contents
            if isinstance(obj, dict) and obj and all(isinstance(v, dict) and "manager" in v for v in obj.values()):
                return next(iter(obj.values()))["manager"]
    raise AssertionError("no open call")


def _drain_until(ws: Any, kind: str) -> dict[str, Any]:
    for _ in range(200):
        ev = ws.receive_json()
        if ev.get("type") == kind:
            return ev
    raise AssertionError(f"no {kind} event")


def test_turning_dumb_mode_off_survives_a_reload_of_a_character_saved_dumb(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:

        def _save(**fields: Any) -> None:
            cur = next(c for c in client.get("/api/characters").json()["characters"] if c["id"] == "dirk")
            res = client.patch("/api/characters/dirk", json={"row_version": cur["row_version"], **fields})
            assert res.status_code == 200, res.text

        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            _save(dumb_mode=True)
            assert manager.dumb_mode is True
            ws.send_json({"type": "set_config", "dumb_mode": False})
            _drain_until(ws, "config_updated")
            assert manager.dumb_mode is False
            _save(tagline="An unrelated edit")
            assert manager.persona.tagline == "An unrelated edit", "the save reached the call"
            assert manager.dumb_mode is False


def test_clearing_a_voice_override_mid_call_returns_the_characters_voice(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            own_voice = manager.effective_voice()
            ws.send_json({"type": "set_config", "tts_voice": "some-other-voice"})
            _drain_until(ws, "config_updated")
            assert manager.effective_voice() == "some-other-voice"
            # A reload of the same character in between (here a Workshop save) used to copy
            # the override into the persona, so clearing the override fell back to it.
            cur = next(c for c in client.get("/api/characters").json()["characters"] if c["id"] == "dirk")
            saved = client.patch("/api/characters/dirk", json={"row_version": cur["row_version"], "tagline": "Saved"})
            assert saved.status_code == 200, saved.text
            assert manager.effective_voice() == "some-other-voice"
            ws.send_json({"type": "set_config", "tts_voice": ""})
            _drain_until(ws, "config_updated")
            assert manager.effective_voice() == own_voice
            assert manager.persona.voice == own_voice


def test_a_reset_value_is_kept_but_is_not_a_chosen_temperature() -> None:
    ov = CallOverrides()
    ov.set("temperature", 0.9, chosen=False)
    res = _resolve(_persona(llm_temperature=0.4), overrides=ov)
    assert res.temperature == 0.9 and res.temperature_from_caller is False
    ov.set("temperature", 0.3)
    assert _resolve(_persona(), overrides=ov).temperature_from_caller is True


def test_dumb_voice_never_rewrites_the_style_text_on_a_prosody_model() -> None:
    mgr = _manager(prosody=True, instruct=True)
    mgr.dumb_mode = True
    # Sliders that cancel the dumb nudge leave no prosody; the style text stays the
    # character's own instead of gaining the dumb cue.
    mgr.tts_prosody = {axis: -weight for axis, weight in DUMB_VOICE_PROSODY.items()}
    assert mgr.effective_tts_prosody() == {}
    assert mgr.effective_tts_instruct() == "Thick Russian accent."


def _open_call(tmp_path: Path) -> Any:
    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.auto_dream_on_close = False
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def test_reset_to_config_keeps_the_dumb_temperature_floor(tmp_path: Path) -> None:
    app = _open_call(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            ws.send_json({"type": "set_config", "temperature": 0.3})
            _drain_until(ws, "config_updated")
            assert manager.temperature_from_caller is True
            ws.send_json({"type": "set_config", "reset_samplers": "config"})
            _drain_until(ws, "config_updated")
            assert manager.temperature_from_caller is False


def test_a_tweak_sent_with_a_switch_counts_as_the_callers_choice(tmp_path: Path) -> None:
    app = _open_call(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            ws.send_json({"type": "set_config", "character_id": "teacher", "temperature": 0.3})
            _drain_until(ws, "config_updated")
            assert manager.persona.id == "teacher"
            assert manager.temperature == 0.3
            assert manager.temperature_from_caller is True


def test_an_invalid_value_records_no_override(tmp_path: Path) -> None:
    app = _open_call(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            # A saved temperature, so the value left on the manager is a real number that a
            # wrongly recorded override would turn into the caller's choice.
            cur = next(c for c in client.get("/api/characters").json()["characters"] if c["id"] == "dirk")
            saved = client.patch(
                "/api/characters/dirk", json={"row_version": cur["row_version"], "llm_temperature": 0.4}
            )
            assert saved.status_code == 200, saved.text
            assert manager.temperature == 0.4 and manager.temperature_from_caller is False
            ws.send_json({"type": "set_config", "temperature": "warm please"})
            _drain_until(ws, "error")
            _drain_until(ws, "config_updated")
            assert manager.temperature_from_caller is False


def test_prompt_changes_before_the_first_turn_restart_the_prewarm(tmp_path: Path) -> None:
    app = _open_call(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session") as ws:
            ws.receive_json()
            manager = _the_manager(app)
            scheduled: list[int] = []
            manager.schedule_system_prewarm = lambda: scheduled.append(1)
            ws.send_json({"type": "set_config", "dumb_mode": True})
            _drain_until(ws, "config_updated")
            assert len(scheduled) == 1, "dumb mode changes the system prompt"
            ws.send_json({"type": "set_config", "tts_voice": "some-other-voice"})
            _drain_until(ws, "config_updated")
            assert len(scheduled) == 1, "a voice change does not touch the system prompt"


def test_voice_only_changes_keep_the_prewarm_and_prompt_changes_cancel_it() -> None:
    mgr = _manager(prosody=True, instruct=True)
    cancelled: list[int] = []
    mgr.cancel_system_prewarm = lambda: cancelled.append(1)
    for update in (
        {"voice": "vivian"},
        {"tts_instruct": "Softly."},
        {"speech_speed": 1.2},
        {"voice_fx_preset": "radio"},
    ):
        mgr.set_persona(mgr.persona.model_copy(update=update))
    assert cancelled == [], "the prewarm's signature has no voice in it"
    mgr.set_persona(mgr.persona.model_copy(update={"system_prompt": "Someone else."}))
    assert cancelled == [1]
