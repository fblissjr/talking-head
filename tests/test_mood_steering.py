"""Tests for Feature #2: dynamic per-reply vocal mood steering & SQLite vocal_cues persistence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi.testclient import TestClient

from talking_head.clients.heylook import LLMStreamEvent
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import AppConfig
from talking_head.db import BlobStore, Database, Repository
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.prompts import (
    MOOD_INSTRUCT_MAP,
    PROACTIVE_PASS_TOKEN,
    VOICE_CALL_RULES,
    MoodPrefixParser,
    build_system_prompt,
    compose_tts_instruct,
)
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend


class _DeltaLLM:
    """Streams an explicit sequence of raw text deltas."""

    def __init__(self, deltas: list[str], *, delay_s: float = 0.0) -> None:
        self.deltas = deltas
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.aborted: list[str] = []

    async def list_models(self) -> list[str]:
        return ["delta-llm"]

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append(
            {**kwargs, "messages": [dict(m) for m in kwargs.get("messages", [])]}
        )
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        for d in self.deltas:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield LLMStreamEvent(kind="text", text=d)
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> None:
        self.aborted.append(request_id)


class _SpyTTS(MockTTSClient):
    """Records `(text, instruct)` for every synthesized clause."""

    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.calls: list[tuple[str, str | None]] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.calls.append((text, kwargs.get("instruct")))
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


async def _make_mgr(
    llm: Any,
    *,
    tts: Any = None,
    persona: Any = None,
    dynamic_emotion_instruct: bool = True,
    tts_instruct_policy: Any = None,
    on_turn_finished: Any = None,
) -> tuple[TurnManager, InProcessRendererClient, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=25))
    mgr = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=tts or _SpyTTS(),
        renderer=renderer,
        emit=emit,
        persona=persona or DEFAULT_PERSONAS["dirk"].model_copy(deep=True),
        dynamic_emotion_instruct=dynamic_emotion_instruct,
        tts_instruct_policy=tts_instruct_policy,
        on_turn_finished=on_turn_finished,
    )
    await renderer.connect(mgr.on_renderer_frame)
    return mgr, renderer, events


def test_mood_prefix_parser_cases() -> None:
    # 1. Single-token valid mood
    p1 = MoodPrefixParser()
    out1 = p1.push("[laughing] Ha, no way!")
    assert p1.resolved is True
    assert p1.tag_present is True
    assert p1.mood == "laughing"
    assert out1 == "Ha, no way!"

    # 2. Split delta-by-delta across brackets and leading space after tag
    p2 = MoodPrefixParser()
    chunks = ["  [", "la", "ugh", "ing", "]", "  Wait, ", "really?"]
    collected = "".join(p2.push(c) for c in chunks)
    assert p2.resolved is True
    assert p2.mood == "laughing"
    assert p2.raw_tag == "laughing"
    assert collected == "Wait, really?"

    # 3. Missing tag: resolves immediately on first token (zero stall)
    p3 = MoodPrefixParser()
    assert p3.push("Hello") == "Hello"
    assert p3.resolved is True
    assert p3.tag_present is False
    assert p3.mood == "neutral"

    # 4. Unknown single-word bracket tag (uppercase): stripped cleanly, falls back to neutral
    p4 = MoodPrefixParser()
    assert p4.push("[CHEEKY]") == ""
    assert p4.resolved is True
    assert p4.tag_present is True
    assert p4.raw_tag == "cheeky"
    assert p4.mood == "neutral"
    assert p4.push(" Still talking.") == "Still talking."

    # 5. Malformed / unclosed bracket (>24 chars or newline) never stalls
    p5 = MoodPrefixParser(max_prefix_chars=24)
    assert p5.push("[this bracket never closes") == "[this bracket never closes"
    assert p5.resolved is True
    assert p5.tag_present is False
    assert p5.mood == "neutral"

    p6 = MoodPrefixParser()
    assert p6.push("[oops\n") == "[oops\n"
    assert p6.resolved is True
    assert p6.mood == "neutral"

    # 6. Stream ends with tiny unresolved prefix
    p7 = MoodPrefixParser()
    assert p7.push("[") == ""
    assert p7.flush() == "["
    assert p7.resolved is True


def test_build_system_prompt_and_compose_tts_instruct() -> None:
    default_sys = build_system_prompt("You are Dirk.")
    assert VOICE_CALL_RULES in default_sys
    assert "[laughing]" not in default_sys

    mood_sys = build_system_prompt("You are Dirk.", expressive_voice=True)
    assert "Start every reply with one mood tag in square brackets" in mood_sys
    assert "[laughing]" in mood_sys
    assert "no other brackets" in mood_sys
    # No contradictory standalone plain-words-without-brackets rule
    assert mood_sys.count("the synthesiser would read them out or stumble") == 1

    base = "Speak in a warm, friendly tone."
    assert compose_tts_instruct(base, "neutral") == base
    assert compose_tts_instruct(base, "unknown") == base
    composed = compose_tts_instruct(base, "whisper")
    assert composed.startswith("Speak in a warm, friendly tone. Deliver this line ")
    assert MOOD_INSTRUCT_MAP["whisper"] in composed

    blank_composed = compose_tts_instruct("", "excited")
    assert blank_composed == f"Deliver this line {MOOD_INSTRUCT_MAP['excited']}."

    clipped = compose_tts_instruct(base, "laughing", max_chars=24)
    assert len(clipped) == 24


def test_default_off_keeps_base_instruct_and_plain_prompt() -> None:
    async def _run() -> None:
        llm = _DeltaLLM(["Hello there, friend."])
        tts = _SpyTTS()
        mgr, renderer, events = await _make_mgr(
            llm, tts=tts, dynamic_emotion_instruct=False
        )
        try:
            await mgr.start_text_turn("Hi Dirk")
            await mgr.wait_active_turn()
        finally:
            await renderer.aclose()

        assert VOICE_CALL_RULES in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Hello there, friend.", DEFAULT_PERSONAS["dirk"].tts_instruct)]
        assert not any(ev["type"] == "vocal_cue" for ev in events)
        assert mgr.history[-1]["content"] == "Hello there, friend."

    asyncio.run(_run())


def test_mood_steering_multi_clause_db_and_history_continuity(tmp_path: Path) -> None:
    db = Database(tmp_path / "th.db")
    db.migrate()
    blobs = BlobStore(tmp_path, db)
    repo = Repository(db, blobs)
    repo.seed_defaults()
    char = repo.get_character("dirk")
    assert char is not None
    sess_id = "sess-mood-1"
    repo.create_session(
        session_id=sess_id,
        profile_id="family",
        character_id=char["id"],
        character_version_id=char["active_version_id"],
    )

    async def _persist(record: dict[str, Any]) -> None:
        repo.record_turn(
            turn_id=record["turn_id"],
            session_id=sess_id,
            seq_num=record["seq_num"],
            character_version_id=char["active_version_id"],
            trigger_kind=record["trigger_kind"],
            user_text=record["user_text"],
            assistant_text=record["assistant_text"],
            thinking_text=record["thinking_text"],
            status=record["status"],
            abort_reason=record["abort_reason"],
            metrics=record["metrics"],
            vocal_cues=record.get("vocal_cues"),
        )

    async def _run() -> None:
        llm = _DeltaLLM(
            ["[", "laugh", "ing]", " No way! ", "Wait, you actually ", "built a rocket?"]
        )
        tts = _SpyTTS()
        mgr, renderer, events = await _make_mgr(
            llm,
            tts=tts,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
            on_turn_finished=_persist,
        )
        try:
            await mgr.start_text_turn("I built a backyard rocket")
            await mgr.wait_active_turn()
        finally:
            await renderer.aclose()

        expected_instruct = compose_tts_instruct(DEFAULT_PERSONAS["dirk"].tts_instruct, "laughing")
        assert len(tts.calls) >= 2
        assert all(instruct == expected_instruct for _, instruct in tts.calls)
        assert all("[laughing]" not in text for text, _ in tts.calls)

        llm_texts = "".join(ev["delta"] for ev in events if ev["type"] == "llm_text")
        assert llm_texts == "No way! Wait, you actually built a rocket?"
        cues = [ev for ev in events if ev["type"] == "caption_cue"]
        assert cues and all("[laughing]" not in c["text"] for c in cues)

        vocal_evs = [ev for ev in events if ev["type"] == "vocal_cue"]
        assert len(vocal_evs) == 1
        assert vocal_evs[0]["mood"] == "laughing"
        assert vocal_evs[0]["steered"] is True
        assert vocal_evs[0]["instruct"] == expected_instruct

        complete_evs = [ev for ev in events if ev["type"] == "turn_complete"]
        assert complete_evs[0]["mood"] == "laughing"
        assert "[laughing]" not in complete_evs[0]["reply"]

        # Multi-turn history keeps [mood] prefix so prompt pattern stays steady
        assert mgr.history[-1]["content"].startswith("[laughing] No way!")

    asyncio.run(_run())

    rows = repo.list_recent_turns(session_id=sess_id)
    assert len(rows) == 1
    assert rows[0]["assistant_text"] == "No way! Wait, you actually built a rocket?"
    cues_row = json.loads(rows[0]["vocal_cues_json"])
    assert cues_row["mood"] == "laughing"
    assert cues_row["steered"] is True
    db.close()


def test_mood_tag_survives_mid_turn_abort_and_post_finish_tail_rewrite() -> None:
    async def _run_tail_rewrite() -> None:
        llm = _DeltaLLM(["[excited] First sentence here. Second sentence follows."])
        mgr, renderer, _events = await _make_mgr(
            llm,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            await mgr.start_text_turn("Tell me two things")
            await mgr.wait_active_turn()
            assert mgr.history[-1]["content"].startswith("[excited] First sentence here.")
            mgr._turn_cues = [(0.0, "First sentence here."), (1800.0, "Second sentence follows.")]
            mgr._rewrite_interrupted_tail(["First sentence here."])
            assert mgr.history[-1]["content"] == "[excited] First sentence here—"
        finally:
            await renderer.aclose()

    asyncio.run(_run_tail_rewrite())

    async def _run_mid_turn_abort() -> None:
        llm = _DeltaLLM(
            ["[whisper] Secret one. ", "Secret two that keeps going. ", "Secret three forever."],
            delay_s=0.12,
        )
        mgr, renderer, _events = await _make_mgr(
            llm,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            await mgr.start_text_turn("Tell me a secret")
            await asyncio.sleep(0.18)
            mgr._turn_audio_start_s = 1.0  # ensure _heard_clauses treats clause 0 as already heard
            if not mgr._turn_cues:
                mgr._turn_cues.append((0.0, "Secret one."))
            await mgr.abort_active_turn(reason="vad_barge_in")
            assert mgr.history[-1]["role"] == "assistant"
            assert mgr.history[-1]["content"].startswith("[whisper] Secret one—")
        finally:
            await renderer.aclose()

    asyncio.run(_run_mid_turn_abort())


def test_proactive_pass_precedes_mood_and_non_pass_uses_mood() -> None:
    async def _run() -> None:
        llm_pass = _DeltaLLM([f"{PROACTIVE_PASS_TOKEN} quiet"])
        mgr1, ren1, ev1 = await _make_mgr(
            llm_pass,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        mgr1.vision_enabled = True
        mgr1.vision_mode = "proactive"
        mgr1.update_webcam_frame("ZmFrZQ==")
        try:
            await mgr1.start_proactive_vision_turn(reason="motion")
            await mgr1.wait_active_turn()
        finally:
            await ren1.aclose()
        assert any(e["type"] == "vision_passed" for e in ev1)
        assert not any(e["type"] == "vocal_cue" for e in ev1)

        llm_speak = _DeltaLLM(["[curious] Oh, is that a telescope?"])
        tts2 = _SpyTTS()
        mgr2, ren2, ev2 = await _make_mgr(
            llm_speak,
            tts=tts2,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        mgr2.vision_enabled = True
        mgr2.vision_mode = "proactive"
        mgr2.update_webcam_frame("ZmFrZQ==")
        try:
            await mgr2.start_proactive_vision_turn(reason="object")
            await mgr2.wait_active_turn()
        finally:
            await ren2.aclose()
        assert tts2.calls[0][0] == "Oh, is that a telescope?"
        assert MOOD_INSTRUCT_MAP["curious"] in (tts2.calls[0][1] or "")
        assert any(e["type"] == "vocal_cue" and e["mood"] == "curious" for e in ev2)

    asyncio.run(_run())


def test_cloned_voice_or_unsupported_model_disables_mood_steering() -> None:
    async def _run() -> None:
        cloned = DEFAULT_PERSONAS["teacher"].model_copy(
            update={"voice_mode": "cloned_voice", "voice": "teacher_clone", "tts_instruct": ""}
        )
        llm = _DeltaLLM(["[warm] Hello class!"])
        tts = _SpyTTS()
        mgr, ren, ev = await _make_mgr(
            llm,
            tts=tts,
            persona=cloned,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (False, 512),
        )
        try:
            assert mgr.supports_dynamic_emotion() is False
            await mgr.start_text_turn("Hi")
            await mgr.wait_active_turn()
        finally:
            await ren.aclose()

        # Mood prompt rule must not be sent, instruct stays empty, stray [warm] stripped cleanly
        assert "Start every reply with one mood tag" not in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Hello class!", "")]
        assert mgr.history[-1]["content"] == "Hello class!"
        cue = [e for e in ev if e["type"] == "vocal_cue"]
        assert cue and cue[0]["mood"] == "neutral" and cue[0]["steered"] is False

    asyncio.run(_run())


def test_cloned_voice_unlocks_mood_steering_on_dual_capable_model() -> None:
    """On CustomVoice v2.0.351+ (voice_cloning + tts_instruct), cloned voices get dynamic mood steering."""

    async def _run() -> None:
        cloned = DEFAULT_PERSONAS["teacher"].model_copy(
            update={
                "voice_mode": "cloned_voice",
                "voice": "teacher_clone_1",
                "tts_instruct": "Warm, patient classroom voice.",
            }
        )
        llm = _DeltaLLM(["[whisper] Keep this secret between us."])
        tts = _SpyTTS()
        mgr, ren, ev = await _make_mgr(
            llm,
            tts=tts,
            persona=cloned,
            dynamic_emotion_instruct=True,
            tts_instruct_policy=lambda _m: (True, 512),
        )
        try:
            assert mgr.supports_dynamic_emotion() is True
            await mgr.start_text_turn("Tell me a secret")
            await mgr.wait_active_turn()
        finally:
            await ren.aclose()

        expected = compose_tts_instruct("Warm, patient classroom voice.", "whisper")
        assert "Start every reply with one mood tag" in llm.calls[0]["system_prompt"]
        assert tts.calls == [("Keep this secret between us.", expected)]
        cue = [e for e in ev if e["type"] == "vocal_cue"]
        assert cue and cue[0]["mood"] == "whisper" and cue[0]["steered"] is True

    asyncio.run(_run())


def test_ws_set_config_toggles_dynamic_emotion_instruct(tmp_path: Path) -> None:
    cfg = AppConfig().with_mock_mode()
    cfg.tts.dynamic_emotion_instruct = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/session?profile_id=family") as ws:
            ready = None
            for _ in range(20):
                msg = ws.receive_json()
                if msg.get("type") == "session_ready":
                    ready = msg
                    break
            assert ready is not None
            assert ready["dynamic_emotion_instruct"] is False

            ws.send_json({"type": "set_config", "dynamic_emotion_instruct": True})
            updated = None
            for _ in range(20):
                msg = ws.receive_json()
                if msg.get("type") == "config_updated":
                    updated = msg
                    break
            assert updated is not None
            assert updated["dynamic_emotion_instruct"] is True
