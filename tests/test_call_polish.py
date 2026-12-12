"""Live-call behaviour: captions that follow audio, bounded replies, voice failures,
interruption bookkeeping, prefix-cache-friendly history, and barge-in confirmation."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

import numpy as np
import pytest

from talking_head.chunking import SpeechChunker, clean_for_speech, ends_sentence
from talking_head.clients.heylook import LLMStreamEvent, build_messages_payload
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import VADConfig
from talking_head.ingest import parse_cocreator_tags
from talking_head.orchestrator.turn_manager import (
    HISTORY_MAX_MESSAGES,
    HISTORY_TRIM_TO,
    TurnManager,
)
from talking_head.orchestrator.vad import TurnEndpointDetector
from talking_head.prompts import (
    CAMERA_RULES,
    MEMORY_HEADER,
    PROACTIVE_PASS_TOKEN,
    VOICE_CALL_RULES,
    build_character_draft_prompt,
    build_proactive_cue,
    build_system_prompt,
)
from talking_head.protocol import DEFAULT_PERSONAS
from talking_head.renderer.mock_backend import MockAvatarBackend

LONG_REPLY = (
    "First sentence is here for you. Second sentence follows it right away. "
    "Third sentence keeps on going. Fourth sentence will not stop. "
    "Fifth sentence is still talking. Sixth sentence has no end in sight."
)


class ScriptedLLM:
    """Streams a fixed reply word by word and records what it was asked."""

    def __init__(self, reply: str = "Hello there. Nice to see you.", *, delay_s: float = 0.0) -> None:
        self.reply = reply
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.aborted: list[str] = []
        self.words_sent = 0

    async def list_models(self) -> list[str]:
        return ["scripted"]

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        # Snapshot the messages: the manager keeps mutating its own history entries.
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs.get("messages", [])]})
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        words = self.reply.split(" ")
        for i, word in enumerate(words):
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            self.words_sent += 1
            yield LLMStreamEvent(kind="text", text=word + ("" if i == len(words) - 1 else " "))
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> None:
        self.aborted.append(request_id)


class FailingVoiceTTS(MockTTSClient):
    """Raises for the named voices, like a TTS server rejecting an unknown speaker."""

    def __init__(self, bad_voices: set[str]) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.bad_voices = bad_voices
        self.voices_tried: list[str | None] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.voices_tried.append(kwargs.get("voice"))
        if kwargs.get("voice") in self.bad_voices:
            raise RuntimeError(f"unknown speaker {kwargs.get('voice')!r}")
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


_OPEN_RENDERERS: list[InProcessRendererClient] = []


@pytest.fixture(autouse=True)
async def _close_open_renderers() -> Any:
    """Close every InProcessRendererClient opened by `_make_manager` so tasks never leak."""
    yield
    while _OPEN_RENDERERS:
        r = _OPEN_RENDERERS.pop()
        await r.aclose()


async def _make_manager(
    llm: Any, *, tts: Any = None, stt: Any = None, **kwargs: Any
) -> tuple[TurnManager, list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []

    async def emit(ev: dict[str, Any]) -> None:
        events.append(ev)

    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=25))
    mgr = TurnManager(
        llm=llm,
        stt=stt or MockSTTClient(),
        tts=tts or MockTTSClient(sample_rate=24000, chunk_ms=160),
        renderer=renderer,
        emit=emit,
        persona=DEFAULT_PERSONAS["dirk"].model_copy(deep=True),
        **kwargs,
    )
    await renderer.connect(mgr.on_renderer_frame)
    _OPEN_RENDERERS.append(renderer)
    return mgr, events


# ── Speech cleaning and chunking ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("*settles in comfortably* Well, hello there!", "Well, hello there!"),
        ("That is *really* good news.", "That is really good news."),
        ("**Step one:** mix the flour.", "Step one: mix the flour."),
        ("Oh my [laughs] that is funny (chuckles softly) indeed.", "Oh my that is funny indeed."),
        ("Nice shirt \U0001F60A\U0001F44D!", "Nice shirt!"),
        ("I think (and I may be wrong) it is Tuesday.", "I think (and I may be wrong) it is Tuesday."),
        # Only a parenthetical that narrates a sound or gesture is a cue; the rest is speech.
        (
            "Add spices (perhaps cumin) or serve it cold (always a hit).",
            "Add spices (perhaps cumin) or serve it cold (always a hit).",
        ),
        ("Sure (yes please), take (this one). (kids love it)", "Sure (yes please), take (this one). (kids love it)"),
        ("Well (sighs) okay. (clears throat) Right. (shaking her head) No.", "Well okay. Right. No."),
        ("(grinning) Yes. (hums a tune) Hm. (pauses for effect) So.", "Yes. Hm. So."),
        # Stars around numbers are arithmetic, not narration.
        ("That is 5 * 3 * 2 in total.", "That is 5 times 3 times 2 in total."),
    ],
)
def test_clean_for_speech_drops_narration_cues_and_emoji(raw: str, spoken: str) -> None:
    assert clean_for_speech(raw) == spoken


def test_chunker_does_not_stall_behind_a_short_interjection() -> None:
    # "Oh!" is too short to speak alone; the sentence after it must still be released at its
    # own full stop instead of waiting for a comma or the hard length ceiling.
    chunker = SpeechChunker()
    out = chunker.push("Oh! That is a lovely thing to hear from you. And")
    assert out == ["Oh! That is a lovely thing to hear from you."]


def test_chunker_strips_stray_punctuation_from_the_start_of_a_reply() -> None:
    chunker = SpeechChunker()
    out = chunker.push(". Praise the student first. Then move on.")
    assert out[0] == "Praise the student first."


def test_ends_sentence() -> None:
    assert ends_sentence('He said "no."')
    assert ends_sentence("Really?")
    assert not ends_sentence("well,")


# ── Prompt layering ──────────────────────────────────────────────────────────


def test_system_prompt_layers_sheet_rules_camera_and_memories_in_order() -> None:
    prompt = build_system_prompt("You are Test.", memories=["Has a dog.", "  "], camera_on=True)
    positions = [prompt.index(part) for part in ("You are Test.", VOICE_CALL_RULES, CAMERA_RULES, MEMORY_HEADER)]
    assert positions == sorted(positions)
    assert prompt.endswith("- Has a dog.")
    assert CAMERA_RULES not in build_system_prompt("You are Test.")
    assert MEMORY_HEADER not in build_system_prompt("You are Test.")


def test_builtin_sheets_leave_length_and_format_rules_to_the_shared_layer() -> None:
    for persona in DEFAULT_PERSONAS.values():
        sheet = persona.system_prompt.lower()
        assert "markdown" not in sheet, persona.id
        assert "sentences" not in sheet.split("you sound like this")[0] or "short" in sheet, persona.id
        assert "you sound like this:" in sheet, persona.id


def test_proactive_cue_names_the_pass_token() -> None:
    assert PROACTIVE_PASS_TOKEN in build_proactive_cue("scene_change:0.2")


def test_character_draft_prompt_asks_for_every_tag_the_parser_reads() -> None:
    prompt = build_character_draft_prompt("a pirate chef", name_hint="Salty", speech_sample="Arr.")
    for tag in ("name", "tagline", "badge", "greeting", "tts_instruct", "system_prompt"):
        assert f"<{tag}>" in prompt and f"</{tag}>" in prompt
    assert "<idea>a pirate chef</idea>" in prompt
    assert "<name_hint>Salty</name_hint>" in prompt
    parsed = parse_cocreator_tags(
        "<name>Salty</name><tagline>t</tagline><badge>B</badge><greeting>Ahoy!</greeting>"
        "<tts_instruct>gravelly</tts_instruct><system_prompt>You are Salty.</system_prompt>"
    )
    assert parsed["system_prompt"] == "You are Salty."


# ── Turn pipeline ────────────────────────────────────────────────────────────


async def test_turn_sends_the_layered_system_prompt() -> None:
    llm = ScriptedLLM()
    mgr, _ = await _make_manager(llm, memories_provider=lambda: ["Likes trains."])
    await mgr.start_text_turn("Hi")
    await mgr.wait_active_turn()
    system = llm.calls[0]["system_prompt"]
    assert system.startswith(DEFAULT_PERSONAS["dirk"].system_prompt.strip())
    assert VOICE_CALL_RULES in system and "- Likes trains." in system
    assert CAMERA_RULES not in system


async def test_caption_cues_follow_the_audio_timeline() -> None:
    llm = ScriptedLLM("First part is here. Second part comes next. Third part ends it.")
    mgr, events = await _make_manager(llm)
    await mgr.start_text_turn("Hi")
    await mgr.wait_active_turn()

    cues = [e for e in events if e["type"] == "caption_cue"]
    assert [c["text"] for c in cues] == [
        "First part is here.",
        "Second part comes next.",
        "Third part ends it.",
    ]
    starts = [c["start_ms"] for c in cues]
    assert starts[0] == 0.0
    assert starts == sorted(starts) and len(set(starts)) == len(starts)
    ends = [e for e in events if e["type"] == "caption_end"]
    assert len(ends) == 1 and ends[0]["end_ms"] > starts[-1]
    # Every cue is announced no earlier than the clause is handed to TTS.
    order = [e["type"] for e in events if e["type"] in ("tts_clause", "caption_cue")]
    assert order[0] == "tts_clause"


class FakeBridge:
    """Stands in for the WebRTC MediaSyncBridge: frames go in, an audio clock comes out."""

    def __init__(self) -> None:
        self.active_turn_id: str | None = None
        self.audio_clock_ms = 0.0
        self.playing = False

    def push_frame(self, frame: Any) -> None:
        if not frame.is_idle:
            self.active_turn_id = frame.turn_id
            self.playing = True

    def is_playing(self, *, grace_ms: int = 0) -> bool:
        return self.playing

    def abort(self, _turn_id: str | None = None) -> None:
        self.playing = False
        self.active_turn_id = None


async def test_webrtc_captions_are_released_by_the_bridge_audio_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from talking_head.orchestrator import turn_manager as tm_mod

    monkeypatch.setattr(tm_mod, "CAPTION_CLOCK_TICK_S", 0.005)
    monkeypatch.setattr(tm_mod, "CAPTION_LINGER_S", 0.02)
    llm = ScriptedLLM("First part is here. Second part comes next.")
    mgr, events = await _make_manager(llm)
    bridge = FakeBridge()
    mgr.set_media_bridge(bridge)
    await mgr.start_text_turn("Hi")
    await mgr.wait_active_turn()

    def shown() -> list[str]:
        return [e["text"] for e in events if e["type"] == "caption_show"]

    # Over WebRTC the browser gets no cue offsets; the server decides when each clause shows.
    assert not any(e["type"] == "caption_cue" for e in events)
    (first_start, _), (second_start, _) = mgr._turn_cues
    await asyncio.sleep(0.03)
    assert shown() == ["First part is here."], "the second clause must wait for its audio"

    bridge.audio_clock_ms = second_start + 1.0
    await asyncio.sleep(0.03)
    assert shown() == ["First part is here.", "Second part comes next."]
    assert not any(e["type"] == "caption_hide" for e in events)

    bridge.playing = False
    await asyncio.sleep(0.06)
    assert [e["type"] for e in events if e["type"].startswith("caption_")][-1] == "caption_hide"


def test_websocket_turn_streams_caption_cues_that_match_frame_timestamps(tmp_path: Any) -> None:
    from fastapi.testclient import TestClient

    from talking_head.config import AppConfig
    from talking_head.orchestrator.app import create_orchestrator_app

    cfg = AppConfig().with_mock_mode()
    cfg.orchestrator.prefer_webrtc = False
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")
    cues: list[dict[str, Any]] = []
    frame_pts: list[float] = []
    saw_final_frame = False
    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        assert ws.receive_json()["type"] == "session_ready"
        ws.send_json({"type": "text_turn", "text": "Tell me something nice."})
        for _ in range(4000):
            ev = ws.receive_json()
            if ev["type"] == "caption_cue":
                cues.append(ev)
            elif ev["type"] == "frame" and not ev.get("is_idle"):
                frame_pts.append(float(ev["pts_ms"]))
                saw_final_frame = saw_final_frame or bool(ev.get("is_turn_final"))
            elif ev["type"] == "turn_complete":
                break
        else:
            pytest.fail("turn never completed")

    assert cues, "a spoken turn must announce its clauses"
    assert cues[0]["start_ms"] == 0.0
    assert frame_pts, "the mock renderer must return spoken frames"
    # Each clause starts inside the span of audio the renderer actually played back, so the
    # browser can pin it to a frame.
    assert max(c["start_ms"] for c in cues) <= max(frame_pts) + 40.0 or not saw_final_frame


async def test_reply_is_cut_at_a_sentence_end_past_the_spoken_cap() -> None:
    llm = ScriptedLLM(LONG_REPLY)
    mgr, events = await _make_manager(llm, max_spoken_chars=60)
    await mgr.start_text_turn("Tell me everything")
    metrics = await mgr.wait_active_turn()

    done = next(e for e in events if e["type"] == "turn_complete")
    assert done["reply"] == "First sentence is here for you. Second sentence follows it right away."
    assert any(e["type"] == "reply_truncated" for e in events)
    assert llm.aborted, "generation must be stopped server-side once the cap is hit"
    assert llm.words_sent < len(LONG_REPLY.split(" "))
    assert mgr.history[-1] == {"role": "assistant", "content": done["reply"]}
    assert metrics is not None
    assert metrics.heylook_perf["talking_head"]["reply_truncated_at_chars"] >= 60


async def test_reply_is_not_cut_when_the_cap_is_disabled() -> None:
    llm = ScriptedLLM(LONG_REPLY)
    mgr, events = await _make_manager(llm, max_spoken_chars=0)
    await mgr.start_text_turn("Tell me everything")
    await mgr.wait_active_turn()
    done = next(e for e in events if e["type"] == "turn_complete")
    assert done["reply"] == LONG_REPLY
    assert not any(e["type"] == "reply_truncated" for e in events)


async def test_failed_character_voice_falls_back_and_the_turn_still_speaks() -> None:
    llm = ScriptedLLM("Hello there. Nice to see you.")
    tts = FailingVoiceTTS({"dirk_ff5aeb"})
    mgr, events = await _make_manager(
        llm, tts=tts, tts_voice="dirk_ff5aeb", tts_model="custom", fallback_tts_voice="ryan",
        fallback_tts_model="custom",
    )
    await mgr.start_text_turn("Hi")
    metrics = await mgr.wait_active_turn()

    assert any(e["type"] == "turn_complete" for e in events)
    assert not any(e["type"] == "error" for e in events)
    fallback = next(e for e in events if e["type"] == "tts_fallback")
    assert (fallback["failed_voice"], fallback["fallback_voice"]) == ("dirk_ff5aeb", "ryan")
    # The broken voice is tried once, not once per clause.
    assert tts.voices_tried == ["dirk_ff5aeb", "ryan", "ryan"]
    assert metrics is not None and metrics.tts_chunks > 0
    assert metrics.heylook_perf["talking_head"]["tts_fallback"]["failed_voice"] == "dirk_ff5aeb"

    # A re-saved character gets another chance at its own voice.
    mgr.set_persona(mgr.persona)
    tts.voices_tried.clear()
    tts.bad_voices.clear()
    await mgr.start_text_turn("Again")
    await mgr.wait_active_turn()
    assert tts.voices_tried[0] == "dirk_ff5aeb"


async def test_voice_failure_without_a_fallback_errors_early_and_keeps_history_clean() -> None:
    llm = ScriptedLLM(LONG_REPLY, delay_s=0.01)
    tts = FailingVoiceTTS({"ryan"})
    mgr, events = await _make_manager(
        llm, tts=tts, tts_voice="ryan", tts_model="custom", fallback_tts_voice="ryan",
        fallback_tts_model="custom",
    )
    await mgr.start_text_turn("Hi")
    metrics = await mgr.wait_active_turn()

    error = next(e for e in events if e["type"] == "error")
    assert "Voice synthesis failed" in error["message"] and "ryan" in error["message"]
    assert not any(e["type"] == "turn_complete" for e in events)
    # The failure surfaces while the model is still writing, not after the whole reply.
    assert llm.words_sent < len(LONG_REPLY.split(" "))
    assert llm.aborted
    # The unanswered caller message is not left dangling in the conversation.
    assert mgr.history == []
    assert metrics is not None
    assert "Voice synthesis failed" in metrics.heylook_perf["talking_head"]["error"]


class FlakyVoiceTTS(MockTTSClient):
    """Fails the named voice a set number of times, like a busy or restarting speech server."""

    def __init__(self, voice: str, failures: int) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.voice, self.failures_left = voice, failures
        self.voices_tried: list[str | None] = []

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.voices_tried.append(kwargs.get("voice"))
        if kwargs.get("voice") == self.voice and self.failures_left > 0:
            self.failures_left -= 1
            raise RuntimeError("TTS /v1/audio/speech failed (503): busy")
        async for chunk in super().synthesize_stream(text, **kwargs):
            yield chunk


class CancelledRequestTTS(MockTTSClient):
    """Like the real client: a request cancelled on the server ends in an HTTP error."""

    def __init__(self) -> None:
        super().__init__(sample_rate=24000, chunk_ms=160)
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def synthesize_stream(self, text: str, **kwargs: Any):  # type: ignore[override]
        self.started.set()
        await self.cancelled.wait()
        raise RuntimeError("TTS /v1/audio/speech failed (499): request cancelled")
        yield  # pragma: no cover

    async def abort_active(self, *, prefix: str | None = None) -> list[str]:
        self.cancelled.set()
        for _ in range(5):  # the cancel round trip: the stream fails before the task is cancelled
            await asyncio.sleep(0)
        return ["th-test-tts-0"]


_OWN_VOICE = {
    "tts_voice": "dirk_ff5aeb",
    "tts_model": "custom",
    "fallback_tts_voice": "ryan",
    "fallback_tts_model": "custom",
}


async def test_one_failed_speech_request_does_not_cost_the_character_its_voice() -> None:
    tts = FlakyVoiceTTS("dirk_ff5aeb", failures=1)
    mgr, events = await _make_manager(ScriptedLLM("Hello there. Nice to see you."), tts=tts, **_OWN_VOICE)
    await mgr.start_text_turn("Hi")
    await mgr.wait_active_turn()
    assert tts.voices_tried == ["dirk_ff5aeb", "ryan", "ryan"]

    tts.voices_tried.clear()
    events.clear()
    await mgr.start_text_turn("Again")
    await mgr.wait_active_turn()
    # The next turn tries the character's own voice again, and it works.
    assert tts.voices_tried == ["dirk_ff5aeb", "dirk_ff5aeb"]
    assert not any(e["type"] == "tts_fallback" for e in events)


async def test_a_voice_that_keeps_failing_is_left_alone_after_two_turns() -> None:
    tts = FlakyVoiceTTS("dirk_ff5aeb", failures=99)
    mgr, _ = await _make_manager(ScriptedLLM("Hello there. Nice to see you."), tts=tts, **_OWN_VOICE)
    tried: list[list[str | None]] = []
    for text in ("one", "two", "three"):
        tts.voices_tried.clear()
        await mgr.start_text_turn(text)
        await mgr.wait_active_turn()
        tried.append(list(tts.voices_tried))
    assert tried == [
        ["dirk_ff5aeb", "ryan", "ryan"],
        ["dirk_ff5aeb", "ryan", "ryan"],
        ["ryan", "ryan"],
    ]


async def test_interrupting_a_reply_is_not_counted_as_a_voice_failure() -> None:
    tts = CancelledRequestTTS()
    mgr, events = await _make_manager(ScriptedLLM("Hello there. Nice to see you."), tts=tts, **_OWN_VOICE)
    await mgr.start_text_turn("Hi")
    await asyncio.wait_for(tts.started.wait(), 5)
    await mgr.abort_active_turn(reason="vad_barge_in")

    assert any(e["type"] == "turn_aborted" for e in events)
    assert not any(e["type"] in ("tts_fallback", "error") for e in events)
    assert mgr._tts_failed_key is None and mgr._tts_failures == {}


async def test_a_typed_message_cut_off_by_another_is_answered_with_it() -> None:
    llm = ScriptedLLM("Okay.", delay_s=0.3)
    mgr, _ = await _make_manager(llm)
    await mgr.start_text_turn("My name is Sam")
    for _ in range(200):
        await asyncio.sleep(0.005)
        if llm.calls:
            break
    llm.delay_s = 0.0
    await mgr.start_text_turn("what is two plus two?")
    await mgr.wait_active_turn()

    assert mgr.history[0] == {"role": "user", "content": "My name is Sam\nwhat is two plus two?"}
    assert [m["role"] for m in mgr.history] == ["user", "assistant"]


async def test_dropping_the_turn_that_held_the_camera_frame_asks_for_a_fresh_one() -> None:
    from talking_head.interfaces import VisionDecision

    class SendsOnceUntilReset:
        def __init__(self) -> None:
            self.sent = False
            self.resets = 0

        async def inspect_turn(self, **_kw: Any) -> Any:
            if self.sent:
                return VisionDecision(attach_image_b64=None, reason="unchanged")
            self.sent = True
            return VisionDecision(attach_image_b64="FRAME", reason="first_frame")

        def reset(self) -> None:
            self.resets += 1
            self.sent = False

    llm = ScriptedLLM("Okay.", delay_s=0.3)
    mgr, _ = await _make_manager(llm, vision_enabled=True, vision_mode="smart_kv")
    observer = SendsOnceUntilReset()
    mgr.vision_observer = observer  # type: ignore[assignment]
    mgr.update_webcam_frame("ignored")

    await mgr.start_text_turn("first")
    for _ in range(200):
        await asyncio.sleep(0.005)
        if llm.calls:
            break
    assert llm.calls[0]["messages"][-1].get("image_b64") == "FRAME"
    await mgr.abort_active_turn(reason="user_interrupt")
    assert mgr.history == []
    assert observer.resets == 1

    llm.delay_s = 0.0
    await mgr.start_text_turn("second")
    await mgr.wait_active_turn()
    seen = [m.get("image_b64") for m in llm.calls[-1]["messages"] if m["role"] == "user"]
    assert seen == ["FRAME"], "the conversation must not be left without any camera frame"


async def test_utterance_interrupted_before_any_audio_is_merged_into_the_next_one() -> None:
    llm = ScriptedLLM("Sure thing. Here you go.", delay_s=0.05)
    stt = MockSTTClient()
    mgr, events = await _make_manager(llm, stt=stt)
    pcm = (np.zeros(16000, dtype="<i2")).tobytes()

    stt._canned = "I was thinking about"
    await mgr.start_audio_turn(pcm)
    for _ in range(200):
        await asyncio.sleep(0.005)
        if any(e["type"] == "stt_result" for e in events):
            break
    assert not mgr.is_audio_playing(grace_ms=0)
    await mgr.abort_active_turn(reason="vad_barge_in")
    assert mgr.history == [], "the half-utterance must not stay behind as an unanswered message"

    stt._canned = "going to the park"
    llm.delay_s = 0.0
    await mgr.start_audio_turn(pcm)
    await mgr.wait_active_turn()

    merged = [e for e in events if e["type"] == "stt_result"][-1]
    assert merged["text"] == "I was thinking about going to the park"
    assert merged["merged"] is True
    assert mgr.history[0] == {"role": "user", "content": "I was thinking about going to the park"}
    assert [m["role"] for m in mgr.history] == ["user", "assistant"]


async def test_typed_message_does_not_inherit_an_interrupted_utterance() -> None:
    llm = ScriptedLLM("Okay.", delay_s=0.05)
    stt = MockSTTClient(canned_text="half a thought")
    mgr, events = await _make_manager(llm, stt=stt)
    await mgr.start_audio_turn(np.zeros(16000, dtype="<i2").tobytes())
    for _ in range(200):
        await asyncio.sleep(0.005)
        if any(e["type"] == "stt_result" for e in events):
            break
    await mgr.abort_active_turn(reason="vad_barge_in")
    llm.delay_s = 0.0
    await mgr.start_text_turn("typed message")
    await mgr.wait_active_turn()
    assert mgr.history[0]["content"] == "typed message"


async def test_interrupted_reply_keeps_only_what_was_heard() -> None:
    llm = ScriptedLLM("First part is here. Second part comes next.")
    mgr, _ = await _make_manager(llm)
    await mgr.start_text_turn("Hi")
    await mgr.wait_active_turn()
    assert mgr.history[-1]["content"] == "First part is here. Second part comes next."

    # The pipeline has finished but the audio is still playing; pretend the caller cut in
    # while only the first clause had started.
    first_start, second_start = (start for start, _ in mgr._turn_cues)
    assert second_start > first_start
    import time as _time

    mgr._turn_audio_start_s = _time.monotonic() - (second_start / 2.0) / 1000.0
    mgr._ws_playback_end_s = _time.monotonic() + 5.0
    await mgr.abort_active_turn(reason="vad_barge_in")
    assert mgr.history[-1]["content"] == "First part is here—"


async def test_latest_camera_frame_stays_attached_so_the_image_set_is_stable() -> None:
    llm = ScriptedLLM("Okay.")
    mgr, _ = await _make_manager(llm, vision_enabled=True, vision_mode="smart_kv")
    assert mgr.vision_mode == "smart_kv"

    class OneFrameThenUnchanged:
        def __init__(self) -> None:
            self.frames = ["FRAME_A", None, "FRAME_B", "FRAME_C"]

        async def inspect_turn(self, **_kw: Any) -> Any:
            from talking_head.interfaces import VisionDecision

            frame = self.frames.pop(0)
            return VisionDecision(attach_image_b64=frame, reason="test")

    mgr.vision_observer = OneFrameThenUnchanged()  # type: ignore[assignment]
    mgr.update_webcam_frame("ignored")

    for text in ("one", "two", "three", "four"):
        await mgr.start_text_turn(text)
        await mgr.wait_active_turn()

    def images(call: dict[str, Any]) -> list[str | None]:
        return [m.get("image_b64") for m in call["messages"] if m["role"] == "user"]

    assert images(llm.calls[0]) == ["FRAME_A"]
    # No new frame on turn two: the first frame is re-sent in place, same image set.
    assert images(llm.calls[1]) == ["FRAME_A", None]
    assert llm.calls[1]["image_b64"] is None
    # Default max_retained_media_turns=2 retains the prior frame alongside the new one.
    assert images(llm.calls[2]) == ["FRAME_A", None, "FRAME_B"]
    # A third media turn evicts only the oldest frame, keeping the window bounded at 2.
    assert images(llm.calls[3]) == [None, None, "FRAME_B", "FRAME_C"]
    assert CAMERA_RULES in llm.calls[0]["system_prompt"]


def test_payload_renders_a_message_level_image_in_place() -> None:
    messages = [
        {"role": "user", "content": "look", "image_b64": "AAAA"},
        {"role": "assistant", "content": "nice"},
        {"role": "user", "content": "and now?"},
    ]
    body = build_messages_payload(
        model="m", system_prompt="s", messages=messages, thinking_enabled=False, thinking_budget_tokens=0
    )
    first, _, last = body["messages"]
    assert first["content"][0]["source"]["data"] == "AAAA"
    assert first["content"][1] == {"type": "text", "text": "look"}
    assert last == {"role": "user", "content": "and now?"}
    assert all("image_b64" not in m for m in body["messages"])

    text_only = build_messages_payload(
        model="m", system_prompt="s", messages=messages, thinking_enabled=False,
        thinking_budget_tokens=0, allow_images=False,
    )
    assert text_only["messages"][0] == {"role": "user", "content": "look"}


async def test_history_is_trimmed_in_blocks_not_every_turn() -> None:
    llm = ScriptedLLM("Okay.")
    mgr, _ = await _make_manager(llm)
    first_messages: list[str] = []
    for i in range(HISTORY_MAX_MESSAGES):
        await mgr.start_text_turn(f"message {i}")
        await mgr.wait_active_turn()
        first_messages.append(mgr.history[0]["content"])
        assert len(mgr.history) <= HISTORY_MAX_MESSAGES
        assert mgr.history[0]["role"] == "user"
    # The first message of the window changes rarely: every change invalidates the LLM's
    # prompt-prefix cache, so a window that slid on every turn would never hit it.
    changes = sum(1 for a, b in zip(first_messages, first_messages[1:]) if a != b)
    assert 1 <= changes <= (2 * HISTORY_MAX_MESSAGES) // (HISTORY_MAX_MESSAGES - HISTORY_TRIM_TO) + 1
    assert changes < len(first_messages) // 2


# ── Barge-in detection ───────────────────────────────────────────────────────


def _tone(ms: int, amplitude: int) -> bytes:
    return (np.ones(16 * ms, dtype="<i2") * amplitude).tobytes()


def test_vad_confirms_speech_only_after_it_has_lasted() -> None:
    vad = TurnEndpointDetector(VADConfig(backend="energy", min_speech_ms=120, silence_ms=120))
    first = vad.push_pcm16(_tone(40, 4000))
    assert [e.kind for e in first if e.kind != "rms"] == ["speech_start"]
    second = vad.push_pcm16(_tone(40, 4000))
    assert not any(e.kind == "speech_confirmed" for e in second)
    third = vad.push_pcm16(_tone(40, 4000))
    assert any(e.kind == "speech_confirmed" for e in third)
    fourth = vad.push_pcm16(_tone(40, 4000))
    assert not any(e.kind == "speech_confirmed" for e in fourth), "confirmed once per utterance"


def test_vad_reports_a_blip_as_discarded_not_as_an_utterance() -> None:
    vad = TurnEndpointDetector(VADConfig(backend="energy", min_speech_ms=200, silence_ms=120))
    kinds: list[str] = []
    for chunk in [_tone(40, 4000)] + [_tone(40, 0)] * 4:
        kinds += [e.kind for e in vad.push_pcm16(chunk) if e.kind != "rms"]
    assert kinds == ["speech_start", "speech_discarded"]


def test_barge_in_survives_a_short_dip_but_not_a_long_one() -> None:
    cfg = VADConfig(
        backend="energy",
        rms_threshold=0.02,
        barge_in_rms_multiplier=2.0,
        barge_in_min_speech_ms=120,
        barge_in_gap_ms=64,
    )
    loud, quiet = _tone(40, 4000), _tone(40, 0)

    def kinds(chunks: list[bytes]) -> list[str]:
        vad = TurnEndpointDetector(cfg)
        out: list[str] = []
        for chunk in chunks:
            out += [e.kind for e in vad.push_pcm16(chunk, speaking_playback=True) if e.kind != "rms"]
        return out

    # loud, one 40 ms dip, loud, loud: the dip is inside the tolerance, so the count carries on.
    assert "speech_start" in kinds([loud, quiet, loud, loud])
    # A 120 ms gap restarts the count: three separate 40 ms sounds never add up to speech.
    assert "speech_start" not in kinds([loud, quiet, quiet, quiet, loud, quiet, quiet, quiet, loud])


# ── Built-in characters ──────────────────────────────────────────────────────


def test_builtins_on_a_shipped_sheet_follow_updates_and_workshop_edits_are_left_alone(
    tmp_path: Any,
) -> None:
    from talking_head.db import BlobStore, Database, Repository

    db = Database(tmp_path / "talking_head.db")
    db.migrate()
    repo = Repository(db, BlobStore(tmp_path, db))
    repo.seed_defaults()

    # A database seeded by an older release, plus one character edited in the Workshop.
    with db.write_tx() as conn:
        conn.execute("UPDATE character_versions SET system_prompt = 'old shipped prompt'")
    edited = repo.get_character("dirk")
    repo.patch_character(
        edited["id"], row_version=edited["row_version"], updates={"system_prompt": "my own Dirk"}
    )

    repo.seed_defaults()

    babushka = repo.get_character("babushka")
    assert babushka["active_version"]["system_prompt"] == DEFAULT_PERSONAS["babushka"].system_prompt
    assert babushka["version_count"] == 2
    assert repo.get_character("dirk")["active_version"]["system_prompt"] == "my own Dirk"

    # Idempotent: a second start adds nothing.
    repo.seed_defaults()
    assert repo.get_character("babushka")["version_count"] == 2

    # Going back to the seeded version of an edited built-in means "stock Dirk": it follows
    # the shipped sheet again.
    dirk = repo.get_character("dirk")
    seeded = next(v for v in repo.list_versions("dirk") if v["version_num"] == 1)
    repo.activate_version(dirk["id"], seeded["id"], row_version=dirk["row_version"])
    repo.seed_defaults()
    assert repo.get_character("dirk")["active_version"]["system_prompt"] == DEFAULT_PERSONAS["dirk"].system_prompt


def test_mock_cli_run_does_not_open_the_configured_data_directory(tmp_path: Any, monkeypatch: Any) -> None:
    import talking_head.orchestrator.app as app_mod

    seen: dict[str, Any] = {}

    def fake_create(cfg: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(app_mod, "create_orchestrator_app", fake_create)
    monkeypatch.setattr(app_mod.uvicorn, "run", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["talking-head", "--mock"])
    app_mod.main()
    # Passing data_dir explicitly would skip create_orchestrator_app's mock temp directory.
    assert seen.get("data_dir") is None


class _HeylookLikeLLM(ScriptedLLM):
    """After an abort, stops within a token and still sends usage and the cache result, as
    heylook does (checked against heylook 2.0.404 with a DELETE mid-stream)."""

    async def stream_turn(self, **kwargs: Any) -> AsyncIterator[LLMStreamEvent]:
        self.calls.append({**kwargs, "messages": [dict(m) for m in kwargs.get("messages", [])]})
        yield LLMStreamEvent(kind="request_id", request_id=kwargs.get("request_id"))
        for word in self.reply.split(" "):
            if self.aborted:
                break
            self.words_sent += 1
            yield LLMStreamEvent(kind="text", text=word + " ")
        yield LLMStreamEvent(
            kind="usage",
            usage={"input_tokens": 1234, "output_tokens": self.words_sent, "cache_read_input_tokens": 1200},
        )
        yield LLMStreamEvent(kind="performance", performance={"cache": {"outcome": "reused"}})
        yield LLMStreamEvent(kind="done")

    async def abort_request(self, request_id: str) -> bool:
        self.aborted.append(request_id)
        return True


async def test_a_cut_off_reply_keeps_its_cache_result_and_token_counts() -> None:
    llm = _HeylookLikeLLM(LONG_REPLY)
    mgr, events = await _make_manager(llm, max_spoken_chars=60)
    await mgr.start_text_turn("Tell me everything")
    metrics = await mgr.wait_active_turn()
    assert any(e["type"] == "reply_truncated" for e in events)
    assert metrics is not None
    assert metrics.llm_cache_outcome == "reused"
    assert metrics.llm_prompt_tokens == 1234
    assert metrics.llm_cache_read_tokens == 1200
