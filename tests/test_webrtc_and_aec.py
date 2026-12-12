import asyncio
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from talking_head.config import AppConfig, VADConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.vad import TurnEndpointDetector
from talking_head.protocol import RenderedFrameEvent
from talking_head.transport.webrtc import MediaSyncBridge, resample_pcm16_mono


def _make_jpeg_b64(color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_resample_pcm16_24k_to_48k_and_48k_to_16k() -> None:
    # 40ms @ 24 kHz = 960 samples -> 1920 samples @ 48 kHz
    pcm24 = (np.ones(960, dtype="<i2") * 4000).tobytes()
    out48 = resample_pcm16_mono(pcm24, 24000, 48000)
    assert out48.dtype == np.int16
    assert len(out48) == 1920
    assert abs(int(out48[100]) - 4000) < 50

    out16 = resample_pcm16_mono(out48.tobytes(), 48000, 16000)
    assert len(out16) == 640


def test_media_sync_bridge_locks_video_to_audio_clock_and_aborts_instantly() -> None:
    bridge = MediaSyncBridge(target_fps=25, default_size=(64, 64))
    idle_jpeg = _make_jpeg_b64((20, 30, 40))
    frame0_jpeg = _make_jpeg_b64((200, 40, 40))
    frame1_jpeg = _make_jpeg_b64((40, 200, 40))

    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=0,
            jpeg_b64=idle_jpeg,
            render_ms=1.0,
            fps=25.0,
            is_idle=True,
        )
    )
    idle_rgb = bridge.pop_video_rgb()
    assert idle_rgb.shape == (64, 64, 3)
    assert idle_rgb[10, 10, 0] < 40

    # Push 2 speaking frames (each carrying 40ms of 24 kHz audio = 2 x 20ms WebRTC packets)
    pcm40ms = base64.b64encode((np.ones(960, dtype="<i2") * 3000).tobytes()).decode("ascii")
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t1",
            chunk_index=0,
            frame_index=0,
            pts_ms=0.0,
            duration_ms=40.0,
            jpeg_b64=frame0_jpeg,
            pcm16_b64=pcm40ms,
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
            is_idle=False,
        )
    )
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="t1",
            chunk_index=0,
            frame_index=1,
            pts_ms=40.0,
            duration_ms=40.0,
            jpeg_b64=frame1_jpeg,
            pcm16_b64=pcm40ms,
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
            is_idle=False,
            is_turn_final=True,
        )
    )
    assert bridge.queued_audio_packets == 4  # 80ms total -> 4 x 20ms Opus frames
    assert bridge.is_playing() is True

    # Before advancing past 40ms, frame0 (red) should display
    rgb0 = bridge.pop_video_rgb()
    assert int(rgb0[10, 10, 0]) > 150
    pkt, speaking = bridge.pop_audio_20ms()
    assert speaking is True and len(pkt) == 960
    bridge.pop_audio_20ms()  # clock now at 40ms -> frame1 (green) becomes due
    rgb1 = bridge.pop_video_rgb()
    assert int(rgb1[10, 10, 1]) > 150

    # Barge-in abort immediately drains queues and returns silence + idle frame
    bridge.abort("t1")
    assert bridge.queued_audio_packets == 0
    assert bridge.queued_video_frames == 0
    pkt_after, speaking_after = bridge.pop_audio_20ms()
    assert speaking_after is False
    assert int(np.abs(pkt_after).sum()) == 0
    rgb_idle_again = bridge.pop_video_rgb()
    assert int(rgb_idle_again[10, 10, 0]) < 40


def test_vad_open_speaker_echo_guard_blocks_faint_echo_but_allows_barge_in() -> None:
    cfg = VADConfig(
        backend="energy",
        rms_threshold=0.02,
        barge_in_rms_multiplier=2.5,  # 0.05 during active speaker playback
        barge_in_min_speech_ms=180,
        silence_ms=100,
        min_speech_ms=100,
    )
    vad = TurnEndpointDetector(cfg, sample_rate=16000)

    # RMS ~0.03: would trigger speech when idle, MUST be ignored during speaker playback
    faint_echo = (np.ones(1600, dtype="<i2") * 1000).tobytes()
    evs_echo = vad.push_pcm16(faint_echo, speaking_playback=True)
    assert not any(e.kind == "speech_start" for e in evs_echo)
    assert vad.is_speaking is False

    # Short 60ms loud pop (e.g. AEC convergence transient): MUST NOT abort active turn
    short_pop = (np.ones(960, dtype="<i2") * 4000).tobytes()
    evs_pop = vad.push_pcm16(short_pop, speaking_playback=True)
    assert not any(e.kind == "speech_start" for e in evs_pop)
    assert vad.is_speaking is False
    # Silence resets transient accumulator
    vad.push_pcm16(np.zeros(320, dtype="<i2").tobytes(), speaking_playback=True)

    # Sustained 200ms loud human interruption MUST trigger speech_start
    loud_chunk = (np.ones(1600, dtype="<i2") * 4000).tobytes()  # 100ms
    assert not any(e.kind == "speech_start" for e in vad.push_pcm16(loud_chunk, speaking_playback=True))
    evs_barge = vad.push_pcm16(loud_chunk, speaking_playback=True)
    assert any(e.kind == "speech_start" for e in evs_barge)
    assert vad.is_speaking is True


def test_orchestrator_exposes_webrtc_status_and_session_id() -> None:
    cfg = AppConfig().with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True)
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert "webrtc_available" in st

        with client.websocket_connect("/ws/session") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["session_id"]
            assert "webrtc_available" in ready

        # Unknown session returns 404 (if aiortc installed) or 503 (if not installed)
        resp = client.post(
            "/api/webrtc/offer",
            json={"session_id": "nonexistent", "sdp": "v=0", "type": "offer"},
        )
        assert resp.status_code in (404, 503)


def test_media_sync_bridge_stateful_resampler_avoids_40ms_boundary_clicks() -> None:
    bridge = MediaSyncBridge(target_fps=25)
    jpeg = _make_jpeg_b64((12, 12, 12))
    # Feed 5 consecutive 40ms frames of a continuous 440 Hz sine wave at 24 kHz
    for i in range(5):
        t = (np.arange(960, dtype=np.float64) + i * 960) / 24000.0
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2").tobytes()
        bridge.push_frame(
            RenderedFrameEvent(
                turn_id="sine-1",
                chunk_index=0,
                frame_index=i,
                pts_ms=i * 40.0,
                duration_ms=40.0,
                jpeg_b64=jpeg,
                pcm16_b64=base64.b64encode(pcm).decode("ascii"),
                sample_rate=24000,
                render_ms=8.0,
                fps=25.0,
                is_idle=False,
                is_turn_final=(i == 4),
            )
        )

    pkts: list[np.ndarray] = []
    while bridge.queued_audio_packets > 0:
        pkt, speaking = bridge.pop_audio_20ms()
        assert speaking is True
        pkts.append(pkt)
    merged = np.concatenate(pkts).astype(np.float64)
    # 5 * 40ms @ 48 kHz = 9600 samples; check smooth waveform across 1920-sample frame boundaries
    assert len(merged) >= 9600
    interior_diffs = np.abs(np.diff(merged[100:9400]))
    # Expected max adjacent sample step for 440 Hz @ 48 kHz with amp=16000 is ~921;
    # boundary clicks/resets would spike well above 2500.
    assert float(interior_diffs.max()) < 1600.0


@pytest.mark.asyncio
async def test_webrtc_manager_handle_offer_tracks_and_connection_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise WebRTCManager.handle_offer, AvatarAudioTrack/AvatarVideoTrack, _consume_mic, callbacks, and close."""
    aiortc = pytest.importorskip("aiortc")
    av = pytest.importorskip("av")
    from talking_head.transport import webrtc as webrtc_mod

    # Avoid mutating global H264Encoder or binding real UDP sockets in unit tests.
    monkeypatch.setattr(webrtc_mod, "install_nvenc_h264_encoder", lambda: "libx264")

    class _FakePeerConnection:
        def __init__(self, configuration=None) -> None:
            self.configuration = configuration
            self.connectionState = "new"
            self.iceGatheringState = "complete"
            self.localDescription = None
            self.remoteDescription = None
            self.tracks: list[Any] = []
            self.closed = False
            self._handlers: dict[str, list[Any]] = {}

        def on(self, event: str):
            def _dec(fn: Any) -> Any:
                self._handlers.setdefault(event, []).append(fn)
                return fn

            return _dec

        async def emit_event(self, event: str, *args: Any) -> None:
            for fn in list(self._handlers.get(event, [])):
                res = fn(*args)
                if asyncio.iscoroutine(res):
                    await res

        async def setRemoteDescription(self, desc: Any) -> None:
            self.remoteDescription = desc

        def addTrack(self, track: Any) -> None:
            self.tracks.append(track)

        def getTransceivers(self) -> list[Any]:
            return []

        async def createAnswer(self) -> Any:
            return aiortc.RTCSessionDescription(
                sdp="v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n",
                type="answer",
            )

        async def setLocalDescription(self, desc: Any) -> None:
            self.localDescription = desc

        async def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(aiortc, "RTCPeerConnection", _FakePeerConnection)

    mgr = webrtc_mod.WebRTCManager()
    bridge = MediaSyncBridge(target_fps=25)
    bridge.push_frame(
        RenderedFrameEvent(
            turn_id="rtc-1",
            chunk_index=0,
            frame_index=0,
            pts_ms=0.0,
            duration_ms=40.0,
            jpeg_b64=_make_jpeg_b64((40, 120, 200)),
            pcm16_b64=base64.b64encode((np.ones(960, dtype="<i2") * 1200).tobytes()).decode("ascii"),
            sample_rate=24000,
            render_ms=5.0,
            fps=25.0,
            is_idle=False,
            is_turn_final=True,
        )
    )

    events: list[str] = []
    mic_chunks: list[bytes] = []
    mic_got = asyncio.Event()

    async def _on_mic(pcm: bytes) -> None:
        mic_chunks.append(pcm)
        mic_got.set()

    try:
        answer = await mgr.handle_offer(
            session_id="sess-rtc-1",
            sdp="v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n",
            offer_type="offer",
            bridge=bridge,
            on_mic_pcm16=_on_mic,
            ice_servers=[],
            on_connected=lambda: events.append("connected"),
            on_disconnected=lambda: events.append("disconnected"),
        )
        assert answer["type"] == "answer"
        assert "m=audio" in answer["sdp"] and "m=video" in answer["sdp"]

        server_pc = mgr._pcs["sess-rtc-1"]
        tracks = {t.kind: t for t in server_pc.tracks}
        assert set(tracks.keys()) == {"audio", "video"}

        # 1. Pull real frames from AvatarAudioTrack & AvatarVideoTrack.
        aframe = await tracks["audio"].recv()
        assert aframe.sample_rate == 48000
        assert aframe.samples == 960
        assert aframe.format.name == "s16"

        vframe = await tracks["video"].recv()
        assert vframe.format.name == "yuv420p"
        assert vframe.pts == 0

        # 2. Simulate inbound 48 kHz browser mic track -> resampled to 16 kHz mono PCM16.
        class _FakeMicTrack:
            kind = "audio"

            def __init__(self) -> None:
                self._sent = False

            async def recv(self) -> Any:
                if self._sent:
                    raise EOFError("track ended")
                self._sent = True
                f = av.AudioFrame.from_ndarray(
                    np.full((1, 960), 2000, dtype=np.int16), format="s16", layout="mono"
                )
                f.sample_rate = 48000
                return f

        await server_pc.emit_event("track", _FakeMicTrack())
        await asyncio.wait_for(mic_got.wait(), timeout=2.0)
        assert len(b"".join(mic_chunks)) > 0

        # 3. Drive connectionstatechange callbacks and auto-close on failed.
        server_pc.connectionState = "connected"
        await server_pc.emit_event("connectionstatechange")
        assert events == ["connected"]

        server_pc.connectionState = "failed"
        await server_pc.emit_event("connectionstatechange")
        assert events == ["connected", "disconnected"]
        assert server_pc.closed is True
        assert "sess-rtc-1" not in mgr._pcs
    finally:
        await mgr.aclose()
    assert mgr._pcs == {}
