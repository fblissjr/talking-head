import numpy as np
import pytest

from talking_head.clients.heylook import MockHeylookClient, build_messages_payload
from talking_head.clients.renderer_client import InProcessRendererClient
from talking_head.clients.stt import MockSTTClient
from talking_head.clients.tts import MockTTSClient
from talking_head.config import VADConfig
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.orchestrator.vad import (
    SileroVADOnnx,
    SmartTurnV3Onnx,
    TurnEndpointDetector,
    extract_whisper_mel_8s,
)
from talking_head.renderer.flashhead_backend import (
    FlashHeadAudioAccumulator,
    FlashHeadLiteBackend,
)
from talking_head.renderer.mock_backend import MockAvatarBackend


class _FakeSileroSession:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def run(self, _outputs, inputs):
        audio = inputs["input"]
        state = inputs["state"]
        sr = int(inputs["sr"])
        self.calls.append((audio.shape, state.shape, sr))
        rms = float(np.sqrt(np.mean(audio * audio)))
        prob = 0.92 if rms > 0.05 else 0.04
        new_state = state + 0.1
        return np.array([[prob]], dtype=np.float32), new_state


class _FakeSmartTurnSession:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self.shapes: list[tuple[int, ...]] = []

    def run(self, _outputs, inputs):
        feats = inputs["input_features"]
        self.shapes.append(feats.shape)
        p = self._probs.pop(0) if self._probs else 0.9
        return [np.array([[p]], dtype=np.float32)]


def test_extract_whisper_mel_8s_shape_and_bounds() -> None:
    short = np.sin(np.linspace(0, 100, 16000, dtype=np.float32)) * 0.2
    mel_short = extract_whisper_mel_8s(short)
    assert mel_short.shape == (1, 80, 800)
    assert mel_short.dtype == np.float32
    assert np.isfinite(mel_short).all()

    long = np.sin(np.linspace(0, 400, 16000 * 12, dtype=np.float32)) * 0.2
    mel_long = extract_whisper_mel_8s(long)
    assert mel_long.shape == (1, 80, 800)
    assert np.isfinite(mel_long).all()


def test_silero_vad_onnx_chunks_512_and_persists_state() -> None:
    fake_sess = _FakeSileroSession()
    silero = SileroVADOnnx(fake_sess)

    # Push 1024 loud samples (2 exact 512-sample windows)
    loud = np.ones(1024, dtype=np.float32) * 0.3
    prob = silero.score_chunk(loud)
    assert prob > 0.8
    assert len(fake_sess.calls) == 2
    assert fake_sess.calls[0] == ((1, 512), (2, 1, 128), 16000)
    assert float(silero._state.mean()) == pytest.approx(0.2, abs=1e-5)

    silero.reset()
    assert float(silero._state.sum()) == 0.0


def test_smart_turn_holds_incomplete_pause_then_finalizes() -> None:
    silero_sess = _FakeSileroSession()
    st_sess = _FakeSmartTurnSession([0.18, 0.89])
    cfg = VADConfig(
        backend="energy",
        silence_ms=100,
        min_speech_ms=100,
        pre_roll_ms=64,
        smart_turn_threshold=0.5,
        max_incomplete_silence_ms=1000,
    )
    vad = TurnEndpointDetector(
        cfg,
        sample_rate=16000,
        silero_runner=SileroVADOnnx(silero_sess),
        smart_turn_runner=SmartTurnV3Onnx(st_sess),
    )

    speech = (np.ones(2048, dtype="<i2") * 9000).tobytes()  # 128ms
    sil_128ms = np.zeros(2048, dtype="<i2").tobytes()  # 128ms
    sil_320ms = np.zeros(5120, dtype="<i2").tobytes()  # 320ms

    evs_start = vad.push_pcm16(speech)
    assert any(e.kind == "speech_start" for e in evs_start)

    # First pause (128ms >= 100ms): Smart Turn returns 0.18 -> holds turn open
    evs_hold = vad.push_pcm16(sil_128ms)
    incomplete = [e for e in evs_hold if e.kind == "turn_incomplete"]
    assert len(incomplete) == 1
    assert incomplete[0].smart_turn_prob == pytest.approx(0.18, abs=1e-3)
    assert not any(e.kind == "utterance_ready" for e in evs_hold)
    assert vad.is_speaking is True

    # Next pause (+320ms >= 300ms re-eval interval): Smart Turn returns 0.89 -> finalizes
    evs_done = vad.push_pcm16(sil_320ms)
    ready = [e for e in evs_done if e.kind == "utterance_ready"]
    assert len(ready) == 1
    assert ready[0].smart_turn_prob == pytest.approx(0.89, abs=1e-3)
    # The wait it ended on: the held pause plus the re-check interval, 32 ms frames throughout.
    assert ready[0].trailing_silence_ms == pytest.approx(448.0)
    assert st_sess.shapes == [(1, 80, 800), (1, 80, 800)]


def test_flashhead_audio_accumulator_windowing_and_flush() -> None:
    acc = FlashHeadAudioAccumulator(
        fps=25, slice_len=10, cached_audio_duration=2.0, src_sample_rate=24000
    )
    # 10 frames @ 25 FPS = 0.4s -> 9600 samples at 24 kHz
    # Push 0.2s (5 frames) -> not ready yet without flush
    half = (np.ones(4800, dtype="<i2") * 2500).tobytes()
    acc.push(half, 24000)
    n0, _, _ = acc.pop_chunk(flush=False)
    assert n0 == 0

    # Push 0.32s (8 more frames -> total 13 frames -> pops 10, leaves 3)
    more = (np.ones(7680, dtype="<i2") * 3500).tobytes()
    acc.push(more, 24000)
    n1, rolling1, slices1 = acc.pop_chunk(flush=False)
    assert n1 == 10
    assert rolling1.shape == (32000,)  # 2.0s @ 16 kHz
    assert len(slices1) == 10
    assert all(len(s) == 1920 for s in slices1)

    # Flush remaining 3 frames -> pads for DiT, emits exact 3 spoken frames
    n2, rolling2, slices2 = acc.pop_chunk(flush=True)
    assert n2 == 3
    assert rolling2.shape == (32000,)
    assert len(slices2) == 3


def test_flashhead_tensor_to_pil_frames_normalizes_layouts() -> None:
    # (C, T, H, W) float in [-1, 1]
    cthw = np.zeros((3, 4, 32, 32), dtype=np.float32)
    frames_a = FlashHeadLiteBackend._tensor_to_pil_frames(cthw)
    assert len(frames_a) == 4
    assert frames_a[0].size == (32, 32)
    assert frames_a[0].mode == "RGB"

    # (T, H, W, C) uint8 with overlap start_frame & max_frames slicing
    thwc = np.stack([np.full((64, 64, 3), i * 10, dtype=np.uint8) for i in range(12)], axis=0)
    frames_b = FlashHeadLiteBackend._tensor_to_pil_frames(thwc, start_frame=3, max_frames=4)
    assert len(frames_b) == 4
    assert frames_b[0].getpixel((0, 0)) == (30, 30, 30)
    assert frames_b[-1].getpixel((0, 0)) == (60, 60, 60)


def test_flashhead_real_fp32_rope_matches_complex128() -> None:
    torch = pytest.importorskip("torch")
    from talking_head.renderer.flashhead_backend import _rope_apply_real_fp32

    torch.manual_seed(0)
    f, h, w = 5, 4, 4
    seq_len, n_heads, head_dim = f * h * w, 4, 64
    c = head_dim // 2
    c0 = c - 2 * (c // 3)
    c1 = c // 3
    c2 = c // 3

    def _precompute_1d(dim: int, end: int = 32) -> torch.Tensor:
        freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
        freqs = torch.outer(torch.arange(end, dtype=torch.float64), freqs)
        return torch.polar(torch.ones_like(freqs), freqs)

    freqs = torch.cat([_precompute_1d(2 * c0), _precompute_1d(2 * c1), _precompute_1d(2 * c2)], dim=1)
    x = torch.randn(1, seq_len, n_heads, head_dim, dtype=torch.bfloat16)

    # Reference upstream complex128 RoPE
    f_parts = freqs.split([c0, c1, c2], dim=1)
    freqs_i = torch.cat(
        [
            f_parts[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            f_parts[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            f_parts[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(seq_len, 1, -1)
    x_c = torch.view_as_complex(x[0].to(torch.float64).reshape(seq_len, n_heads, -1, 2))
    ref = torch.view_as_real(x_c * freqs_i).flatten(2).unsqueeze(0).to(x.dtype)

    got = _rope_apply_real_fp32(x, freqs, (f, h, w))
    assert got.shape == ref.shape
    assert got.dtype == x.dtype
    assert (got - ref).abs().max().item() <= 0.032


@pytest.mark.asyncio
async def test_turn_manager_replays_assistant_thinking_blocks_in_history() -> None:
    events: list[dict] = []

    async def emit(ev: dict) -> None:
        events.append(ev)

    llm = MockHeylookClient(token_delay_s=0.001)
    renderer = InProcessRendererClient(MockAvatarBackend(target_fps=15))
    manager = TurnManager(
        llm=llm,
        stt=MockSTTClient(),
        tts=MockTTSClient(),
        renderer=renderer,
        emit=emit,
        thinking_enabled=True,
    )
    await renderer.connect(manager.on_renderer_frame)
    try:
        await manager.start_text_turn("Explain gravity")
        await manager.wait_active_turn()
        assert len(manager.history) == 2
        assistant_msg = manager.history[1]
        assert assistant_msg["role"] == "assistant"
        assert isinstance(assistant_msg["content"], list)
        assert assistant_msg["content"][0]["type"] == "thinking"
        assert assistant_msg["content"][0]["thinking"]
        assert assistant_msg["content"][1]["type"] == "text"
        assert assistant_msg["content"][1]["text"]

        # Verify build_messages_payload preserves replayed thinking blocks cleanly
        payload = build_messages_payload(
            model="qwen3.8",
            system_prompt="Be brief.",
            messages=manager.history + [{"role": "user", "content": "Go on"}],
            thinking_enabled=True,
            thinking_budget_tokens=64,
        )
        assert payload["messages"][1]["content"][0]["type"] == "thinking"
    finally:
        await renderer.aclose()
