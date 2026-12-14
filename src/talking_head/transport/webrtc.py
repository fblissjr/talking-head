"""WebRTC media plane (`aiortc`) for open-speaker browser Acoustic Echo Cancellation (AEC).

Why this exists:
- Browsers reliably feed `<video>` elements playing a WebRTC `MediaStream` into their
  hardware/software AEC reference loop, whereas raw Web Audio API playback often leaks
  back into the microphone when demoing on room speakers without headphones.
- Keeps `/ws/session` as the lightweight X-Ray telemetry & control plane while moving
  25 FPS video + 48 kHz Opus audio + inbound browser mic audio onto WebRTC.
- Falls back cleanly when optional `aiortc`/`av` dependencies (`uv sync --extra webrtc`)
  are not installed.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from collections import deque
from fractions import Fraction
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image

from talking_head.audio_utils import resample_pcm16_mono  # noqa: F401
from talking_head.protocol import BoundedIdSet, RenderedFrameEvent, RenderedIdleClipEvent

logger = logging.getLogger(__name__)

_WEBRTC_AUDIO_SR = 48000
_WEBRTC_FRAME_MS = 20
_WEBRTC_SAMPLES_PER_FRAME = (_WEBRTC_AUDIO_SR * _WEBRTC_FRAME_MS) // 1000  # 960 samples
_VAD_AUDIO_SR = 16000

MicCallback = Callable[[bytes], Awaitable[None]]

_NVENC_PROBED: bool | None = None
_NVENC_PATCHED = False
_NVENC_OPTIONS: dict[str, str] = {
    "preset": "p1",
    "tune": "ull",
    "zerolatency": "1",
    "delay": "0",
    "rc-lookahead": "0",
    "profile": "baseline",
    "level": "3.1",
    "rc": "cbr",
    "forced-idr": "1",
}


def probe_nvenc_h264() -> bool:
    """Return True if FFmpeg `h264_nvenc` initializes and encodes a frame on this GPU."""
    global _NVENC_PROBED
    if _NVENC_PROBED is not None:
        return _NVENC_PROBED
    ctx = None
    try:
        import fractions
        import av  # type: ignore[import-not-found]

        if "h264_nvenc" not in getattr(av, "codecs_available", set()):
            _NVENC_PROBED = False
            return False
        ctx = av.CodecContext.create("h264_nvenc", "w")
        ctx.width = 256
        ctx.height = 256
        ctx.pix_fmt = "yuv420p"
        ctx.bit_rate = 500_000
        ctx.framerate = fractions.Fraction(25, 1)
        ctx.time_base = fractions.Fraction(1, 25)
        ctx.max_b_frames = 0
        ctx.options = dict(_NVENC_OPTIONS)
        ctx.open()
        frame = av.VideoFrame.from_ndarray(
            np.zeros((256, 256, 3), dtype=np.uint8), format="rgb24"
        ).reformat(format="yuv420p")
        frame.pts = 0
        frame.pict_type = av.video.frame.PictureType.I
        pkts = list(ctx.encode(frame))
        _NVENC_PROBED = len(pkts) > 0
    except Exception as exc:
        logger.debug("h264_nvenc probe unavailable; falling back to libx264: %s", exc)
        _NVENC_PROBED = False
    finally:
        # PyAV VideoCodecContext frees its underlying AVCodecContext on refcount-0 (no .close()).
        ctx = None
    return _NVENC_PROBED


def install_nvenc_h264_encoder() -> str:
    """Upgrade `aiortc`'s H264Encoder to use `h264_nvenc` when verified on CUDA, else `libx264`."""
    global _NVENC_PATCHED
    if not is_webrtc_available():
        return "unavailable"
    if not probe_nvenc_h264():
        return "libx264"
    if _NVENC_PATCHED:
        return "h264_nvenc"

    import fractions
    import av  # type: ignore[import-not-found]
    import aiortc.codecs.h264 as h264_mod  # type: ignore[import-not-found]

    orig_encode_frame = h264_mod.H264Encoder._encode_frame

    def _nvenc_encode_frame(self: Any, frame: Any, force_keyframe: bool) -> Any:
        if getattr(self, "_nvenc_disabled", False):
            return orig_encode_frame(self, frame, force_keyframe)

        if self.codec and (
            frame.width != self.codec.width
            or frame.height != self.codec.height
            or abs(self.target_bitrate - self.codec.bit_rate) / max(1, self.codec.bit_rate) > 0.1
        ):
            self.reset()

        frame.pict_type = (
            av.video.frame.PictureType.I if force_keyframe else av.video.frame.PictureType.NONE
        )

        if self.codec is None:
            try:
                ctx = av.CodecContext.create("h264_nvenc", "w")
                ctx.width = frame.width
                ctx.height = frame.height
                ctx.bit_rate = self.target_bitrate
                ctx.pix_fmt = "yuv420p"
                ctx.framerate = fractions.Fraction(h264_mod.MAX_FRAME_RATE, 1)
                ctx.time_base = fractions.Fraction(1, h264_mod.MAX_FRAME_RATE)
                ctx.max_b_frames = 0
                ctx.options = dict(_NVENC_OPTIONS)
                ctx.open()
                self.codec = ctx
            except Exception as exc:
                logger.warning("h264_nvenc init failed at runtime; falling back to libx264: %s", exc)
                self._nvenc_disabled = True
                self.codec = None
                return orig_encode_frame(self, frame, force_keyframe)

        try:
            if getattr(getattr(frame, "format", None), "name", None) != "yuv420p":
                orig_pts = frame.pts
                orig_tb = frame.time_base
                orig_pict = frame.pict_type
                frame = frame.reformat(format="yuv420p")
                frame.pts = orig_pts
                frame.time_base = orig_tb
                frame.pict_type = orig_pict
            data_to_send = b""
            for package in self.codec.encode(frame):
                data_to_send += bytes(package)
            if data_to_send:
                return self._split_bitstream(data_to_send)
            return iter(())
        except Exception as exc:
            logger.warning("h264_nvenc encode error; falling back to libx264: %s", exc)
            self._nvenc_disabled = True
            self.codec = None
            return orig_encode_frame(self, frame, force_keyframe)

    h264_mod.H264Encoder._encode_frame = _nvenc_encode_frame  # type: ignore[method-assign]
    _NVENC_PATCHED = True
    logger.info("WebRTC video encoder configured: h264_nvenc (zero-delay RTX NVENC)")
    return "h264_nvenc"


def is_webrtc_available() -> bool:
    """Return True if optional `aiortc` and `av` packages are importable."""
    try:
        import aiortc  # noqa: F401  # type: ignore[import-not-found]
        import av  # noqa: F401  # type: ignore[import-not-found]

        return True
    except ImportError:
        return False


class MediaSyncBridge:
    """Session-scoped A/V ring locking WebRTC video frames to the 48 kHz Opus audio clock.

    Pure Python/NumPy so timing, resampling, and instant barge-in flush can be tested
    without requiring `aiortc` or `av` installed.
    """

    def __init__(
        self,
        *,
        target_fps: int = 25,
        default_size: tuple[int, int] = (432, 768),
        default_sample_rate: int = 24000,
    ) -> None:
        self.target_fps = max(5, target_fps)
        self._default_sample_rate = max(8000, int(default_sample_rate))
        self._audio_queue: deque[np.ndarray] = deque()
        self._audio_remainder = np.zeros(0, dtype=np.int16)
        self._video_queue: deque[tuple[float, np.ndarray]] = deque()
        self._settle_queue: deque[np.ndarray] = deque()
        self._active_turn_id: str | None = None
        self._aborted_turns = BoundedIdSet(256)
        self._audio_clock_ms: float = 0.0
        self._last_playback_end_s: float = 0.0
        self._duck_gain: float = 1.0
        self._target_duck_gain: float = 1.0
        self._audio_resampler: Any = None
        self._audio_resampler_src_rate: int = 0
        self._prev_resample_sample: float | None = None
        # Called as `(turn_id, metric field, time.perf_counter())` when a turn's first spoken
        # frame is pulled by the video track and when its audio has all been sent.
        self.on_turn_event: Callable[[str, str, float], None] | None = None
        self._first_frame_sent_turn: str | None = None
        self._final_queued_turn: str | None = None

        w, h = default_size
        self._fallback_rgb = np.full((h, w, 3), 18, dtype=np.uint8)
        self._last_idle_rgb: np.ndarray | None = None
        self._last_idle_b64: str | None = None
        self._last_spoken_rgb: np.ndarray | None = None
        self._last_displayed_rgb: np.ndarray | None = None
        self._idle_clip_frames: list[np.ndarray] = []
        self._idle_clip_pose_key: str = ""
        self._idle_clip_ping_pong: bool = True
        self._idle_clip_idx: int = 0
        self._in_speech_visual: bool = False
        self._crossfade_from_rgb: np.ndarray | None = None
        self._crossfade_step: int = 0
        self._crossfade_total: int = 0
        self._to_idle_crossfade_frames: int = 6
        self._to_speech_crossfade_frames: int = 3

    @property
    def has_idle_clip(self) -> bool:
        return bool(self._idle_clip_frames)

    @classmethod
    def decode_idle_clip_frames(cls, clip: RenderedIdleClipEvent) -> list[np.ndarray]:
        """Decode all JPEG frames in an idle clip (safe to run in a worker thread)."""
        decoded: list[np.ndarray] = []
        for b64 in clip.frames_b64:
            rgb = cls._decode_jpeg_rgb(b64)
            if rgb is not None:
                decoded.append(rgb)
        return decoded

    def set_idle_clip_decoded(
        self, *, pose_key: str, ping_pong: bool, frames: list[np.ndarray]
    ) -> None:
        """Install already-decoded idle clip frames onto the bridge in O(1)."""
        if not frames:
            self._idle_clip_frames.clear()
            self._idle_clip_pose_key = ""
            self._idle_clip_idx = 0
            return
        if pose_key and pose_key == self._idle_clip_pose_key and self._idle_clip_frames:
            return
        self._idle_clip_frames = list(frames)
        self._idle_clip_pose_key = pose_key
        self._idle_clip_ping_pong = bool(ping_pong)
        self._idle_clip_idx = 0

    def set_idle_clip(self, clip: RenderedIdleClipEvent | None) -> None:
        """Install or clear the pre-baked idle animation clip decoded once into RAM."""
        if clip is None or not clip.frames_b64:
            self.set_idle_clip_decoded(pose_key="", ping_pong=True, frames=[])
            return
        if clip.pose_key and clip.pose_key == self._idle_clip_pose_key and self._idle_clip_frames:
            return
        decoded = self.decode_idle_clip_frames(clip)
        self.set_idle_clip_decoded(
            pose_key=clip.pose_key, ping_pong=bool(clip.ping_pong), frames=decoded
        )

    def _next_idle_clip_rgb(self) -> np.ndarray:
        n = len(self._idle_clip_frames)
        if n <= 1:
            return self._idle_clip_frames[0]
        if self._idle_clip_ping_pong:
            period = 2 * (n - 1)
            pos = self._idle_clip_idx % period
            frame_i = pos if pos < n else period - pos
        else:
            frame_i = self._idle_clip_idx % n
        self._idle_clip_idx += 1
        return self._idle_clip_frames[frame_i]

    @staticmethod
    def _blend_rgb(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
        if a.shape != b.shape:
            return b
        blended = (1.0 - alpha) * a.astype(np.float32) + alpha * b.astype(np.float32)
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)

    def _apply_crossfade(self, target_rgb: np.ndarray) -> np.ndarray:
        if self._crossfade_from_rgb is None or self._crossfade_total <= 0:
            return target_rgb
        alpha = float(self._crossfade_step + 1) / float(self._crossfade_total + 1)
        out = self._blend_rgb(self._crossfade_from_rgb, target_rgb, alpha)
        self._crossfade_step += 1
        if self._crossfade_step >= self._crossfade_total:
            self._crossfade_from_rgb = None
            self._crossfade_step = 0
            self._crossfade_total = 0
        return out

    @property
    def audio_clock_ms(self) -> float:
        return self._audio_clock_ms

    @property
    def active_turn_id(self) -> str | None:
        """Turn whose audio the clock currently measures (None between turns)."""
        return self._active_turn_id

    @property
    def queued_audio_packets(self) -> int:
        return len(self._audio_queue)

    @property
    def queued_video_frames(self) -> int:
        return len(self._video_queue)

    def is_playing(self, *, grace_ms: int = 750) -> bool:
        """True while speaker audio is queued or within `grace_ms` of the last played packet."""
        if self._audio_queue:
            return True
        if self._last_playback_end_s <= 0.0:
            return False
        return (time.monotonic() - self._last_playback_end_s) * 1000.0 < grace_ms

    @staticmethod
    def _decode_jpeg_rgb(jpeg_b64: str) -> np.ndarray | None:
        if not jpeg_b64:
            return None
        raw = base64.b64decode(jpeg_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        # H.264 YUV420P requires even width and height
        h, w = arr.shape[:2]
        eh, ew = h - (h % 2), w - (w % 2)
        if eh != h or ew != w:
            arr = arr[:eh, :ew, :]
        return np.ascontiguousarray(arr)

    def _reset_audio_resampler(self) -> None:
        self._audio_resampler = None
        self._audio_resampler_src_rate = 0
        self._prev_resample_sample = None

    def _resample_stream_pcm16(
        self, raw_pcm: bytes, src_rate: int, *, flush: bool = False
    ) -> np.ndarray:
        """Stateful 24 kHz -> 48 kHz streaming resampler (zero 40 ms boundary clicks)."""
        if src_rate <= 0:
            src_rate = 24000
        if src_rate == _WEBRTC_AUDIO_SR:
            if not raw_pcm:
                return np.zeros(0, dtype=np.int16)
            return np.frombuffer(raw_pcm, dtype="<i2").astype(np.int16, copy=True)

        # Prefer stateful FFmpeg libswresample via PyAV when available (polyphase FIR, zero aliasing)
        try:
            import av  # type: ignore[import-not-found]

            if self._audio_resampler is None or self._audio_resampler_src_rate != src_rate:
                self._audio_resampler = av.AudioResampler(
                    format="s16", layout="mono", rate=_WEBRTC_AUDIO_SR
                )
                self._audio_resampler_src_rate = src_rate

            out_parts: list[np.ndarray] = []
            if raw_pcm:
                samples = np.frombuffer(raw_pcm, dtype="<i2")
                if len(samples) > 0:
                    frame = av.AudioFrame.from_ndarray(
                        samples.reshape(1, -1), format="s16", layout="mono"
                    )
                    frame.sample_rate = src_rate
                    for resampled in self._audio_resampler.resample(frame):
                        out_parts.append(resampled.to_ndarray().reshape(-1).astype(np.int16))
            if flush and self._audio_resampler is not None:
                for resampled in self._audio_resampler.resample(None):
                    out_parts.append(resampled.to_ndarray().reshape(-1).astype(np.int16))
                self._audio_resampler = None
            return np.concatenate(out_parts) if out_parts else np.zeros(0, dtype=np.int16)
        except ImportError:
            pass

        if not raw_pcm:
            return np.zeros(0, dtype=np.int16)
        samples_f = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float64)
        if len(samples_f) == 0:
            return np.zeros(0, dtype=np.int16)
        ratio = _WEBRTC_AUDIO_SR / float(src_rate)
        out_len = max(1, int(round(len(samples_f) * ratio)))
        if self._prev_resample_sample is not None:
            # Bridge previous frame's tail sample to eliminate 25 Hz step discontinuities
            extended = np.concatenate([[self._prev_resample_sample], samples_f])
            src_x = np.arange(len(extended), dtype=np.float64)
            dst_x = np.linspace(1.0 / ratio, len(samples_f), num=out_len, endpoint=True)
            interp = np.interp(dst_x, src_x, extended)
        else:
            interp = resample_pcm16_mono(raw_pcm, src_rate, _WEBRTC_AUDIO_SR).astype(np.float64)
        self._prev_resample_sample = float(samples_f[-1])
        return np.clip(np.round(interp), -32768, 32767).astype(np.int16)

    def push_frame(self, frame: RenderedFrameEvent) -> None:
        """Ingest one `RenderedFrameEvent` from the 4090 renderer into the A/V sync queues."""
        if frame.is_idle:
            if frame.jpeg_b64 and frame.jpeg_b64 != self._last_idle_b64:
                rgb = self._decode_jpeg_rgb(frame.jpeg_b64)
                if rgb is not None:
                    self._last_idle_rgb = rgb
                    self._last_idle_b64 = frame.jpeg_b64
            return

        if frame.turn_id in self._aborted_turns:
            return

        if frame.is_settle:
            # Visual-only mouth-closing tail: flush any remaining real speech audio + FIR
            # resampler delay once on arrival, never enqueue silence, and never extend clocks.
            if len(self._audio_remainder) > 0 or self._audio_resampler is not None:
                tail_48k = (
                    self._resample_stream_pcm16(
                        b"", frame.sample_rate or self._default_sample_rate, flush=True
                    )
                    if self._audio_resampler is not None
                    else np.zeros(0, dtype=np.int16)
                )
                merged_tail = (
                    np.concatenate([self._audio_remainder, tail_48k])
                    if len(self._audio_remainder) and len(tail_48k)
                    else (self._audio_remainder if len(self._audio_remainder) else tail_48k)
                )
                offset = 0
                while offset + _WEBRTC_SAMPLES_PER_FRAME <= len(merged_tail):
                    self._audio_queue.append(
                        merged_tail[offset : offset + _WEBRTC_SAMPLES_PER_FRAME].copy()
                    )
                    offset += _WEBRTC_SAMPLES_PER_FRAME
                rem = merged_tail[offset:]
                if len(rem) > 0:
                    pad = np.zeros(_WEBRTC_SAMPLES_PER_FRAME - len(rem), dtype=np.int16)
                    self._audio_queue.append(np.concatenate([rem, pad]))
                self._audio_remainder = np.zeros(0, dtype=np.int16)
                self._reset_audio_resampler()
            rgb = self._decode_jpeg_rgb(frame.jpeg_b64)
            if rgb is not None and len(self._settle_queue) < 24:
                self._settle_queue.append(rgb)
            if frame.is_turn_final:
                # With settle frames (FlashHead's default) the turn ends on one, not on speech.
                self._final_queued_turn = frame.turn_id
            return

        rgb = self._decode_jpeg_rgb(frame.jpeg_b64)

        if frame.turn_id != self._active_turn_id:
            self._active_turn_id = frame.turn_id
            self._audio_queue.clear()
            self._audio_remainder = np.zeros(0, dtype=np.int16)
            self._video_queue.clear()
            self._settle_queue.clear()
            self._audio_clock_ms = 0.0
            self._last_spoken_rgb = None
            self._reset_audio_resampler()

        if rgb is not None:
            self._video_queue.append((float(frame.pts_ms), rgb))

        raw_pcm = base64.b64decode(frame.pcm16_b64) if frame.pcm16_b64 else b""
        if raw_pcm or frame.is_turn_final:
            pcm_48k = self._resample_stream_pcm16(
                raw_pcm,
                frame.sample_rate or self._default_sample_rate,
                flush=frame.is_turn_final,
            )
            if len(pcm_48k):
                merged = (
                    np.concatenate([self._audio_remainder, pcm_48k])
                    if len(self._audio_remainder)
                    else pcm_48k
                )
                offset = 0
                while offset + _WEBRTC_SAMPLES_PER_FRAME <= len(merged):
                    self._audio_queue.append(
                        merged[offset : offset + _WEBRTC_SAMPLES_PER_FRAME].copy()
                    )
                    offset += _WEBRTC_SAMPLES_PER_FRAME
                self._audio_remainder = merged[offset:].copy()

        if frame.is_turn_final:
            if len(self._audio_remainder) > 0:
                pad = np.zeros(
                    _WEBRTC_SAMPLES_PER_FRAME - len(self._audio_remainder), dtype=np.int16
                )
                self._audio_queue.append(np.concatenate([self._audio_remainder, pad]))
                self._audio_remainder = np.zeros(0, dtype=np.int16)
            self._reset_audio_resampler()
            self._final_queued_turn = frame.turn_id

    def _report_turn_event(self, turn_id: str, field: str) -> None:
        if self.on_turn_event is None:
            return
        try:
            self.on_turn_event(turn_id, field, time.perf_counter())
        except Exception:
            logger.exception("Turn timing callback failed for %s", field)

    def set_duck_gain(self, gain: float) -> None:
        """Set target playback gain for 2-stage Soft-Duck (ramped smoothly per 20 ms packet)."""
        self._target_duck_gain = max(0.05, min(1.0, float(gain)))

    def abort(self, turn_id: str | None = None) -> None:
        """Flush queued audio & video immediately so WebRTC silences within 20 ms."""
        effective_turn_id = turn_id or self._active_turn_id
        if effective_turn_id:
            self._aborted_turns.add(effective_turn_id)
        self._audio_queue.clear()
        self._audio_remainder = np.zeros(0, dtype=np.int16)
        self._video_queue.clear()
        self._settle_queue.clear()
        self._active_turn_id = None
        self._final_queued_turn = None
        self._last_spoken_rgb = None
        self._audio_clock_ms = 0.0
        self._duck_gain = 1.0
        self._target_duck_gain = 1.0
        self._reset_audio_resampler()
        self._in_speech_visual = False
        if self._idle_clip_frames and self._last_displayed_rgb is not None:
            self._idle_clip_idx = 0
            self._crossfade_from_rgb = self._last_displayed_rgb
            self._crossfade_step = 0
            self._crossfade_total = self._to_idle_crossfade_frames
        else:
            self._crossfade_from_rgb = None
            self._crossfade_step = 0
            self._crossfade_total = 0

    def pop_audio_20ms(self) -> tuple[np.ndarray, bool]:
        """Return `(960-sample 48 kHz int16 packet, is_speaking)` and advance audio clock."""
        if self._audio_queue:
            pkt = self._audio_queue.popleft()
            self._audio_clock_ms += float(_WEBRTC_FRAME_MS)
            self._last_playback_end_s = time.monotonic()
            if self._duck_gain != 1.0 or self._target_duck_gain != 1.0:
                ramp = np.linspace(self._duck_gain, self._target_duck_gain, len(pkt), dtype=np.float32)
                pkt = np.clip(np.round(pkt.astype(np.float32) * ramp), -32768, 32767).astype(np.int16)
                self._duck_gain = self._target_duck_gain
            return pkt, True
        final_turn = self._final_queued_turn
        if final_turn is not None and final_turn == self._active_turn_id:
            # The turn's last audio packet went out on the previous call.
            self._final_queued_turn = None
            self._report_turn_event(final_turn, "delivery_playback_end_ms")
        return np.zeros(_WEBRTC_SAMPLES_PER_FRAME, dtype=np.int16), False

    def pop_video_rgb(self) -> np.ndarray:
        """Return the RGB video frame aligned to `audio_clock_ms` (or idle frame when quiet)."""
        while self._video_queue and self._video_queue[0][0] <= self._audio_clock_ms + 25.0:
            _, rgb = self._video_queue.popleft()
            self._last_spoken_rgb = rgb
            turn_id = self._active_turn_id
            if turn_id is not None and self._first_frame_sent_turn != turn_id:
                # Queues are cleared on every turn change, so a queued frame is this turn's.
                self._first_frame_sent_turn = turn_id
                self._report_turn_event(turn_id, "delivery_first_frame_ms")

        if self._audio_queue or self._video_queue:
            if self._last_spoken_rgb is not None:
                if not self._in_speech_visual:
                    self._in_speech_visual = True
                    if self._idle_clip_frames and self._last_displayed_rgb is not None:
                        self._crossfade_from_rgb = self._last_displayed_rgb
                        self._crossfade_step = 0
                        self._crossfade_total = self._to_speech_crossfade_frames
                out = self._apply_crossfade(self._last_spoken_rgb)
                self._last_displayed_rgb = out
                return out
        elif self._settle_queue:
            rgb = self._settle_queue.popleft()
            self._in_speech_visual = True
            out = self._apply_crossfade(rgb)
            self._last_displayed_rgb = out
            return out
        else:
            self._last_spoken_rgb = None
            if self._in_speech_visual:
                self._in_speech_visual = False
                if self._idle_clip_frames and self._last_displayed_rgb is not None:
                    self._idle_clip_idx = 0
                    self._crossfade_from_rgb = self._last_displayed_rgb
                    self._crossfade_step = 0
                    self._crossfade_total = self._to_idle_crossfade_frames

        if self._idle_clip_frames:
            target = self._next_idle_clip_rgb()
            out = self._apply_crossfade(target)
            self._last_displayed_rgb = out
            return out
        if self._last_idle_rgb is not None:
            out = self._apply_crossfade(self._last_idle_rgb)
            self._last_displayed_rgb = out
            return out
        return self._fallback_rgb


class WebRTCManager:
    """Manages per-session `aiortc` PeerConnections for browser <-> orchestrator media."""

    def __init__(self) -> None:
        self._pcs: dict[str, Any] = {}
        self._mic_tasks: dict[str, list[asyncio.Task[None]]] = {}

    @property
    def available(self) -> bool:
        return is_webrtc_available()

    @property
    def video_encoder_name(self) -> str:
        if not self.available:
            return "unavailable"
        return "h264_nvenc" if probe_nvenc_h264() else "libx264"

    async def handle_offer(
        self,
        *,
        session_id: str,
        sdp: str,
        offer_type: str,
        bridge: MediaSyncBridge,
        on_mic_pcm16: MicCallback,
        ice_servers: list[dict[str, Any]] | None = None,
        on_connected: Callable[[], None] | None = None,
        on_disconnected: Callable[[], None] | None = None,
    ) -> dict[str, str]:
        if not self.available:
            raise RuntimeError(
                "WebRTC transport requires optional packages `aiortc` and `av`. "
                "Install with `uv sync --extra webrtc`."
            )

        import av  # type: ignore[import-not-found]
        from aiortc import (  # type: ignore[import-not-found]
            MediaStreamTrack,
            RTCConfiguration,
            RTCIceServer,
            RTCPeerConnection,
            RTCRtpSender,
            RTCSessionDescription,
        )

        encoder_name = install_nvenc_h264_encoder()

        class AvatarAudioTrack(MediaStreamTrack):
            kind = "audio"

            def __init__(self, sync_bridge: MediaSyncBridge) -> None:
                super().__init__()
                self._bridge = sync_bridge
                self._samples_sent = 0
                self._start_t: float | None = None

            async def recv(self) -> Any:
                if self._start_t is None:
                    self._start_t = time.monotonic()
                else:
                    target_t = self._start_t + (self._samples_sent / float(_WEBRTC_AUDIO_SR))
                    delay = target_t - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)

                pkt, _ = self._bridge.pop_audio_20ms()
                frame = av.AudioFrame.from_ndarray(
                    pkt.reshape(1, -1), format="s16", layout="mono"
                )
                frame.sample_rate = _WEBRTC_AUDIO_SR
                frame.pts = self._samples_sent
                frame.time_base = Fraction(1, _WEBRTC_AUDIO_SR)
                self._samples_sent += len(pkt)
                return frame

        class AvatarVideoTrack(MediaStreamTrack):
            kind = "video"

            def __init__(self, sync_bridge: MediaSyncBridge) -> None:
                super().__init__()
                self._bridge = sync_bridge
                self._fps = sync_bridge.target_fps
                self._frame_idx = 0
                self._start_t: float | None = None

            async def recv(self) -> Any:
                if self._start_t is None:
                    self._start_t = time.monotonic()
                else:
                    target_t = self._start_t + (self._frame_idx / float(self._fps))
                    delay = target_t - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)

                rgb = self._bridge.pop_video_rgb()
                vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
                    format="yuv420p"
                )
                vframe.pts = int(round((self._frame_idx / float(self._fps)) * 90000.0))
                vframe.time_base = Fraction(1, 90000)
                self._frame_idx += 1
                return vframe

        # Replace any existing connection for this session
        await self.close_session(session_id)

        # LAN host candidates by default (avoids 3-5s external STUN stall when ice_servers=[])
        rtc_ice = [
            RTCIceServer(**srv) if isinstance(srv, dict) else srv
            for srv in (ice_servers or [])
        ]
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=rtc_ice))
        self._pcs[session_id] = pc
        self._mic_tasks[session_id] = []

        @pc.on("track")
        def on_track(track: Any) -> None:
            if track.kind != "audio":
                return

            async def _consume_mic() -> None:
                resampler = av.AudioResampler(
                    format="s16", layout="mono", rate=_VAD_AUDIO_SR
                )
                try:
                    while True:
                        in_frame = await track.recv()
                        for out_frame in resampler.resample(in_frame):
                            arr = out_frame.to_ndarray()
                            pcm16 = np.asarray(arr, dtype="<i2").tobytes()
                            if pcm16:
                                await on_mic_pcm16(pcm16)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("WebRTC mic consumer ended session=%s: %s", session_id, exc)
                    return

            self._mic_tasks.setdefault(session_id, []).append(asyncio.create_task(_consume_mic()))

        @pc.on("connectionstatechange")
        async def on_state_change() -> None:
            if self._pcs.get(session_id) is not pc:
                return
            state = pc.connectionState
            logger.info("WebRTC connection state session=%s state=%s", session_id, state)
            if state == "connected":
                if on_connected is not None:
                    on_connected()
            elif state in ("failed", "closed", "disconnected"):
                if on_disconnected is not None:
                    on_disconnected()
                if state in ("failed", "closed"):
                    await self.close_session(session_id)

        try:
            # Apply remote SDP first so aiortc binds tracks onto the browser's exact m-lines
            await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=offer_type))
            pc.addTrack(AvatarAudioTrack(bridge))
            pc.addTrack(AvatarVideoTrack(bridge))
            if encoder_name == "h264_nvenc":
                try:
                    caps = RTCRtpSender.getCapabilities("video").codecs
                    h264_first = [c for c in caps if c.mimeType.lower() == "video/h264"] + [
                        c for c in caps if c.mimeType.lower() != "video/h264"
                    ]
                    for transceiver in pc.getTransceivers():
                        if transceiver.kind == "video" and h264_first:
                            transceiver.setCodecPreferences(h264_first)
                except Exception as exc:
                    logger.debug("WebRTC H264 codec preference skipped: %s", exc)
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)

            # Wait briefly for LAN host ICE gathering to complete (non-trickle SDP answer)
            deadline = time.monotonic() + 2.0
            while pc.iceGatheringState != "complete" and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

            return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
        except BaseException:
            await self.close_session(session_id)
            raise

    async def close_session(self, session_id: str) -> None:
        for task in self._mic_tasks.pop(session_id, []):
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        pc = self._pcs.pop(session_id, None)
        if pc is not None:
            try:
                await pc.close()
            except Exception:
                pass

    async def aclose(self) -> None:
        for sid in list(self._pcs.keys()):
            await self.close_session(sid)
