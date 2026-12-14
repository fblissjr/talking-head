"""Track P4: Smart vision observer for KV-preserving attachment and proactive [PASS]."""

from __future__ import annotations

import base64
import time

import cv2
import numpy as np

from talking_head.interfaces import VisionDecision

VISION_MODES: tuple[str, ...] = ("off", "show_and_tell", "smart_kv", "proactive")


class SmartVisionObserver:
    """CPU-only 32x32 perceptual frame-diff gate and proactive scene detector.

    Modes:
      - ``off``: never attach camera frames.
      - ``show_and_tell``: attach the latest frame on every user turn.
      - ``smart_kv``: attach only when the 32x32 luminance frame-diff meets
        ``diff_threshold`` or ``heartbeat_s`` elapsed; otherwise omit the image
        so the LLM keeps KV-prefix hits intact across consecutive static turns.
      - ``proactive``: combines ``smart_kv`` attachment on user turns with
        ``observe_frame()`` scene-change detection for background proactive turns.
    """

    def __init__(
        self,
        *,
        diff_threshold: float = 0.06,
        heartbeat_s: float = 30.0,
        proactive_cooldown_s: float = 12.0,
        min_proactive_diff: float = 0.10,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.heartbeat_s = heartbeat_s
        self.proactive_cooldown_s = proactive_cooldown_s
        self.min_proactive_diff = min_proactive_diff

        self._last_sent_gray: np.ndarray | None = None
        self._last_sent_ts: float = 0.0
        self._last_proactive_gray: np.ndarray | None = None
        self._last_proactive_ts: float = 0.0

    def reset(self) -> None:
        """Clear frame baselines when conversation history resets or persona switches."""
        self._last_sent_gray = None
        self._last_sent_ts = 0.0
        self._last_proactive_gray = None
        self._last_proactive_ts = 0.0

    @staticmethod
    def _decode_tiny_gray(jpeg_b64: str) -> np.ndarray | None:
        """Decode base64/data-URL JPEG into a normalized 32x32 float32 grayscale grid."""
        if not jpeg_b64:
            return None
        payload = jpeg_b64.split(",", 1)[1] if "," in jpeg_b64 else jpeg_b64
        try:
            raw = base64.b64decode(payload, validate=False)
        except Exception:
            return None
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            return None
        tiny = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        return tiny.astype(np.float32) / 255.0

    @staticmethod
    def _frame_diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
        """Return normalized L1 difference in [0.0, 1.0]."""
        if a is None or b is None:
            return 1.0
        return float(np.mean(np.abs(a - b)))

    def observe_frame(
        self,
        jpeg_b64: str,
        *,
        mode: str,
        now: float | None = None,
    ) -> tuple[bool, float, str]:
        """Evaluate an incoming webcam frame for background proactive trigger.

        Establishes an initial baseline without speaking on the first valid frame,
        then triggers when L1 delta >= ``min_proactive_diff`` outside cooldown.
        """
        if mode != "proactive":
            return (False, 0.0, "mode_not_proactive")

        gray = self._decode_tiny_gray(jpeg_b64)
        if gray is None:
            return (False, 0.0, "decode_failed")

        ts = time.monotonic() if now is None else now
        if self._last_proactive_gray is None:
            self._last_proactive_gray = gray
            self._last_proactive_ts = ts
            return (False, 0.0, "proactive_baseline")

        if self._last_proactive_ts > 0.0 and (ts - self._last_proactive_ts) < self.proactive_cooldown_s:
            return (False, 0.0, "proactive_cooldown")

        diff = self._frame_diff(gray, self._last_proactive_gray)
        if diff >= self.min_proactive_diff:
            self._last_proactive_gray = gray
            self._last_proactive_ts = ts
            return (True, diff, f"scene_change:{diff:.3f}")

        return (False, diff, f"static_scene:{diff:.3f}")

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        vision_enabled: bool,
        mode: str = "smart",
        now: float | None = None,
    ) -> VisionDecision:
        """Decide whether to attach ``latest_jpeg_b64`` to the upcoming LLM turn."""
        norm_mode = "smart_kv" if mode == "smart" else mode
        if not vision_enabled or norm_mode == "off" or not latest_jpeg_b64:
            return VisionDecision(attach_image_b64=None, reason="vision_off")

        if norm_mode == "show_and_tell":
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason="show_and_tell")

        gray = self._decode_tiny_gray(latest_jpeg_b64)
        if gray is None:
            # Preserve synthetic test payloads or non-JPEG placeholders in unit tests.
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason="unparseable_passthrough")

        ts = time.monotonic() if now is None else now
        diff = self._frame_diff(gray, self._last_sent_gray)
        elapsed = (ts - self._last_sent_ts) if self._last_sent_ts > 0.0 else float("inf")

        if self._last_sent_gray is None:
            self._last_sent_gray = gray
            self._last_sent_ts = ts
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason="first_frame")

        if diff >= self.diff_threshold:
            self._last_sent_gray = gray
            self._last_sent_ts = ts
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason=f"diff:{diff:.3f}")

        if elapsed >= self.heartbeat_s:
            self._last_sent_gray = gray
            self._last_sent_ts = ts
            return VisionDecision(attach_image_b64=latest_jpeg_b64, reason=f"heartbeat:{elapsed:.1f}s")

        return VisionDecision(
            attach_image_b64=None,
            visual_summary="[Live camera cues: Camera frame unchanged from prior turn; rely on earlier visual context.]",
            reason=f"kv_reuse_unchanged:{diff:.3f}",
        )
