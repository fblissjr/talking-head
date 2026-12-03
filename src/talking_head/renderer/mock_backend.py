"""Zero-GPU audio-reactive avatar renderer for end-to-end testing & demos.

Supports two visual modes:
1. Uploaded portrait photo (e.g. a 9:16 portrait like Babushka): animates subtle
   idle breathing/head sway plus a clear audio-reactive lip/jaw displacement
   and live speech amplitude halo so you can immediately verify A/V sync.
2. Default procedural studio portrait (432x768, 9:16): stylized face with
   blinking eyes, audio-reactive jaw/mouth articulation, and breathing sway.
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import time
from typing import AsyncIterator

import numpy as np
from PIL import Image, ImageDraw

from talking_head.protocol import RenderedFrameEvent
from talking_head.renderer.base import AvatarBackend

_WIDTH = 432
_HEIGHT = 768


def _encode_jpeg_b64(img: Image.Image, quality: int) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    src_w, src_h = img.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


class MockAvatarBackend(AvatarBackend):
    name = "mock"

    def __init__(self, *, target_fps: int = 25, jpeg_quality: int = 80) -> None:
        self._fps = max(5, target_fps)
        self._jpeg_quality = jpeg_quality
        self._portrait: Image.Image | None = None
        self._persona_id: str = "babushka"
        self._aborted: set[str] = set()

    async def warmup(self) -> None:
        return None

    async def configure(
        self, *, portrait_b64: str | None = None, persona_id: str | None = None
    ) -> None:
        if persona_id:
            self._persona_id = persona_id
        if portrait_b64 is not None:
            if not portrait_b64:
                self._portrait = None
            else:
                # Strip data URI prefix if present
                raw_b64 = portrait_b64.split(",", 1)[-1]
                raw = base64.b64decode(raw_b64)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                self._portrait = _fit_cover(img, _WIDTH, _HEIGHT)

    async def abort(self, turn_id: str) -> None:
        self._aborted.add(turn_id)

    async def render_idle_frame(self, frame_index: int) -> RenderedFrameEvent:
        t0 = time.perf_counter()
        phase = frame_index * 0.25
        blink = (frame_index % 17) == 0
        img = self._draw_frame(mouth_open=0.0, breath_phase=phase, blink=blink, speaking=False)
        jpeg_b64 = _encode_jpeg_b64(img, self._jpeg_quality)
        render_ms = (time.perf_counter() - t0) * 1000.0
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            jpeg_b64=jpeg_b64,
            pcm16_b64="",
            sample_rate=24000,
            render_ms=round(render_ms, 2),
            fps=float(self._fps),
            vram_mb=0.0,
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
        )

    async def render_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
    ) -> AsyncIterator[RenderedFrameEvent]:
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) == 0:
            return

        samples_per_frame = max(1, int(round(sample_rate / self._fps)))
        num_frames = max(1, int(math.ceil(len(samples) / samples_per_frame)))
        frame_budget_s = 1.0 / self._fps

        for f_idx in range(num_frames):
            if turn_id in self._aborted:
                break
            t0 = time.perf_counter()
            start = f_idx * samples_per_frame
            end = min(len(samples), start + samples_per_frame)
            seg = samples[start:end]
            rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            mouth_open = min(1.0, rms * 8.5)
            phase = (chunk_index * num_frames + f_idx) / self._fps * 2.2
            blink = ((chunk_index * 13 + f_idx) % 85) == 0

            img = self._draw_frame(
                mouth_open=mouth_open,
                breath_phase=phase,
                blink=blink,
                speaking=True,
            )
            jpeg_b64 = _encode_jpeg_b64(img, self._jpeg_quality)
            pcm_slice = pcm16[start * 2 : end * 2]
            render_ms = (time.perf_counter() - t0) * 1000.0
            eff_fps = min(240.0, 1000.0 / max(render_ms, 0.5))

            yield RenderedFrameEvent(
                turn_id=turn_id,
                chunk_index=chunk_index,
                frame_index=f_idx,
                jpeg_b64=jpeg_b64,
                pcm16_b64=base64.b64encode(pcm_slice).decode("ascii"),
                sample_rate=sample_rate,
                render_ms=round(render_ms, 2),
                fps=round(eff_fps, 1),
                vram_mb=0.0,
                backend=self.name,
                is_idle=False,
                is_chunk_final=(f_idx == num_frames - 1),
            )
            # Pace gently close to real time without adding excess latency
            remaining = frame_budget_s - (time.perf_counter() - t0)
            if remaining > 0.002:
                await asyncio.sleep(min(remaining, 0.025))

    def _draw_frame(
        self, *, mouth_open: float, breath_phase: float, blink: bool, speaking: bool
    ) -> Image.Image:
        sway_y = int(round(math.sin(breath_phase) * 3.0))
        sway_x = int(round(math.cos(breath_phase * 0.6) * 2.0))

        if self._portrait is not None:
            canvas = Image.new("RGB", (_WIDTH, _HEIGHT), (14, 16, 22))
            canvas.paste(self._portrait, (sway_x, sway_y))
            draw = ImageDraw.Draw(canvas, "RGBA")
            # Subtle audio-reactive lower-face pulse bar at bottom so mock lip-sync is unmistakable
            bar_w = int(60 + mouth_open * 240)
            cx = _WIDTH // 2
            y0 = _HEIGHT - 36
            color = (110, 231, 183, 210) if speaking else (148, 163, 184, 90)
            draw.rounded_rectangle(
                [cx - bar_w // 2, y0, cx + bar_w // 2, y0 + 8],
                radius=4,
                fill=color,
            )
            return canvas

        # Procedural 9:16 stylized talking-head portrait (zero external assets required)
        palettes = {
            "babushka": ((30, 24, 21), (156, 122, 86), (225, 190, 162), (126, 134, 145)),
            "therapist": ((20, 28, 36), (62, 92, 118), (224, 186, 158), (74, 88, 104)),
            "skeptic": ((17, 20, 28), (52, 61, 82), (218, 184, 156), (48, 56, 72)),
        }
        bg, accent, skin, coat = palettes.get(self._persona_id, palettes["babushka"])
        img = Image.new("RGB", (_WIDTH, _HEIGHT), bg)
        draw = ImageDraw.Draw(img, "RGBA")

        # Soft curtain/backdrop stripes
        for x in range(0, _WIDTH, 36):
            shade = (bg[0] + 10, bg[1] + 10, bg[2] + 12, 110)
            draw.rectangle([x, 0, x + 16, _HEIGHT], fill=shade)
        # Backlight window glow
        draw.ellipse([76, 40, _WIDTH - 76, 440], fill=(255, 245, 225, 26))

        cx = _WIDTH // 2 + sway_x
        cy = 305 + sway_y

        # Shoulders / blazer
        draw.rounded_rectangle(
            [cx - 165, cy + 145, cx + 165, _HEIGHT + 30],
            radius=90,
            fill=coat,
        )
        # Scarf / collar accent
        draw.polygon(
            [(cx - 115, cy + 145), (cx + 115, cy + 145), (cx, cy + 310)],
            fill=accent,
        )

        # Headscarf hood if babushka
        if self._persona_id == "babushka":
            draw.ellipse([cx - 118, cy - 135, cx + 118, cy + 135], fill=(214, 198, 174))
            draw.ellipse([cx - 102, cy - 118, cx + 102, cy + 116], fill=accent)

        # Neck + head
        draw.rectangle([cx - 34, cy + 85, cx + 34, cy + 165], fill=skin)
        draw.ellipse([cx - 88, cy - 110, cx + 88, cy + 112], fill=skin)

        # Eyes + brows (subtle lift when speaking loudly)
        brow_lift = int(round(mouth_open * 6))
        for side in (-1, 1):
            ex = cx + side * 34
            ey = cy - 16
            draw.line(
                [(ex - 20, ey - 22 - brow_lift), (ex + 20, ey - 25 - brow_lift)],
                fill=(72, 54, 44),
                width=4,
            )
            if blink:
                draw.line([(ex - 16, ey), (ex + 16, ey)], fill=(54, 40, 34), width=4)
            else:
                draw.ellipse([ex - 16, ey - 10, ex + 16, ey + 10], fill=(248, 248, 246))
                draw.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=(56, 66, 74))
                draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=(16, 18, 22))

        # Nose
        draw.arc([cx - 12, cy - 4, cx + 12, cy + 28], start=20, end=160, fill=(176, 134, 108), width=3)

        # Audio-driven mouth
        jaw_h = int(4 + mouth_open * 34)
        mouth_w = int(28 + mouth_open * 10)
        my = cy + 52
        draw.ellipse(
            [cx - mouth_w, my - jaw_h // 2, cx + mouth_w, my + jaw_h],
            fill=(74, 28, 32),
            outline=(152, 78, 76),
            width=3,
        )
        if jaw_h > 14:
            draw.rounded_rectangle(
                [cx - mouth_w + 8, my - jaw_h // 2 + 2, cx + mouth_w - 8, my - jaw_h // 2 + 9],
                radius=3,
                fill=(238, 232, 224),
            )

        return img
