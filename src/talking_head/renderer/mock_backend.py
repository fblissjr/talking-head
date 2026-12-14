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
import hashlib
import io
import math
import time
from collections import OrderedDict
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
    PACE_REALTIME: bool = True

    def __init__(
        self,
        *,
        target_fps: int = 25,
        jpeg_quality: int = 80,
        show_inpaint_box: bool = False,
        pace_realtime: bool | None = None,
    ) -> None:
        self._fps = max(5, target_fps)
        self._jpeg_quality = jpeg_quality
        self._pace_realtime = self.PACE_REALTIME if pace_realtime is None else pace_realtime
        self._portrait: Image.Image | None = None
        self._persona_id: str = "dirk"
        self._show_inpaint_box: bool = show_inpaint_box
        self._aborted: set[str] = set()
        self._turn_pts_ms: dict[str, float] = {}
        self._poses: OrderedDict[str, tuple[str, Image.Image | None]] = OrderedDict()
        self._pinned_pose_counts: dict[str, int] = {}
        self._active_pose_key: str | None = None
        self._max_poses: int = 32
        # The procedural startup face, kept so unconfigured connections never borrow the
        # pose another connection configured last.
        self._default_key = f"{self._persona_id}:procedural"
        self._store_pose(self._default_key, self._persona_id, None)
        self.pin_pose_key(self._default_key)

    def pin_pose_key(self, pose_key: str) -> None:
        if pose_key:
            self._pinned_pose_counts[pose_key] = self._pinned_pose_counts.get(pose_key, 0) + 1

    def unpin_pose_key(self, pose_key: str) -> None:
        if not pose_key:
            return
        cur = self._pinned_pose_counts.get(pose_key, 0)
        if cur <= 1:
            self._pinned_pose_counts.pop(pose_key, None)
        else:
            self._pinned_pose_counts[pose_key] = cur - 1

    def _store_pose(self, key: str, persona_id: str, portrait: Image.Image | None) -> None:
        if key in self._poses:
            self._poses.move_to_end(key)
        self._poses[key] = (persona_id, portrait)
        if len(self._poses) > self._max_poses:
            for cand in list(self._poses.keys()):
                if cand != key and self._pinned_pose_counts.get(cand, 0) <= 0:
                    del self._poses[cand]
                    if len(self._poses) <= self._max_poses:
                        break

    def default_pose_key(self) -> str | None:
        return self._default_key

    def _resolve_pose(self, pose_key: str | None) -> tuple[str, Image.Image | None]:
        if pose_key and pose_key in self._poses:
            return self._poses[pose_key]
        return self._persona_id, self._portrait

    async def warmup(self) -> None:
        return None

    async def configure(
        self,
        *,
        portrait_b64: str | None = None,
        persona_id: str | None = None,
        show_inpaint_box: bool | None = None,
    ) -> str | None:
        if show_inpaint_box is not None:
            self._show_inpaint_box = bool(show_inpaint_box)
        if portrait_b64 is None and persona_id is None:
            return None

        pid = persona_id or self._persona_id
        if portrait_b64 is not None:
            if not portrait_b64:
                portrait_img: Image.Image | None = None
            else:
                # Strip data URI prefix if present
                raw_b64 = portrait_b64.split(",", 1)[-1]
                raw = base64.b64decode(raw_b64)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                portrait_img = _fit_cover(img, _WIDTH, _HEIGHT)
        else:
            cached_portrait = next(
                (
                    img
                    for _k, (cached_pid, img) in reversed(self._poses.items())
                    if cached_pid == pid and img is not None
                ),
                None,
            )
            portrait_img = cached_portrait

        self._persona_id = pid
        self._portrait = portrait_img
        img_tag = (
            hashlib.sha256(portrait_img.tobytes()).hexdigest()[:16]
            if portrait_img is not None
            else "procedural"
        )
        key = f"{pid}:{img_tag}"
        self._store_pose(key, pid, portrait_img)
        self._active_pose_key = key
        return key

    async def abort(self, turn_id: str, *, pose_key: str | None = None) -> None:
        self._aborted.add(turn_id)
        self._turn_pts_ms.pop(turn_id, None)

    async def render_idle_frame(
        self, frame_index: int, *, pose_key: str | None = None
    ) -> RenderedFrameEvent:
        t0 = time.perf_counter()
        phase = frame_index * 0.25
        blink = (frame_index % 17) == 0
        pid, portrait = self._resolve_pose(pose_key)
        img, bbox = self._draw_frame(
            mouth_open=0.0,
            breath_phase=phase,
            blink=blink,
            speaking=False,
            persona_id=pid,
            portrait=portrait,
        )
        jpeg_b64 = _encode_jpeg_b64(img, self._jpeg_quality)
        render_ms = (time.perf_counter() - t0) * 1000.0
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            pts_ms=0.0,
            duration_ms=round(1000.0 / self._fps, 2),
            jpeg_b64=jpeg_b64,
            pcm16_b64="",
            sample_rate=24000,
            render_ms=round(render_ms, 2),
            fps=float(self._fps),
            vram_mb=0.0,
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
            inpaint_bbox=bbox if self._show_inpaint_box else None,
        )

    async def render_audio_chunk(
        self,
        *,
        turn_id: str,
        chunk_index: int,
        pcm16: bytes,
        sample_rate: int,
        text: str = "",
        is_final: bool = False,
        pose_key: str | None = None,
    ) -> AsyncIterator[RenderedFrameEvent]:
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) == 0:
            if is_final:
                pts_ms = self._turn_pts_ms.pop(turn_id, None)
                if pts_ms is not None and turn_id not in self._aborted:
                    frame_dur_ms = 1000.0 / float(self._fps)
                    pid, portrait = self._resolve_pose(pose_key)
                    img, bbox = self._draw_frame(
                        mouth_open=0.0,
                        breath_phase=(pts_ms / 1000.0) * 2.2,
                        blink=False,
                        speaking=False,
                        persona_id=pid,
                        portrait=portrait,
                    )
                    yield RenderedFrameEvent(
                        turn_id=turn_id,
                        chunk_index=chunk_index,
                        frame_index=0,
                        pts_ms=round(pts_ms, 2),
                        duration_ms=round(frame_dur_ms, 2),
                        jpeg_b64=_encode_jpeg_b64(img, self._jpeg_quality),
                        pcm16_b64="",
                        sample_rate=sample_rate,
                        render_ms=0.5,
                        fps=float(self._fps),
                        vram_mb=0.0,
                        backend=self.name,
                        is_idle=False,
                        is_settle=True,
                        is_chunk_final=True,
                        is_turn_final=True,
                        inpaint_bbox=bbox if self._show_inpaint_box else None,
                    )
            return

        samples_per_frame = max(1, int(round(sample_rate / self._fps)))
        num_frames = max(1, int(math.ceil(len(samples) / samples_per_frame)))
        frame_budget_s = 1.0 / self._fps
        pts_ms = self._turn_pts_ms.get(turn_id, 0.0)
        pid, portrait = self._resolve_pose(pose_key)

        for f_idx in range(num_frames):
            if turn_id in self._aborted:
                break
            t0 = time.perf_counter()
            start = f_idx * samples_per_frame
            end = min(len(samples), start + samples_per_frame)
            seg = samples[start:end]
            rms = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            mouth_open = min(1.0, rms * 8.5)
            phase = (pts_ms / 1000.0) * 2.2
            blink = ((chunk_index * 13 + f_idx) % 85) == 0

            img, bbox = self._draw_frame(
                mouth_open=mouth_open,
                breath_phase=phase,
                blink=blink,
                speaking=True,
                persona_id=pid,
                portrait=portrait,
            )
            jpeg_b64 = _encode_jpeg_b64(img, self._jpeg_quality)
            pcm_slice = pcm16[start * 2 : end * 2]
            dur_ms = (len(seg) / sample_rate) * 1000.0 if sample_rate > 0 else (frame_budget_s * 1000.0)
            render_ms = (time.perf_counter() - t0) * 1000.0
            eff_fps = min(240.0, 1000.0 / max(render_ms, 0.5))
            is_last_in_chunk = f_idx == num_frames - 1

            yield RenderedFrameEvent(
                turn_id=turn_id,
                chunk_index=chunk_index,
                frame_index=f_idx,
                pts_ms=round(pts_ms, 2),
                duration_ms=round(dur_ms, 2),
                jpeg_b64=jpeg_b64,
                pcm16_b64=base64.b64encode(pcm_slice).decode("ascii"),
                sample_rate=sample_rate,
                render_ms=round(render_ms, 2),
                fps=round(eff_fps, 1),
                vram_mb=0.0,
                backend=self.name,
                is_idle=False,
                is_chunk_final=is_last_in_chunk,
                is_turn_final=(is_final and is_last_in_chunk),
                inpaint_bbox=bbox if self._show_inpaint_box else None,
            )
            pts_ms += dur_ms
            if self._pace_realtime:
                # Pace gently close to real time without adding excess latency
                remaining = frame_budget_s - (time.perf_counter() - t0)
                if remaining > 0.002:
                    await asyncio.sleep(min(remaining, 0.025))
        if not self._pace_realtime:
            await asyncio.sleep(0)

        if is_final or turn_id in self._aborted:
            self._turn_pts_ms.pop(turn_id, None)
        else:
            self._turn_pts_ms[turn_id] = pts_ms

    def _draw_frame(
        self,
        *,
        mouth_open: float,
        breath_phase: float,
        blink: bool,
        speaking: bool,
        persona_id: str | None = None,
        portrait: Image.Image | None = None,
    ) -> tuple[Image.Image, list[int]]:
        pid = persona_id or self._persona_id
        img_portrait = portrait
        sway_y = int(round(math.sin(breath_phase) * 3.0))
        sway_x = int(round(math.cos(breath_phase * 0.6) * 2.0))
        cx = _WIDTH // 2 + sway_x
        cy = 305 + sway_y
        # Lower-face inpaint region (X-Ray debug overlay box)
        inpaint_bbox = [cx - 74, cy + 18, cx + 74, cy + 104]

        if img_portrait is not None:
            canvas = Image.new("RGB", (_WIDTH, _HEIGHT), (14, 16, 22))
            canvas.paste(img_portrait, (sway_x, sway_y))
            draw = ImageDraw.Draw(canvas, "RGBA")
            # Subtle audio-reactive lower-face pulse bar at bottom so mock lip-sync is unmistakable
            bar_w = int(60 + mouth_open * 240)
            y0 = _HEIGHT - 36
            color = (110, 231, 183, 210) if speaking else (148, 163, 184, 90)
            draw.rounded_rectangle(
                [_WIDTH // 2 - bar_w // 2, y0, _WIDTH // 2 + bar_w // 2, y0 + 8],
                radius=4,
                fill=color,
            )
            if self._show_inpaint_box:
                self._draw_inpaint_overlay(draw, inpaint_bbox)
            return canvas, inpaint_bbox

        # Procedural 9:16 stylized talking-head portrait (zero external assets required)
        palettes = {
            "dirk": ((22, 26, 34), (72, 110, 152), (226, 190, 162), (66, 74, 88)),
            "teacher": ((24, 38, 34), (48, 118, 108), (228, 194, 166), (42, 64, 92)),
            "interviewer": ((20, 28, 36), (62, 92, 118), (224, 186, 158), (74, 88, 104)),
            "babushka": ((30, 24, 21), (156, 122, 86), (225, 190, 162), (126, 134, 145)),
            "skeptic": ((17, 20, 28), (52, 61, 82), (218, 184, 156), (48, 56, 72)),
        }
        bg, accent, skin, coat = palettes.get(pid, palettes["teacher"])
        img = Image.new("RGB", (_WIDTH, _HEIGHT), bg)
        draw = ImageDraw.Draw(img, "RGBA")

        # Soft curtain/backdrop stripes (or classroom chalkboard rail for teacher)
        for x in range(0, _WIDTH, 36):
            shade = (bg[0] + 10, bg[1] + 10, bg[2] + 12, 110)
            draw.rectangle([x, 0, x + 16, _HEIGHT], fill=shade)
        if pid == "teacher":
            draw.rectangle([28, 52, _WIDTH - 28, 220], fill=(22, 52, 44, 190), outline=(146, 112, 72, 220), width=4)
        # Backlight window glow
        draw.ellipse([76, 40, _WIDTH - 76, 440], fill=(255, 245, 225, 26))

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
        if pid == "babushka":
            draw.ellipse([cx - 118, cy - 135, cx + 118, cy + 135], fill=(214, 198, 174))
            draw.ellipse([cx - 102, cy - 118, cx + 102, cy + 116], fill=accent)
        elif pid == "teacher":
            # Soft hair silhouette behind head
            draw.ellipse([cx - 102, cy - 126, cx + 102, cy + 118], fill=(64, 44, 34))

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
            if pid == "teacher":
                # Subtle teacher glasses frames
                draw.rounded_rectangle(
                    [ex - 24, ey - 15, ex + 24, ey + 15],
                    radius=8,
                    outline=(44, 48, 58, 220),
                    width=3,
                )
        if pid == "teacher":
            draw.line([(cx - 10, cy - 16), (cx + 10, cy - 16)], fill=(44, 48, 58, 220), width=3)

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

        if self._show_inpaint_box:
            self._draw_inpaint_overlay(draw, inpaint_bbox)

        return img, inpaint_bbox

    @staticmethod
    def _draw_inpaint_overlay(draw: ImageDraw.ImageDraw, bbox: list[int]) -> None:
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=(110, 231, 183, 240), fill=(110, 231, 183, 28), width=2)
        draw.rectangle([x1, max(0, y1 - 18), x1 + 148, y1], fill=(10, 14, 20, 210))
        draw.text((x1 + 5, max(1, y1 - 15)), "INPAINT MASK (MOUTH)", fill=(110, 231, 183, 255))
