"""Vision-tower geometry helpers for patch-exact image and video-frame sizing.

Avoids server-side double resampling on dynamic-resolution VLMs such as Qwen4
(`patch_size=16`, `merge_size=2` -> `32 px` grid, `min_pixels=65536` = 64 tokens,
`temporal_patch_size=2`) and Gemma 4 (`48 px` grid).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps


@dataclass(frozen=True)
class VisionGeometry:
    """Derived or default patch-alignment geometry for the active VLM."""

    patch_align_px: int = 32
    min_pixels: int = 65536
    max_pixels: int = 16777216
    native_grid_px: int = 768
    temporal_patch_size: int = 2
    supports_system_media: bool = False
    supports_video: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_align_px": self.patch_align_px,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            "native_grid_px": self.native_grid_px,
            "temporal_patch_size": self.temporal_patch_size,
            "supports_system_media": self.supports_system_media,
            "supports_video": self.supports_video,
        }


def snap_dimensions_for_vision(
    width: int,
    height: int,
    *,
    max_tokens: int = 260,
    patch_align_px: int = 32,
    min_pixels: int = 65536,
    max_pixels: int | None = None,
    max_edge: int | None = None,
) -> tuple[int, int, int]:
    """Return `(target_w, target_h, est_tokens)` aligned to exact multiples of `patch_align_px`.

    Preserves the source aspect ratio, enforces the VLM's `min_pixels` floor (so the
    server's image processor never upscales and blurs tiny inputs), stays within
    `max_tokens`, `max_pixels`, and optional `max_edge`, and never requires a second resample on the server.
    """
    src_w = max(1, int(width))
    src_h = max(1, int(height))
    align = max(1, int(patch_align_px))
    token_budget = max(1, int(max_tokens))
    if max_pixels is not None and int(max_pixels) > 0:
        token_budget = min(token_budget, max(1, int(max_pixels) // (align * align)))
    pixel_floor = max(align * align, int(min_pixels))

    # Start from the tightest scale constraint: never upscale above source unless needed for min_pixels.
    target_area = min(src_w * src_h, token_budget * align * align)
    if target_area < pixel_floor:
        target_area = min(pixel_floor, max(pixel_floor, token_budget * align * align))

    scale = math.sqrt(target_area / float(src_w * src_h))
    if max_edge is not None and max_edge > 0:
        edge_cap = max(align, (int(max_edge) // align) * align)
        scale = min(scale, edge_cap / float(max(src_w, src_h)))

    gw = max(1, round((src_w * scale) / align))
    gh = max(1, round((src_h * scale) / align))

    if max_edge is not None and max_edge > 0:
        max_grid = max(1, int(max_edge) // align)
        gw = min(gw, max_grid)
        gh = min(gh, max_grid)

    # Trim grid down until within token_budget, preferring the axis that stays closest to aspect.
    aspect = src_w / float(src_h)
    while gw * gh > token_budget and (gw > 1 or gh > 1):
        if gw == 1:
            gh -= 1
        elif gh == 1:
            gw -= 1
        else:
            err_w = abs(((gw - 1) / float(gh)) - aspect)
            err_h = abs((gw / float(gh - 1)) - aspect)
            if err_w <= err_h:
                gw -= 1
            else:
                gh -= 1

    # Honor min_pixels floor if the token budget allows it (avoid server-side upscaling).
    min_tokens = math.ceil(pixel_floor / float(align * align))
    if min_tokens <= token_budget:
        max_grid = max(1, int(max_edge) // align) if (max_edge is not None and max_edge > 0) else 10**6
        while gw * gh < min_tokens:
            can_w = gw < max_grid and (gw + 1) * gh <= token_budget
            can_h = gh < max_grid and gw * (gh + 1) <= token_budget
            if not can_w and not can_h:
                break
            if can_w and not can_h:
                gw += 1
            elif can_h and not can_w:
                gh += 1
            else:
                err_w = abs(((gw + 1) / float(gh)) - aspect)
                err_h = abs((gw / float(gh + 1)) - aspect)
                if err_w <= err_h:
                    gw += 1
                else:
                    gh += 1

    return gw * align, gh * align, gw * gh


def strip_data_url_prefix(b64_or_data_url: str) -> str:
    """Return raw base64 payload without any `data:<mime>;base64,` prefix."""
    raw = (b64_or_data_url or "").strip()
    if "," in raw and raw.lower().startswith("data:"):
        return raw.split(",", 1)[1].strip()
    return raw


def prepare_aligned_jpeg_b64_with_meta(
    raw_or_b64: bytes | str,
    *,
    max_tokens: int = 144,
    patch_align_px: int = 32,
    min_pixels: int = 65536,
    max_pixels: int | None = None,
    max_edge: int | None = None,
    quality: int = 85,
) -> tuple[str, dict[str, Any]]:
    """Decode bytes/base64, EXIF-transpose, snap to `patch_align_px`, and encode clean JPEG.

    Zero-reencode fast path: when the input is already an unrotated RGB JPEG whose dimensions
    already equal the snapped `(tw, th)` target, returns the original JPEG bytes verbatim
    with zero double-JPEG generation loss (`passthrough=True`).

    Returns `(raw_b64, meta)` where `meta` contains `width`, `height`, `est_tokens`,
    `passthrough`, `resized`, `source_width`, `source_height`, and `patch_align_px`.
    """
    if isinstance(raw_or_b64, str):
        clean_b64 = strip_data_url_prefix(raw_or_b64)
        raw_bytes = base64.b64decode(clean_b64, validate=False)
    else:
        raw_bytes = bytes(raw_or_b64)
        clean_b64 = ""
    if not raw_bytes:
        raise ValueError("Empty image payload")

    align = max(1, int(patch_align_px))
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        try:
            orient = int(opened.getexif().get(274, 1))
        except Exception:
            orient = 1
        if opened.format == "JPEG" and opened.mode == "RGB" and orient == 1:
            tw, th, tokens = snap_dimensions_for_vision(
                opened.width,
                opened.height,
                max_tokens=max_tokens,
                patch_align_px=align,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                max_edge=max_edge,
            )
            if (opened.width, opened.height) == (tw, th):
                out_b64 = clean_b64 or base64.b64encode(raw_bytes).decode("ascii")
                return out_b64, {
                    "width": tw,
                    "height": th,
                    "est_tokens": tokens,
                    "passthrough": True,
                    "resized": False,
                    "source_width": opened.width,
                    "source_height": opened.height,
                    "patch_align_px": align,
                }
        img = ImageOps.exif_transpose(opened)
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )
        if has_alpha:
            rgba = img.convert("RGBA")
            backdrop = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
            rgb = Image.alpha_composite(backdrop, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
        src_w, src_h = rgb.width, rgb.height
        tw, th, tokens = snap_dimensions_for_vision(
            src_w,
            src_h,
            max_tokens=max_tokens,
            patch_align_px=align,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            max_edge=max_edge,
        )
        resized = (src_w, src_h) != (tw, th)
        if resized:
            rgb = rgb.resize((tw, th), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=max(50, min(95, int(quality))), optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), {
        "width": tw,
        "height": th,
        "est_tokens": tokens,
        "passthrough": False,
        "resized": resized,
        "source_width": src_w,
        "source_height": src_h,
        "patch_align_px": align,
    }


def prepare_aligned_jpeg_b64(
    raw_or_b64: bytes | str,
    *,
    max_tokens: int = 144,
    patch_align_px: int = 32,
    min_pixels: int = 65536,
    max_pixels: int | None = None,
    max_edge: int | None = None,
    quality: int = 85,
) -> tuple[str, int, int, int]:
    """Backwards-compatible wrapper returning `(raw_b64, width, height, est_tokens)`."""
    out_b64, meta = prepare_aligned_jpeg_b64_with_meta(
        raw_or_b64,
        max_tokens=max_tokens,
        patch_align_px=patch_align_px,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_edge=max_edge,
        quality=quality,
    )
    return out_b64, int(meta["width"]), int(meta["height"]), int(meta["est_tokens"])
