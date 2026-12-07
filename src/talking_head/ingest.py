"""Pure-Python media ingest via PyAV + OpenCV (MP4/MOV/audio/image -> portrait & voice clip)."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 80 MiB cap for streaming uploads
MAX_DECODE_SECONDS = 120.0
FRAMING_MODES: tuple[str, ...] = ("head_shoulders", "upper_body", "full_frame")

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
_CASCADE_SINGLETON: cv2.CascadeClassifier | None = None
_CASCADE_TRIED = False


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _CASCADE_SINGLETON, _CASCADE_TRIED
    if _CASCADE_TRIED:
        return _CASCADE_SINGLETON
    _CASCADE_TRIED = True
    try:
        casc_dir = getattr(cv2.data, "haarcascades", "")
        if casc_dir:
            xml_path = Path(casc_dir) / "haarcascade_frontalface_default.xml"
            if xml_path.is_file():
                clf = cv2.CascadeClassifier(str(xml_path))
                if not clf.empty():
                    _CASCADE_SINGLETON = clf
    except Exception as exc:
        logger.debug("Haar cascade load skipped: %s", exc)
    return _CASCADE_SINGLETON


def detect_primary_face(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return `(x, y, w, h)` of the largest detected face or `None`."""
    if bgr is None or bgr.size == 0:
        return None
    clf = _get_face_cascade()
    if clf is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
    return (int(best[0]), int(best[1]), int(best[2]), int(best[3]))


def _encode_jpeg(bgr: np.ndarray, *, quality: int = 90) -> bytes:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("OpenCV failed to encode JPEG frame")
    return enc.tobytes()


def crop_portrait_non_destructive(
    bgr: np.ndarray,
    *,
    framing: str = "head_shoulders",
    face_box: tuple[int, int, int, int] | None = None,
    out_size: int = 768,
) -> tuple[bytes, dict[str, Any]]:
    """Produce requested framing JPEG while returning exact normalized crop metadata."""
    mode = framing if framing in FRAMING_MODES else "head_shoulders"
    h, w = bgr.shape[:2]

    if mode == "full_frame":
        max_dim = max(w, h)
        if max_dim > 1024:
            scale = 1024.0 / float(max_dim)
            resized = cv2.resize(
                bgr,
                (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = bgr
        meta: dict[str, Any] = {
            "framing": "full_frame",
            "src_size": [w, h],
            "crop_box": [0, 0, w, h],
            "face_detected": face_box is not None,
        }
        return _encode_jpeg(resized), meta

    if face_box is not None:
        fx, fy, fw, fh = face_box
        cx = fx + fw * 0.5
        cy = fy + fh * 0.5
    else:
        fw = fw_guess = int(min(w, h) * 0.28)
        fh = fw_guess
        cx = w * 0.5
        cy = h * 0.36

    if mode == "upper_body":
        # Generous waist/chest-up framing keeping shoulders, arms, and hands in-frame.
        crop_side = max(int(round(max(fw, fh) * 4.4)), int(round(min(w, h) * 0.65)))
        crop_side = min(crop_side, max(w, h))
        top_offset = fh * 1.15
        x0 = int(round(cx - crop_side * 0.5))
        y0 = int(round(fy - top_offset)) if face_box is not None else int(round(cy - crop_side * 0.25))
    else:
        # Tight FlashHead-ready head & shoulders crop.
        crop_side = max(int(round(max(fw, fh) * 2.7)), int(round(min(w, h) * 0.45)))
        crop_side = min(crop_side, min(w, h) if min(w, h) >= 256 else max(w, h))
        top_offset = fh * 0.72
        x0 = int(round(cx - crop_side * 0.5))
        y0 = int(round(fy - top_offset)) if face_box is not None else int(round(cy - crop_side * 0.35))

    crop_w = min(crop_side, w)
    crop_h = min(crop_side, h)
    # Keep portrait aspect near square/3:4 when non-square
    x0 = max(0, min(w - crop_w, x0))
    y0 = max(0, min(h - crop_h, y0))
    cropped = bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    interp = cv2.INTER_AREA if max(crop_w, crop_h) > out_size else cv2.INTER_LANCZOS4
    scale = float(out_size) / float(max(crop_w, crop_h))
    dst_w = max(64, int(round(crop_w * scale)))
    dst_h = max(64, int(round(crop_h * scale)))
    resized = cv2.resize(cropped, (dst_w, dst_h), interpolation=interp)

    meta = {
        "framing": mode,
        "src_size": [w, h],
        "crop_box": [int(x0), int(y0), int(crop_w), int(crop_h)],
        "out_size": [dst_w, dst_h],
        "face_box": list(face_box) if face_box is not None else None,
        "face_detected": face_box is not None,
    }
    return _encode_jpeg(resized), meta


def _score_frame(bgr: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray))
    # Penalize extreme under/over-exposure
    exposure_penalty = abs(mean_luma - 128.0) / 128.0
    face = detect_primary_face(bgr)
    face_bonus = 250.0 if face is not None else 0.0
    score = math.log1p(max(0.0, sharpness)) * 25.0 + face_bonus - exposure_penalty * 20.0
    return score, face, round(sharpness, 1)


def extract_portrait_candidates(
    media_path: Path,
    *,
    framing: str = "head_shoulders",
    max_candidates: int = 4,
    max_seconds: float = MAX_DECODE_SECONDS,
) -> list[dict[str, Any]]:
    """Extract & score portrait candidates from an image or video file using OpenCV / PyAV."""
    suffix = media_path.suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        bgr = cv2.imread(str(media_path), cv2.IMREAD_COLOR)
        if bgr is None:
            return []
        _, face, sharpness = _score_frame(bgr)
        cropped_jpeg, crop_meta = crop_portrait_non_destructive(
            bgr, framing=framing, face_box=face
        )
        full_jpeg, _ = crop_portrait_non_destructive(bgr, framing="full_frame", face_box=face)
        return [
            {
                "index": 0,
                "timestamp_s": 0.0,
                "sharpness": sharpness,
                "face_detected": face is not None,
                "cropped_jpeg": cropped_jpeg,
                "full_jpeg": full_jpeg,
                "crop_meta": crop_meta,
            }
        ]

    import av  # type: ignore[import-not-found]

    sampled: list[tuple[float, float, np.ndarray, tuple[int, int, int, int] | None, float]] = []
    try:
        container = av.open(str(media_path))
    except Exception as exc:
        logger.debug("extract_portrait_candidates failed opening %s: %s", media_path, exc)
        return []

    try:
        with container:
            vstreams = [s for s in container.streams if s.type == "video"]
            if not vstreams:
                return []
            vstream = vstreams[0]
            vstream.thread_type = "AUTO"
            tb = float(vstream.time_base) if vstream.time_base else 1.0 / 30.0
            dur = float(vstream.duration * tb) if vstream.duration else 8.0
            dur = max(0.5, min(dur, max_seconds))
            sample_interval = max(0.25, dur / 16.0)
            next_sample_t = 0.0

            for packet in container.demux(vstream):
                for frame in packet.decode():
                    pts_s = float(frame.pts * tb) if frame.pts is not None else next_sample_t
                    if pts_s > max_seconds:
                        break
                    if pts_s + 1e-4 < next_sample_t:
                        continue
                    next_sample_t = pts_s + sample_interval
                    bgr = frame.to_ndarray(format="bgr24")
                    score, face, sharpness = _score_frame(bgr)
                    sampled.append((score, pts_s, bgr, face, sharpness))
                    if len(sampled) >= 24:
                        break
                if len(sampled) >= 24:
                    break
    except Exception as exc:
        logger.debug("extract_portrait_candidates decode aborted for %s: %s", media_path, exc)
        if not sampled:
            return []

    if not sampled:
        return []

    sampled.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, float, np.ndarray, tuple[int, int, int, int] | None, float]] = []
    for item in sampled:
        if any(abs(item[1] - prev[1]) < 0.35 for prev in chosen):
            continue
        chosen.append(item)
        if len(chosen) >= max_candidates:
            break
    if not chosen:
        chosen = sampled[:max_candidates]

    out: list[dict[str, Any]] = []
    for idx, (_score, pts_s, bgr, face, sharpness) in enumerate(chosen):
        cropped_jpeg, crop_meta = crop_portrait_non_destructive(
            bgr, framing=framing, face_box=face
        )
        full_jpeg, _ = crop_portrait_non_destructive(bgr, framing="full_frame", face_box=face)
        out.append(
            {
                "index": idx,
                "timestamp_s": round(pts_s, 2),
                "sharpness": sharpness,
                "face_detected": face is not None,
                "cropped_jpeg": cropped_jpeg,
                "full_jpeg": full_jpeg,
                "crop_meta": crop_meta,
            }
        )
    return out


def extract_audio_pcm16(
    media_path: Path,
    *,
    target_sr: int = 24000,
    max_seconds: float = MAX_DECODE_SECONDS,
) -> bytes:
    """Decode first audio stream from MP4/MOV/WAV/M4A into mono PCM16 bytes at `target_sr`."""
    import av  # type: ignore[import-not-found]

    max_samples = int(round(target_sr * max_seconds))
    collected: list[np.ndarray] = []
    total_samples = 0

    try:
        container = av.open(str(media_path))
    except Exception as exc:
        logger.debug("extract_audio_pcm16 failed opening %s: %s", media_path, exc)
        return b""

    with container:
        astreams = [s for s in container.streams if s.type == "audio"]
        if not astreams:
            return b""
        astream = astreams[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)

        for packet in container.demux(astream):
            for frame in packet.decode():
                for out_fr in resampler.resample(frame):
                    arr = np.asarray(out_fr.to_ndarray(), dtype=np.int16).reshape(-1)
                    if arr.size == 0:
                        continue
                    rem = max_samples - total_samples
                    if rem <= 0:
                        break
                    if arr.size > rem:
                        arr = arr[:rem]
                    collected.append(arr.copy())
                    total_samples += int(arr.size)
                if total_samples >= max_samples:
                    break
            if total_samples >= max_samples:
                break

        # Flush resampler tail
        if total_samples < max_samples:
            for out_fr in resampler.resample(None):
                arr = np.asarray(out_fr.to_ndarray(), dtype=np.int16).reshape(-1)
                if arr.size > 0:
                    rem = max_samples - total_samples
                    collected.append(arr[:rem].copy())
                    total_samples += min(int(arr.size), rem)

    if not collected:
        return b""
    pcm = np.concatenate(collected).astype(np.float32)
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    # Gentle normalization (-3 dBFS ceiling) so quiet clips register cleanly without clipping
    if 64.0 < peak < 23000.0:
        gain = min(4.0, 23000.0 / peak)
        pcm = np.clip(np.round(pcm * gain), -32768.0, 32767.0)
    return pcm.astype("<i2").tobytes()


def pick_clean_voice_clip(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    min_s: float = 3.5,
    max_s: float = 4.5,
) -> tuple[bytes, dict[str, float]]:
    """Select the cleanest `~4.0 s` speech window from mono PCM16 bytes."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 200:
        return b"", {"duration_s": 0.0, "rms": 0.0, "speech_ratio": 0.0}

    samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    total_s = len(samples) / float(sample_rate)
    if total_s <= max_s:
        rms = float(np.sqrt(np.mean(samples * samples)))
        active = float(np.mean(np.abs(samples) > 0.012))
        return pcm16[:n_even], {
            "start_s": 0.0,
            "duration_s": round(total_s, 2),
            "rms": round(rms, 4),
            "speech_ratio": round(active, 3),
        }

    target_s = max(min_s, min(max_s, 4.0))
    win_samples = int(round(target_s * sample_rate))
    hop_samples = max(sample_rate // 4, 1600)
    sub_win = max(240, int(round(sample_rate * 0.025)))

    best_score = -1e9
    best_off = 0
    best_rms = 0.0
    best_ratio = 0.0

    for off in range(0, len(samples) - win_samples + 1, hop_samples):
        seg = samples[off : off + win_samples]
        n_frames = len(seg) // sub_win
        if n_frames <= 0:
            continue
        frames = seg[: n_frames * sub_win].reshape(n_frames, sub_win)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_est = float(np.percentile(frame_rms, 15))
        speech_thresh = max(0.012, noise_est * 2.2)
        speech_ratio = float(np.mean(frame_rms >= speech_thresh))
        overall_rms = float(np.sqrt(np.mean(seg * seg)))
        clip_ratio = float(np.mean(np.abs(seg) > 0.98))
        snr_like = math.log1p(overall_rms / max(noise_est, 1e-4))
        # Prefer steady voiced speech (~50–90% active), low noise floor, zero clipping
        score = (
            speech_ratio * 2.5
            + snr_like * 1.4
            - abs(speech_ratio - 0.72) * 1.2
            - clip_ratio * 15.0
        )
        if score > best_score:
            best_score = score
            best_off = off
            best_rms = overall_rms
            best_ratio = speech_ratio

    chosen = pcm16[best_off * 2 : (best_off + win_samples) * 2]
    return chosen, {
        "start_s": round(best_off / float(sample_rate), 2),
        "duration_s": round(win_samples / float(sample_rate), 2),
        "rms": round(best_rms, 4),
        "speech_ratio": round(best_ratio, 3),
    }


def parse_cocreator_tags(raw_text: str) -> dict[str, str]:
    """Leniently extract Workshop fields from free-form tagged LLM output (zero JSON grammar)."""
    tags = ("name", "tagline", "badge", "greeting", "tts_instruct", "system_prompt")
    parsed: dict[str, str] = {}
    for tag in tags:
        pat = _TAG_RE_CACHE.get(tag)
        if pat is None:
            pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
            _TAG_RE_CACHE[tag] = pat
        m = pat.search(raw_text)
        if m:
            parsed[tag] = m.group(1).strip()

    if "system_prompt" not in parsed:
        clean = raw_text.strip()
        if clean:
            parsed["system_prompt"] = clean
    return parsed
