"""Pure-Python media ingest via PyAV + OpenCV (MP4/MOV/audio/image -> portrait & voice clip)."""

from __future__ import annotations

import base64
import logging
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from talking_head.audio_utils import pcm16_to_wav_bytes, resample_pcm16_mono
from talking_head.clients.embeddings import MIN_AUDIO_PROBE_SECONDS, l2_normalize_rows

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 80 MiB cap for streaming uploads
MAX_DECODE_SECONDS = 120.0
FRAMING_MODES: tuple[str, ...] = ("head_shoulders", "upper_body", "full_frame")

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}
# Newest first: 2026may is OpenCV Zoo's model for OpenCV 5 (dynamic input size); 2023mar is the
# earlier file, still used when it is the one on disk.
YUNET_FILENAMES = ("face_detection_yunet_2026may.onnx", "face_detection_yunet_2023mar.onnx")
YUNET_FILENAME = YUNET_FILENAMES[0]
# Faces are looked for in a copy no larger than this on its long edge; YuNet needs no more.
_DETECT_MAX_EDGE = 640

_FACE_DETECTOR: Any = None
_FACE_DETECTOR_TRIED = False
_FACE_DETECTOR_LOCK = threading.Lock()


def find_yunet_model() -> Path | None:
    """The YuNet face-detection model, if one is on this machine.

    Looked for in `TALKING_HEAD_YUNET_MODEL`, then in `models/yunet/` under the working
    directory and the project root (`scripts/setup_4090.sh` downloads it there, symlinked
    to `$MODEL_STORE/opencv_yunet` when `MODEL_STORE` is set).
    """
    env = os.environ.get("TALKING_HEAD_YUNET_MODEL", "").strip()
    candidates = [Path(env)] if env else []
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        candidates.extend(root / "models" / "yunet" / name for name in YUNET_FILENAMES)
    return next((c for c in candidates if c.is_file()), None)


def _get_face_detector() -> Any:
    """A `cv2.FaceDetectorYN`, or None when the model file or the OpenCV class is missing.

    OpenCV 5 dropped the Haar cascade this module used to rely on, and the lookup failed
    without a word, so every crop was a guess at the middle of the picture. A missing
    detector is now reported once.
    """
    global _FACE_DETECTOR, _FACE_DETECTOR_TRIED
    if _FACE_DETECTOR_TRIED:
        return _FACE_DETECTOR
    _FACE_DETECTOR_TRIED = True
    model = find_yunet_model()
    if model is None or not hasattr(cv2, "FaceDetectorYN"):
        logger.warning(
            "Face detection is off, so portraits are cropped around the middle of the picture: %s",
            "this OpenCV build has no FaceDetectorYN"
            if model is not None
            else f"{YUNET_FILENAME} was not found (put it in models/yunet/ or set TALKING_HEAD_YUNET_MODEL)",
        )
        return None
    try:
        _FACE_DETECTOR = cv2.FaceDetectorYN.create(
            str(model), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=20
        )
    except Exception as exc:
        logger.warning("Face detection is off: the model at %s could not be loaded (%s)", model, exc)
    return _FACE_DETECTOR


def detect_primary_face(bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return `(x, y, w, h)` of the largest detected face or `None`."""
    if bgr is None or bgr.size == 0:
        return None
    detector = _get_face_detector()
    if detector is None:
        return None
    h, w = bgr.shape[:2]
    scale = min(1.0, _DETECT_MAX_EDGE / float(max(w, h)))
    small = bgr
    if scale < 1.0:
        small = cv2.resize(
            bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    with _FACE_DETECTOR_LOCK:  # one detector, and imports run on worker threads
        detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = detector.detect(small)
    if faces is None or len(faces) == 0:
        return None
    best = max(faces, key=lambda row: float(row[2]) * float(row[3]))
    x, y, fw, fh = (float(v) / scale for v in best[:4])
    x0 = min(w - 1, max(0, int(round(x))))
    y0 = min(h - 1, max(0, int(round(y))))
    return (x0, y0, max(1, min(w - x0, int(round(fw)))), max(1, min(h - y0, int(round(fh)))))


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


def _compute_speech_stats(seg: np.ndarray, sub_win: int) -> tuple[float, float, float, float]:
    n_frames = len(seg) // sub_win
    overall_rms = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0
    clip_ratio = float(np.mean(np.abs(seg) > 0.98)) if seg.size > 0 else 0.0
    if n_frames <= 0:
        active = float(np.mean(np.abs(seg) > 0.012)) if seg.size > 0 else 0.0
        return overall_rms, active, overall_rms, clip_ratio
    frames = seg[: n_frames * sub_win].reshape(n_frames, sub_win)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise_est = float(np.percentile(frame_rms, 15))
    speech_thresh = max(0.012, noise_est * 2.2)
    speech_ratio = float(np.mean(frame_rms >= speech_thresh))
    return overall_rms, speech_ratio, noise_est, clip_ratio


def _score_voice_window_acoustics(seg: np.ndarray, sub_win: int) -> tuple[float, float, float]:
    overall_rms, speech_ratio, noise_est, clip_ratio = _compute_speech_stats(seg, sub_win)
    snr_like = math.log1p(overall_rms / max(noise_est, 1e-4))
    score = (
        speech_ratio * 2.5
        + snr_like * 1.4
        - abs(speech_ratio - 0.72) * 1.2
        - clip_ratio * 15.0
    )
    return score, overall_rms, speech_ratio


def _snap_window_to_valleys(
    samples: np.ndarray,
    *,
    raw_start: int,
    raw_end: int,
    sample_rate: int,
    min_samples: int,
    max_samples: int,
) -> tuple[int, int]:
    snap_samples = int(round(0.6 * sample_rate))
    valley_win = max(240, int(round(sample_rate * 0.05)))
    valley_step = max(120, int(round(sample_rate * 0.025)))

    def _snap_edge(center: int, lo_bound: int, hi_bound: int, *, edge: str) -> int:
        lo = max(lo_bound, center - snap_samples)
        hi = min(hi_bound, center + snap_samples)
        if lo >= hi:
            return max(lo_bound, min(hi_bound, center))
        best_pos = max(lo, min(hi, center))
        best_val = float("inf")
        best_dist = snap_samples + 1
        for pos in range(lo, hi + 1, valley_step):
            if edge == "start":
                w_lo, w_hi = pos, min(len(samples), pos + valley_win)
            else:
                w_lo, w_hi = max(0, pos - valley_win), pos
            w = samples[w_lo:w_hi]
            e = float(np.sqrt(np.mean(w * w))) if w.size > 0 else 0.0
            dist = abs(pos - center)
            if e < best_val - 1e-6 or (abs(e - best_val) <= 1e-6 and dist < best_dist):
                best_val = e
                best_pos = pos
                best_dist = dist
        return max(lo_bound, min(hi_bound, best_pos))

    snapped_start = _snap_edge(raw_start, 0, len(samples) - min_samples, edge="start")
    end_lo = min(len(samples), snapped_start + min_samples)
    end_hi = min(len(samples), snapped_start + max_samples)
    snapped_end = _snap_edge(raw_end, end_lo, end_hi, edge="end")
    return snapped_start, snapped_end


def pick_clean_voice_clip(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    min_s: float = 6.0,
    max_s: float = 10.0,
    target_s: float = 8.5,
) -> tuple[bytes, dict[str, float]]:
    """Select the cleanest `~8.5 s` (`[min_s, max_s]`) pause-aligned speech window from mono PCM16."""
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

    sub_win = max(240, int(round(sample_rate * 0.025)))
    max_samples = min(len(samples), max(sub_win, int(round(max_s * sample_rate))))
    min_samples = min(max_samples, max(sub_win, int(round(min_s * sample_rate))))
    win_s = max(min_s, min(max_s, target_s))
    win_samples = min(max_samples, max(min_samples, int(round(win_s * sample_rate))))
    hop_samples = max(sample_rate // 4, 1600)

    best_score = -1e9
    best_off = 0

    for off in range(0, len(samples) - win_samples + 1, hop_samples):
        seg = samples[off : off + win_samples]
        score, _, _ = _score_voice_window_acoustics(seg, sub_win)
        if score > best_score:
            best_score = score
            best_off = off

    snapped_start, snapped_end = _snap_window_to_valleys(
        samples,
        raw_start=best_off,
        raw_end=best_off + win_samples,
        sample_rate=sample_rate,
        min_samples=min_samples,
        max_samples=max_samples,
    )

    final_seg = samples[snapped_start:snapped_end]
    final_rms, final_ratio, _, _ = _compute_speech_stats(final_seg, sub_win)
    chosen = pcm16[snapped_start * 2 : snapped_end * 2]
    return chosen, {
        "start_s": round(snapped_start / float(sample_rate), 2),
        "duration_s": round((snapped_end - snapped_start) / float(sample_rate), 2),
        "rms": round(final_rms, 4),
        "speech_ratio": round(final_ratio, 3),
    }


def _probe_sigmoid(margin: float, *, scale: float = 16.0) -> float:
    clamped = max(-30.0, min(30.0, float(margin) * float(scale)))
    return 1.0 / (1.0 + math.exp(-clamped))


# Contrastive EmbeddingGemma 2 probes for Workshop media ingest (Phase 1B).
PORTRAIT_ANCHOR_POS_PROMPTS: tuple[str, ...] = (
    "a clear front-facing portrait of a person looking directly at the camera with mouth closed and neutral relaxed expression",
    "a sharp head-and-shoulders portrait of a person facing forward with calm closed lips and open eyes",
)
PORTRAIT_ANCHOR_NEG_PROMPTS: tuple[str, ...] = (
    "a person talking mid-sentence with mouth wide open",
    "a blurry motion-blurred frame or person with eyes closed blinking",
    "a person turned away in side profile looking off-camera or face obstructed",
)

PORTRAIT_REFLEX_POSE_PROBES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "smiling": (
        ("a person smiling warmly or laughing happily at the camera",),
        ("a person with a neutral flat unsmiling expression",),
    ),
    "surprised": (
        ("a person looking surprised with raised eyebrows and wide eyes",),
        ("a person with a calm neutral expression",),
    ),
    "waving": (
        ("a person waving a hand at the camera in greeting",),
        ("a person keeping both hands down out of frame",),
    ),
    "thinking": (
        ("a person looking thoughtful with hand near chin or looking up pondering",),
        ("a person staring straight ahead neutrally",),
    ),
}

VOICE_CLEAN_POS_PROMPTS: tuple[str, ...] = (
    "a single person speaking clearly in a quiet room with clean voice and no background noise",
    "clear close-mic solo human speech without music or crowd noise",
)
VOICE_CLEAN_NEG_PROMPTS: tuple[str, ...] = (
    "background music singing instruments or soundtrack",
    "loud laughter cheering applause crowd chatter or multiple people talking over each other",
    "static hiss wind noise silence or microphone distortion",
)


async def _embed_probe_texts(embedder: Any, texts: list[str]) -> np.ndarray:
    try:
        mat = await embedder.embed_texts(texts, task="query")
    except TypeError:
        mat = await embedder.embed_texts(texts)
    return l2_normalize_rows(np.asarray(mat, dtype=np.float32))


async def rerank_portrait_candidates(
    candidates: list[dict[str, Any]],
    embedder: Any | None,
    *,
    max_keep: int | None = None,
    pose_threshold: float = 0.65,
    probe_scale: float = 16.0,
) -> list[dict[str, Any]]:
    """Semantically rerank portrait candidates for FlashHead anchor quality and reflex poses.

    Favors front-facing, closed-mouth, eyes-open neutral frames as index 0 (`anchor_score`),
    while tagging strongly expressive frames with `suggested_pose` for optional reflex packs.
    Falls back cleanly to the input order if `embedder` is absent or raises.
    """
    if not candidates:
        return []
    if embedder is None:
        return candidates[:max_keep] if max_keep is not None else list(candidates)

    # Flatten all text prompts into one batch embedding call.
    prompt_texts: list[str] = list(PORTRAIT_ANCHOR_POS_PROMPTS) + list(PORTRAIT_ANCHOR_NEG_PROMPTS)
    n_pos = len(PORTRAIT_ANCHOR_POS_PROMPTS)
    n_neg = len(PORTRAIT_ANCHOR_NEG_PROMPTS)
    pose_slices: list[tuple[str, slice, slice]] = []
    cursor = n_pos + n_neg
    for pose_name, (pos_t, neg_t) in PORTRAIT_REFLEX_POSE_PROBES.items():
        p_slice = slice(cursor, cursor + len(pos_t))
        cursor += len(pos_t)
        n_slice = slice(cursor, cursor + len(neg_t))
        cursor += len(neg_t)
        prompt_texts.extend(pos_t)
        prompt_texts.extend(neg_t)
        pose_slices.append((pose_name, p_slice, n_slice))

    try:
        text_vecs = await _embed_probe_texts(embedder, prompt_texts)
        anchor_pos = text_vecs[:n_pos]
        anchor_neg = text_vecs[n_pos : n_pos + n_neg]

        img_vecs: list[np.ndarray] = []
        for cand in candidates:
            jpeg_b64 = base64.b64encode(cand["cropped_jpeg"]).decode("ascii")
            vec = await embedder.embed_image(jpeg_b64)
            img_vecs.append(l2_normalize_rows(np.asarray(vec, dtype=np.float32)))
    except Exception as exc:
        logger.warning("Semantic portrait rerank skipped (falling back to sharpness order): %s", exc)
        return candidates[:max_keep] if max_keep is not None else list(candidates)

    max_sharp = max((float(c.get("sharpness", 0.0)) for c in candidates), default=1.0)
    scored: list[tuple[tuple[int, float], dict[str, Any]]] = []
    for cand, vec in zip(candidates, img_vecs):
        anchor_margin = float(np.mean(anchor_pos @ vec) - np.mean(anchor_neg @ vec))
        anchor_score = _probe_sigmoid(anchor_margin, scale=probe_scale)

        best_pose: str | None = None
        best_pose_score = 0.0
        for pose_name, p_slice, n_slice in pose_slices:
            margin = float(np.mean(text_vecs[p_slice] @ vec) - np.mean(text_vecs[n_slice] @ vec))
            score = _probe_sigmoid(margin, scale=probe_scale)
            if score >= pose_threshold and score > best_pose_score:
                best_pose = pose_name
                best_pose_score = score

        sharp_norm = math.log1p(max(0.0, float(cand.get("sharpness", 0.0)))) / max(
            math.log1p(max(0.0, max_sharp)), 1e-6
        )
        # Anchor quality dominates; sharpness breaks near-ties; face detection stays hard-prioritized.
        rank_score = anchor_score * 0.85 + sharp_norm * 0.15
        enriched = dict(cand)
        enriched["anchor_score"] = round(anchor_score, 3)
        if best_pose is not None:
            enriched["suggested_pose"] = best_pose
            enriched["pose_score"] = round(best_pose_score, 3)
        scored.append(((1 if cand.get("face_detected") else 0, rank_score), enriched))

    scored.sort(key=lambda item: item[0], reverse=True)
    kept = [item[1] for item in (scored[:max_keep] if max_keep is not None else scored)]
    for idx, cand in enumerate(kept):
        cand["index"] = idx
    return kept


async def pick_clean_voice_clip_semantic(
    pcm16: bytes,
    embedder: Any | None,
    *,
    sample_rate: int = 24000,
    min_s: float = 6.0,
    max_s: float = 10.0,
    target_s: float = 8.5,
    stride_s: float = 3.0,
    probe_scale: float = 16.0,
) -> tuple[bytes, dict[str, Any]]:
    """Select the cleanest solo-speech window using EmbeddingGemma 2 audio windows + valley snap.

    Uses `embedder.embed_audio_windows(...)` (works on both local CUDA audio tower and heylook
    CoreAI ANE native `audio_windows`) to reject background music, laughter, applause, or crowd
    chatter that simple RMS/SNR heuristics can mistake for steady voice energy. Falls back cleanly
    to `pick_clean_voice_clip` when audio embedding is unavailable or the clip is already <= `max_s`.
    """
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 200:
        return b"", {"duration_s": 0.0, "rms": 0.0, "speech_ratio": 0.0}

    samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    total_s = len(samples) / float(sample_rate)
    if (
        embedder is None
        or not bool(getattr(embedder, "supports_audio", False))
        or total_s <= max_s
        or total_s < MIN_AUDIO_PROBE_SECONDS
    ):
        return pick_clean_voice_clip(
            pcm16, sample_rate=sample_rate, min_s=min_s, max_s=max_s, target_s=target_s
        )

    win_s = max(min_s, min(max_s, target_s))
    try:
        # Downsample to 16 kHz mono WAV before embedding (matches EmbeddingGemma 2 native audio SR).
        pcm_16k = (
            resample_pcm16_mono(pcm16[:n_even], sample_rate, 16000).tobytes()
            if sample_rate != 16000
            else pcm16[:n_even]
        )
        wav_16k = pcm16_to_wav_bytes(pcm_16k, sample_rate=16000)

        prompt_texts = list(VOICE_CLEAN_POS_PROMPTS) + list(VOICE_CLEAN_NEG_PROMPTS)
        n_pos = len(VOICE_CLEAN_POS_PROMPTS)
        text_vecs = await _embed_probe_texts(embedder, prompt_texts)
        pos_vecs = text_vecs[:n_pos]
        neg_vecs = text_vecs[n_pos:]

        windows = await embedder.embed_audio_windows(wav_16k, seconds=win_s, stride=stride_s)
    except Exception as exc:
        logger.warning("Semantic voice-clip scoring skipped (falling back to SNR heuristic): %s", exc)
        return pick_clean_voice_clip(
            pcm16, sample_rate=sample_rate, min_s=min_s, max_s=max_s, target_s=target_s
        )

    valid_windows = [
        w for w in windows if (float(w.end_s) - float(w.start_s)) >= max(MIN_AUDIO_PROBE_SECONDS, 1.0)
    ]
    if not valid_windows:
        return pick_clean_voice_clip(
            pcm16, sample_rate=sample_rate, min_s=min_s, max_s=max_s, target_s=target_s
        )

    sub_win = max(240, int(round(sample_rate * 0.025)))
    max_samples = min(len(samples), max(sub_win, int(round(max_s * sample_rate))))
    min_samples = min(max_samples, max(sub_win, int(round(min_s * sample_rate))))

    best_combined = -1e9
    best_win = valid_windows[0]
    best_sem_score = 0.5
    for w in valid_windows:
        i0 = max(0, min(len(samples) - 1, int(round(w.start_s * sample_rate))))
        i1 = max(i0 + 1, min(len(samples), int(round(w.end_s * sample_rate))))
        seg = samples[i0:i1]
        acoustic_score, overall_rms, speech_ratio = _score_voice_window_acoustics(seg, sub_win)

        vec = l2_normalize_rows(np.asarray(w.embedding, dtype=np.float32))
        sem_margin = float(np.mean(pos_vecs @ vec) - np.mean(neg_vecs @ vec))
        sem_score = _probe_sigmoid(sem_margin, scale=probe_scale)

        # Gate out near-silent windows even if they lack music/noise.
        silence_penalty = -3.0 if (speech_ratio < 0.20 or overall_rms < 0.008) else 0.0
        combined = sem_score * 4.0 + acoustic_score * 0.6 + silence_penalty
        if combined > best_combined:
            best_combined = combined
            best_win = w
            best_sem_score = sem_score

    raw_start = max(0, min(len(samples) - min_samples, int(round(best_win.start_s * sample_rate))))
    raw_end = max(
        raw_start + min_samples,
        min(len(samples), int(round(best_win.end_s * sample_rate))),
    )
    snapped_start, snapped_end = _snap_window_to_valleys(
        samples,
        raw_start=raw_start,
        raw_end=raw_end,
        sample_rate=sample_rate,
        min_samples=min_samples,
        max_samples=max_samples,
    )

    final_seg = samples[snapped_start:snapped_end]
    final_rms, final_ratio, _, _ = _compute_speech_stats(final_seg, sub_win)
    chosen = pcm16[snapped_start * 2 : snapped_end * 2]
    return chosen, {
        "start_s": round(snapped_start / float(sample_rate), 2),
        "duration_s": round((snapped_end - snapped_start) / float(sample_rate), 2),
        "rms": round(final_rms, 4),
        "speech_ratio": round(final_ratio, 3),
        "semantic_clean_score": round(best_sem_score, 3),
        "selector": "embedding_audio_windows",
    }


def parse_cocreator_tags(raw_text: str, *, partial: bool = False) -> dict[str, str]:
    """Leniently extract Workshop fields from free-form tagged LLM output (zero JSON grammar)."""
    tags = (
        "name",
        "tagline",
        "badge",
        "greeting",
        "tts_instruct",
        "system_prompt",
        "voice",
        "speech_speed",
        "speech_pitch_semitones",
        "voice_fx_preset",
        "dumb_mode",
        "appearance_summary",
        "show_own_portrait",
        "voice_design_description",
        "tts_prosody",
        "llm_temperature",
        "dynamic_emotion_instruct",
        "tags",
        "starter_hooks",
        "summary",
    )
    parsed: dict[str, str] = {}
    for tag in tags:
        pat = _TAG_RE_CACHE.get(tag)
        if pat is None:
            pat = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.IGNORECASE | re.DOTALL)
            _TAG_RE_CACHE[tag] = pat
        m = pat.search(raw_text)
        if m:
            parsed[tag] = m.group(1).strip()

    if not partial and "system_prompt" not in parsed:
        clean = raw_text.strip()
        if clean:
            parsed["system_prompt"] = clean
    return parsed
