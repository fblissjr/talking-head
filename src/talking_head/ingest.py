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
from talking_head.prompts import find_xml_tag

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 80 * 1024 * 1024  # 80 MiB cap for streaming uploads
MAX_DECODE_SECONDS = 120.0
FRAMING_MODES: tuple[str, ...] = ("head_shoulders", "upper_body", "full_frame")
# Longest side of the stored uncut picture. A hand-framed crop of a video frame is cut from it,
# so it keeps a 1080p frame whole.
FULL_FRAME_MAX_EDGE = 1920

# Default clip window for video uploads (extract one crisp ~8.5 s stretch from a longer clip).
VOICE_CLIP_MIN_S = 6.0
VOICE_CLIP_MAX_S = 10.0
VOICE_CLIP_TARGET_S = 8.5
# Dedicated audio uploads (voice memos / recordings): keep up to 15 s (targeting ~12 s) so
# 10-15 s recordings stay above heylook's >8 s multi-segment ECAPA-TDNN averaging threshold
# instead of getting sliced early at an internal pause.
AUDIO_UPLOAD_CLIP_MIN_S = 6.0
AUDIO_UPLOAD_CLIP_MAX_S = 15.0
AUDIO_UPLOAD_CLIP_TARGET_S = 12.0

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
        if max_dim > FULL_FRAME_MAX_EDGE:
            scale = float(FULL_FRAME_MAX_EDGE) / float(max_dim)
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


def apply_display_rotation(bgr: np.ndarray, rotation: float | None) -> np.ndarray:
    """Turn a decoded video frame the way the player would show it.

    Phones store video frames as the sensor captured them and tag the stream with a display
    rotation (PyAV's `VideoFrame.rotation`, degrees counter-clockwise, e.g. -90 for a portrait
    iPhone video). Decoded frames ignore that tag, so without this a portrait video yields
    sideways frames: no face is found and the crop falls back to the middle of the picture.
    """
    turns = int(round(float(rotation or 0.0) / 90.0)) % 4
    if turns == 1:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if turns == 2:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if turns == 3:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    return bgr


def _load_image_bgr(path: Path) -> np.ndarray | None:
    """Decode a still image with EXIF-transpose and neutral-backdrop alpha compositing.

    Avoids `cv2.imread(..., IMREAD_COLOR)` dropping transparency channels without compositing,
    which turns transparent PNG/WebP backdrops black or exposes uninitialized RGB under alpha=0.
    """
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as opened:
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
            arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.size > 0:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        logger.debug("Pillow decode failed for %s (%s); falling back to cv2.imread", path, exc)
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _score_frame(bgr: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face = detect_primary_face(bgr)
    if face is not None:
        h, w = gray.shape[:2]
        fx, fy, fw, fh = face
        x0, y0 = max(0, fx), max(0, fy)
        x1, y1 = min(w, fx + fw), min(h, fy + fh)
        roi = gray[y0:y1, x0:x1]
        region = roi if roi.size >= 64 else gray
    else:
        region = gray
    sharpness = float(cv2.Laplacian(region, cv2.CV_64F).var())
    mean_luma = float(np.mean(region))
    # Penalize extreme under/over-exposure
    exposure_penalty = abs(mean_luma - 128.0) / 128.0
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
        bgr = _load_image_bgr(media_path)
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

            done = False
            for packet in container.demux(vstream):
                for frame in packet.decode():
                    pts_s = float(frame.pts * tb) if frame.pts is not None else next_sample_t
                    if pts_s > max_seconds:
                        done = True
                        break
                    if pts_s + 1e-4 < next_sample_t:
                        continue
                    next_sample_t = pts_s + sample_interval
                    bgr = apply_display_rotation(
                        frame.to_ndarray(format="bgr24"), getattr(frame, "rotation", 0)
                    )
                    score, face, sharpness = _score_frame(bgr)
                    sampled.append((score, pts_s, bgr, face, sharpness))
                    if len(sampled) >= 24:
                        done = True
                        break
                if done:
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


def extract_audio_pcm16_with_stats(
    media_path: Path,
    *,
    target_sr: int = 24000,
    max_seconds: float = MAX_DECODE_SECONDS,
) -> tuple[bytes, float]:
    """Decode first audio stream from MP4/MOV/WAV/M4A into mono PCM16 bytes at `target_sr`.

    Returns `(pcm16, pre_gain_factor)`. Gentle float32 pre-gain (up to 4x / +12 dB) preserves
    int16 precision and Silero VAD sensitivity on quiet recordings; returning `pre_gain_factor`
    lets post-cut normalization enforce the combined +20 dB ceiling and report true total `gain_db`.
    """
    import av  # type: ignore[import-not-found]

    max_samples = int(round(target_sr * max_seconds))
    collected: list[np.ndarray] = []
    total_samples = 0

    try:
        container = av.open(str(media_path))
    except Exception as exc:
        logger.debug("extract_audio_pcm16 failed opening %s: %s", media_path, exc)
        return b"", 1.0

    with container:
        astreams = [s for s in container.streams if s.type == "audio"]
        if not astreams:
            return b"", 1.0
        astream = astreams[0]
        # Resample in float32 and quantize to int16 once after scaling so quiet recordings
        # avoid double int16 quantization before post-cut clip normalization.
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

        try:
            for packet in container.demux(astream):
                for frame in packet.decode():
                    for out_fr in resampler.resample(frame):
                        arr = np.asarray(out_fr.to_ndarray(), dtype=np.float32).reshape(-1)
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
                    arr = np.asarray(out_fr.to_ndarray(), dtype=np.float32).reshape(-1)
                    if arr.size > 0:
                        rem = max_samples - total_samples
                        collected.append(arr[:rem].copy())
                        total_samples += min(int(arr.size), rem)
        except Exception as exc:
            logger.debug("extract_audio_pcm16 partial decode on %s: %s", media_path, exc)

    if not collected:
        return b"", 1.0
    pcm = np.concatenate(collected).astype(np.float32)
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    # Gentle normalization (-3 dBFS ceiling) so quiet clips register cleanly without clipping
    floor = 64.0 / 32768.0
    ceil = 23000.0 / 32768.0
    pre_gain = 1.0
    if floor < peak < ceil:
        pre_gain = float(min(4.0, ceil / peak))
        pcm = pcm * pre_gain
    return np.clip(np.round(pcm * 32768.0), -32768.0, 32767.0).astype("<i2").tobytes(), pre_gain


def extract_audio_pcm16(
    media_path: Path,
    *,
    target_sr: int = 24000,
    max_seconds: float = MAX_DECODE_SECONDS,
) -> bytes:
    """Decode first audio stream from MP4/MOV/WAV/M4A into mono PCM16 bytes at `target_sr`."""
    pcm, _pre_gain = extract_audio_pcm16_with_stats(
        media_path, target_sr=target_sr, max_seconds=max_seconds
    )
    return pcm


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


# Voice clips are cut where Silero hears speech, the detector the live call uses.
# A cloned voice is built from the whole clip (heylook embeds all of it on CustomVoice
# models), so silence, music or noise around the speech ends up in the voice.
_SPEECH_SR = 16000
_SPEECH_FRAME = 512  # Silero's frame at 16 kHz
_SPEECH_ON = 0.5  # speech starts at this probability (Silero's usual default)
_SPEECH_OFF = 0.35  # and ends below this one, so one word doesn't flicker on and off
_SPEECH_MERGE_GAP_S = 0.35  # pauses shorter than this stay inside one stretch of speech
_SPEECH_MIN_RUN_S = 0.15  # shorter blips are clicks or breaths, not speech
_SPEECH_PAD_S = 0.2  # kept around speech so onsets and word endings are not clipped
_SPEECH_MAX_INNER_GAP_S = 2.0  # a clip does not span a longer pause
_MIN_CLIP_SPEECH_S = 1.0  # less speech than this is no basis for a voice

_SILERO_SESSIONS: dict[str, Any] = {}
_SILERO_LOCK = threading.Lock()


def _silero_session(path: str | None) -> Any:
    """One shared Silero ONNX session per model path, or None (reported once) when unavailable."""
    if not path:
        return None
    key = str(Path(path).expanduser())
    with _SILERO_LOCK:
        if key in _SILERO_SESSIONS:
            return _SILERO_SESSIONS[key]
        session = None
        try:
            from talking_head.orchestrator.vad import SileroVADOnnx

            session = SileroVADOnnx.from_path(key)._session
        except Exception as exc:
            logger.warning(
                "Voice clips are cut by loudness only: the Silero VAD at %s could not be loaded (%s)",
                key,
                exc,
            )
        _SILERO_SESSIONS[key] = session
        return session


def find_speech_runs(
    pcm16: bytes, *, sample_rate: int, silero_path: str | None
) -> list[tuple[float, float]] | None:
    """Stretches of speech `(start_s, end_s)` in mono PCM16, or None when Silero is unavailable."""
    session = _silero_session(silero_path)
    if session is None:
        return None
    from talking_head.orchestrator.vad import SileroVADOnnx

    vad = SileroVADOnnx(session, sample_rate=_SPEECH_SR)
    x = resample_pcm16_mono(pcm16, sample_rate, _SPEECH_SR).astype(np.float32) / 32768.0
    frame_s = _SPEECH_FRAME / float(_SPEECH_SR)
    raw: list[tuple[float, float]] = []
    start: float | None = None
    n_frames = len(x) // _SPEECH_FRAME
    for i in range(n_frames):
        prob = vad.score_chunk(x[i * _SPEECH_FRAME : (i + 1) * _SPEECH_FRAME])
        t = i * frame_s
        if start is None and prob >= _SPEECH_ON:
            start = t
        elif start is not None and prob < _SPEECH_OFF:
            raw.append((start, t))
            start = None
    if start is not None:
        raw.append((start, n_frames * frame_s))

    merged: list[tuple[float, float]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < _SPEECH_MERGE_GAP_S:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if e - s >= _SPEECH_MIN_RUN_S]


def _trim_to_speech(
    runs: list[tuple[float, float]], start_s: float, end_s: float, total_s: float
) -> tuple[float, float]:
    """Shrink `[start_s, end_s]` to the speech inside it plus padding; unchanged if none is inside."""
    inside = [(s, e) for s, e in runs if e > start_s and s < end_s]
    if not inside:
        return start_s, end_s
    return (
        max(start_s, max(0.0, inside[0][0] - _SPEECH_PAD_S)),
        min(end_s, min(total_s, inside[-1][1] + _SPEECH_PAD_S)),
    )


def _pick_clip_by_speech(
    pcm16: bytes,
    samples: np.ndarray,
    runs: list[tuple[float, float]],
    *,
    sample_rate: int,
    min_s: float,
    max_s: float,
    target_s: float,
) -> tuple[bytes, dict[str, Any]]:
    """The best stretch that starts and ends in a pause around speech, at most `max_s` long."""
    total_s = len(samples) / float(sample_rate)
    sub_win = max(240, int(round(sample_rate * 0.025)))
    pad = _SPEECH_PAD_S

    # (start_s, end_s, speech_s, cut_inside_speech) for every run of consecutive stretches
    # that fits in a clip without crossing a long pause.
    candidates: list[tuple[float, float, float, bool]] = []
    for i, (run_start, run_end) in enumerate(runs):
        s0 = max(0.0, run_start - pad)
        speech = 0.0
        for j in range(i, len(runs)):
            if j > i and runs[j][0] - runs[j - 1][1] > _SPEECH_MAX_INNER_GAP_S:
                break
            e1 = min(total_s, runs[j][1] + pad)
            if e1 - s0 > max_s:
                if j == i:
                    # One unbroken stretch longer than a clip: end it at a quiet point below.
                    cut_end = min(total_s, s0 + target_s)
                    candidates.append((s0, cut_end, cut_end - max(s0, run_start), True))
                break
            speech += runs[j][1] - runs[j][0]
            candidates.append((s0, e1, speech, False))

    # Level per 25 ms frame, and which frames Silero called speech.
    n_frames = len(samples) // sub_win
    frames = samples[: n_frames * sub_win].reshape(n_frames, sub_win)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1)) + 1e-6
    frame_peak = np.max(np.abs(frames), axis=1)
    is_speech = np.zeros(n_frames, dtype=bool)
    frame_s = sub_win / float(sample_rate)
    for s, e in runs:
        is_speech[int(s / frame_s) : int(math.ceil(e / frame_s))] = True
    global_floor = (
        float(np.median(frame_rms[~is_speech])) if (~is_speech).sum() >= 8 else None
    )

    def score(s0: float, e1: float, speech: float) -> float:
        f0, f1 = int(s0 / frame_s), max(int(s0 / frame_s) + 1, int(e1 / frame_s))
        rms, sp = frame_rms[f0:f1], is_speech[f0:f1]
        if not sp.any():
            return -1e9
        speech_level = float(np.sqrt(np.mean(rms[sp] ** 2)))
        # Noise between words (music, room, hiss) measured in this clip's own pauses.
        if (~sp).sum() >= 8:
            floor = float(np.median(rms[~sp]))
        elif global_floor is not None:
            floor = global_floor
        else:
            floor = float(np.percentile(rms, 10))
        snr_db = 20.0 * math.log10(speech_level / max(floor, 1e-6))
        clipped = float(np.mean(frame_peak[f0:f1] > 0.98))
        return (
            3.0 * min(speech, target_s) / target_s  # enough speech for a voice
            + 2.0 * min(max(snr_db, 0.0), 40.0) / 40.0  # clean: speech well above the pauses
            + 1.0 * speech / max(e1 - s0, 1e-6)  # little dead air
            - 15.0 * clipped
        )

    best: tuple[float, float, float, bool] | None = None
    best_score = -1e9
    for s0, e1, speech, cut in candidates:
        cand_score = score(s0, e1, speech)
        if cand_score > best_score:
            best_score = cand_score
            best = (s0, e1, speech, cut)

    if best is None or best[2] < _MIN_CLIP_SPEECH_S:
        return b"", {
            "duration_s": 0.0,
            "rms": 0.0,
            "speech_ratio": 0.0,
            "speech_s": round(best[2], 2) if best else 0.0,
            "speech_check": "silero",
            "no_speech": True,
        }

    s0, e1, speech, cut = best
    start_i = int(round(s0 * sample_rate))
    end_i = int(round(e1 * sample_rate))
    if cut:
        min_samples = min(len(samples), int(round(min_s * sample_rate)))
        max_samples = min(len(samples), int(round(max_s * sample_rate)))
        start_i, end_i = _snap_window_to_valleys(
            samples,
            raw_start=start_i,
            raw_end=end_i,
            sample_rate=sample_rate,
            min_samples=min_samples,
            max_samples=max_samples,
        )
        t0, t1 = start_i / float(sample_rate), end_i / float(sample_rate)
        speech = sum(max(0.0, min(e, t1) - max(s, t0)) for s, e in runs)
    final_seg = samples[start_i:end_i]
    final_rms, final_ratio, _, _ = _compute_speech_stats(final_seg, sub_win)
    return pcm16[start_i * 2 : end_i * 2], {
        "start_s": round(start_i / float(sample_rate), 2),
        "duration_s": round((end_i - start_i) / float(sample_rate), 2),
        "rms": round(final_rms, 4),
        "speech_ratio": round(final_ratio, 3),
        "speech_s": round(speech, 2),
        "speech_check": "silero",
    }


def _normalize_voice_clip_with_stats(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    target_rms: float = 0.125,
    peak_ceiling: float = 0.89,
    max_gain: float = 10.0,
) -> tuple[bytes, dict[str, Any]]:
    """Normalize active speech in mono PCM16 and return `(pcm16, receipt_stats)`."""
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even < 4 or sample_rate <= 0:
        return (pcm16[:n_even] if n_even else b""), {
            "gain_factor": 1.0,
            "gain_db": 0.0,
            "normalized": False,
            "rms_before": 0.0,
            "rms_after": 0.0,
        }

    arr = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    in_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0
    arr = arr - float(np.mean(arr))

    frame_len = max(1, int(round(sample_rate * 0.025)))
    n_frames = arr.size // frame_len
    if n_frames >= 4:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_ac = frames - np.mean(frames, axis=1, keepdims=True)
        frame_rms = np.sqrt(np.mean(frame_ac * frame_ac, axis=1) + 1e-12)
        peak_rms = float(np.max(frame_rms))
        if peak_rms < 1e-4:
            return pcm16[:n_even], {
                "gain_factor": 1.0,
                "gain_db": 0.0,
                "normalized": False,
                "rms_before": round(in_rms, 4),
                "rms_after": round(in_rms, 4),
            }
        noise_floor = float(np.percentile(frame_rms, 15))
        active_thresh = min(peak_rms * 0.5, max(noise_floor * 2.5, peak_rms * 0.12))
        active_mask = frame_rms >= active_thresh
        if np.any(active_mask):
            active_rms = float(np.sqrt(np.mean(frame_rms[active_mask] ** 2) + 1e-12))
        else:
            active_rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    else:
        active_rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))

    peak = float(np.max(np.abs(arr)))
    if active_rms < 0.002 or peak <= 0.0:
        return pcm16[:n_even], {
            "gain_factor": 1.0,
            "gain_db": 0.0,
            "normalized": False,
            "rms_before": round(in_rms, 4),
            "rms_after": round(in_rms, 4),
        }

    gain = min(target_rms / active_rms, max_gain, peak_ceiling / peak)
    if 0.95 <= gain <= 1.05:
        return pcm16[:n_even], {
            "gain_factor": 1.0,
            "gain_db": 0.0,
            "normalized": False,
            "rms_before": round(in_rms, 4),
            "rms_after": round(in_rms, 4),
        }

    scaled = np.clip(np.round(arr * gain * 32768.0), -32768.0, 32767.0).astype("<i2")
    out_arr = scaled.astype(np.float32) / 32768.0
    out_rms = float(np.sqrt(np.mean(out_arr * out_arr))) if out_arr.size > 0 else 0.0
    gain_db = round(20.0 * math.log10(max(gain, 1e-6)), 1)
    return scaled.tobytes(), {
        "gain_factor": float(gain),
        "gain_db": gain_db,
        "normalized": True,
        "rms_before": round(in_rms, 4),
        "rms_after": round(out_rms, 4),
    }


def normalize_voice_clip_pcm16(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    target_rms: float = 0.125,
    peak_ceiling: float = 0.89,
    max_gain: float = 10.0,
) -> bytes:
    """Normalize active speech in an extracted mono PCM16 voice clip.

    Runs *after* window cutting so a loud transient elsewhere in a long source
    video cannot prevent normalization of the chosen 6-10 s reference clip.
    Removes DC offset, measures active-speech RMS on 25 ms frames, and scales
    toward ~-18 dBFS under a -1 dBFS peak ceiling with a +20 dB gain cap so
    near-silent clips are never boosted into loud hiss.
    """
    norm, _stats = _normalize_voice_clip_with_stats(
        pcm16,
        sample_rate=sample_rate,
        target_rms=target_rms,
        peak_ceiling=peak_ceiling,
        max_gain=max_gain,
    )
    return norm


def normalize_voice_wav_bytes_with_stats(wav_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
    """Level active speech in a PCM16 WAV upload/recording and return `(wav_bytes, receipt_meta)`."""
    import io
    import wave

    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return wav_bytes, {}
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError, ValueError):
        return wav_bytes, {}

    if sampwidth != 2 or n_channels not in (1, 2) or sr <= 0 or len(raw_frames) < 4:
        return wav_bytes, {}

    if n_channels == 2:
        n_even = len(raw_frames) - (len(raw_frames) % 4)
        if n_even < 4:
            return wav_bytes, {}
        stereo = np.frombuffer(raw_frames[:n_even], dtype="<i2").reshape(-1, 2).astype(np.float32)
        mono_pcm = np.clip(np.round(stereo.mean(axis=1)), -32768.0, 32767.0).astype("<i2").tobytes()
    else:
        mono_pcm = raw_frames

    dur_s = round((len(mono_pcm) / 2.0) / float(sr), 2)
    norm_pcm, stats = _normalize_voice_clip_with_stats(mono_pcm, sample_rate=sr)
    receipt = {
        "duration_s": dur_s,
        "source_duration_s": dur_s,
        "gain_db": stats["gain_db"],
        "normalized": stats["normalized"],
        "rms": stats["rms_after"],
        "sample_rate": sr,
    }
    if n_channels == 1 and not stats["normalized"]:
        return wav_bytes, receipt

    from talking_head.audio_utils import pcm16_to_wav_bytes

    return pcm16_to_wav_bytes(norm_pcm, sample_rate=sr, channels=1), receipt


def normalize_voice_wav_bytes(wav_bytes: bytes) -> bytes:
    """Level active speech in a PCM16 WAV upload/recording for cleaner voice cloning.

    Folds stereo PCM16 to mono and applies `normalize_voice_clip_pcm16`. Non-PCM16
    or unreadable WAV payloads are returned unchanged rather than failing uploads.
    """
    out, _meta = normalize_voice_wav_bytes_with_stats(wav_bytes)
    return out


def _finalize_voice_clip(
    clip: bytes,
    meta: dict[str, Any],
    *,
    sample_rate: int,
    source_duration_s: float | None = None,
    pre_gain: float = 1.0,
) -> tuple[bytes, dict[str, Any]]:
    extra: dict[str, Any] = {}
    if source_duration_s is not None:
        extra["source_duration_s"] = round(float(source_duration_s), 2)
    if not clip:
        return clip, ({**meta, **extra} if extra else meta)
    clean_pre = max(1e-3, float(pre_gain))
    # Cap combined decode pre-gain * post-cut gain at 10.0x (+20 dB) so quiet noise never double-boosts.
    stage2_max_gain = max(1.0, 10.0 / max(1.0, clean_pre))
    norm, stats = _normalize_voice_clip_with_stats(
        clip, sample_rate=sample_rate, max_gain=stage2_max_gain
    )
    total_gain = clean_pre * float(stats.get("gain_factor", 1.0))
    total_gain_db = round(20.0 * math.log10(max(total_gain, 1e-6)), 1)
    was_normalized = bool(stats["normalized"] or abs(total_gain - 1.0) > 0.05)
    out_meta = {
        **meta,
        **extra,
        "gain_db": 0.0 if not was_normalized else total_gain_db,
        "normalized": was_normalized,
    }
    if stats["normalized"]:
        out_meta["rms"] = stats["rms_after"]
    return norm, out_meta


def pick_clean_voice_clip(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    min_s: float = VOICE_CLIP_MIN_S,
    max_s: float = VOICE_CLIP_MAX_S,
    target_s: float = VOICE_CLIP_TARGET_S,
    silero_path: str | None = None,
    pre_gain: float = 1.0,
) -> tuple[bytes, dict[str, Any]]:
    """Select a `~8.5 s` (`[min_s, max_s]`) voice clip from mono PCM16.

    With `silero_path` (the `[vad] silero_onnx_path` model) the clip starts and ends in a pause
    around detected speech, short uploads included, and no clip is returned when there is no
    speech (`no_speech` in the metadata). Without it, or when the model cannot be loaded, the
    clip is the loudest pause-aligned window, as before (`speech_check` is "off").
    """
    n_even = len(pcm16) - (len(pcm16) % 2)
    source_duration_s = (n_even / 2.0) / float(sample_rate) if (n_even > 0 and sample_rate > 0) else 0.0
    if n_even >= 200:
        runs = find_speech_runs(pcm16[:n_even], sample_rate=sample_rate, silero_path=silero_path)
        if runs is not None:
            samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
            clip, meta = _pick_clip_by_speech(
                pcm16[:n_even],
                samples,
                runs,
                sample_rate=sample_rate,
                min_s=min_s,
                max_s=max_s,
                target_s=target_s,
            )
            return _finalize_voice_clip(
                clip,
                meta,
                sample_rate=sample_rate,
                source_duration_s=source_duration_s,
                pre_gain=pre_gain,
            )
    clip, meta = _pick_clip_by_energy(
        pcm16, sample_rate=sample_rate, min_s=min_s, max_s=max_s, target_s=target_s
    )
    return _finalize_voice_clip(
        clip,
        {**meta, "speech_check": "off"},
        sample_rate=sample_rate,
        source_duration_s=source_duration_s,
        pre_gain=pre_gain,
    )


def _pick_clip_by_energy(
    pcm16: bytes,
    *,
    sample_rate: int = 24000,
    min_s: float = 6.0,
    max_s: float = 10.0,
    target_s: float = 8.5,
) -> tuple[bytes, dict[str, float]]:
    """The loudest pause-aligned `~8.5 s` window by level alone (no speech detection)."""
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


async def _embed_probe_texts(
    embedder: Any, texts: list[str], *, for_audio: bool = False
) -> np.ndarray:
    fn = (
        getattr(embedder, "embed_texts_for_audio", embedder.embed_texts)
        if for_audio
        else embedder.embed_texts
    )
    try:
        mat = await fn(texts, task="query")
    except TypeError:
        mat = await fn(texts)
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
    min_s: float = VOICE_CLIP_MIN_S,
    max_s: float = VOICE_CLIP_MAX_S,
    target_s: float = VOICE_CLIP_TARGET_S,
    stride_s: float = 3.0,
    probe_scale: float = 16.0,
    silero_path: str | None = None,
    pre_gain: float = 1.0,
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
            pcm16,
            sample_rate=sample_rate,
            min_s=min_s,
            max_s=max_s,
            target_s=target_s,
            silero_path=silero_path,
            pre_gain=pre_gain,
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
        text_vecs = await _embed_probe_texts(embedder, prompt_texts, for_audio=True)
        pos_vecs = text_vecs[:n_pos]
        neg_vecs = text_vecs[n_pos:]

        windows = await embedder.embed_audio_windows(wav_16k, seconds=win_s, stride=stride_s)
    except Exception as exc:
        logger.warning("Semantic voice-clip scoring skipped (falling back to SNR heuristic): %s", exc)
        return pick_clean_voice_clip(
            pcm16,
            sample_rate=sample_rate,
            min_s=min_s,
            max_s=max_s,
            target_s=target_s,
            silero_path=silero_path,
            pre_gain=pre_gain,
        )

    valid_windows = [
        w for w in windows if (float(w.end_s) - float(w.start_s)) >= max(MIN_AUDIO_PROBE_SECONDS, 1.0)
    ]
    if not valid_windows:
        return pick_clean_voice_clip(
            pcm16,
            sample_rate=sample_rate,
            min_s=min_s,
            max_s=max_s,
            target_s=target_s,
            silero_path=silero_path,
            pre_gain=pre_gain,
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
    # Drop silence at the window's edges the same way the plain picker does.
    speech_check = "off"
    runs = find_speech_runs(pcm16[:n_even], sample_rate=sample_rate, silero_path=silero_path)
    if runs is not None:
        speech_check = "silero"
        t0, t1 = _trim_to_speech(
            runs,
            snapped_start / float(sample_rate),
            snapped_end / float(sample_rate),
            len(samples) / float(sample_rate),
        )
        speech_in_window = sum(max(0.0, min(e, t1) - max(s, t0)) for s, e in runs)
        if speech_in_window < _MIN_CLIP_SPEECH_S:
            total_speech = sum(max(0.0, e - s) for s, e in runs)
            if total_speech < _MIN_CLIP_SPEECH_S:
                return b"", {
                    "duration_s": 0.0,
                    "rms": 0.0,
                    "speech_ratio": 0.0,
                    "speech_s": round(total_speech, 2),
                    "speech_check": "silero",
                    "no_speech": True,
                    "source_duration_s": round(total_s, 2),
                    "pre_gain": round(float(pre_gain), 3),
                }
            clip, meta = _pick_clip_by_speech(
                pcm16[:n_even],
                samples,
                runs,
                sample_rate=sample_rate,
                min_s=min_s,
                max_s=max_s,
                target_s=target_s,
            )
            return _finalize_voice_clip(
                clip,
                meta,
                sample_rate=sample_rate,
                source_duration_s=total_s,
                pre_gain=pre_gain,
            )
        snapped_start, snapped_end = int(round(t0 * sample_rate)), int(round(t1 * sample_rate))

    final_seg = samples[snapped_start:snapped_end]
    final_rms, final_ratio, _, _ = _compute_speech_stats(final_seg, sub_win)
    chosen = pcm16[snapped_start * 2 : snapped_end * 2]
    return _finalize_voice_clip(
        chosen,
        {
            "start_s": round(snapped_start / float(sample_rate), 2),
            "duration_s": round((snapped_end - snapped_start) / float(sample_rate), 2),
            "rms": round(final_rms, 4),
            "speech_ratio": round(final_ratio, 3),
            "semantic_clean_score": round(best_sem_score, 3),
            "selector": "embedding_audio_windows",
            "speech_check": speech_check,
        },
        sample_rate=sample_rate,
        source_duration_s=total_s,
        pre_gain=pre_gain,
    )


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
        val = find_xml_tag(raw_text, tag)
        if val is not None:
            parsed[tag] = val

    if not partial and "system_prompt" not in parsed:
        clean = raw_text.strip()
        if clean:
            parsed["system_prompt"] = clean
    return parsed
