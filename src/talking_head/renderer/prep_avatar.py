"""One-command avatar loop preprocessor for MuseTalk 1.5 (`talking-head-prep-avatar`).

Converts any 5-15s idle portrait MP4 (e.g., generated with MiniMax H3 6-step or
Google Gemini Omni 1.2 Flash) into a ready-to-stream MuseTalk 1.5 avatar kit:

    <out_dir>/
      full_imgs/            # 25 FPS ping-ponged (or forward) RGB/BGR frames
      mask/                 # Soft lower-face blending masks
      coords.pkl            # [x1, y1, x2, y2] face bounding boxes per frame
      mask_coords.pkl       # [x_s, y_s, x_e, y_e] blend crop coordinates per frame
      latents.pt            # Pre-encoded SD-VAE face latents
      preview_inpaint.jpg   # First frame with inpaint box drawn for visual sanity check
      meta.json             # Resolution, FPS, frame count, loop mode

Default face detector (`--detector yunet`):
- Uses OpenCV's built-in `cv2.FaceDetectorYN` (YuNet, ~230 KB ONNX, MIT license)
  with temporal box smoothing — runs natively on **Python 3.14 + latest PyTorch**
  with ZERO OpenMMLab (`mmcv` / `mmdet` / `mmpose`) or `mediapipe` dependencies.

Usage on the RTX 4090 box:
    talking-head-prep-avatar \
        --video /path/to/ms_sterling_idle.mp4 \
        --out-dir ./avatars/teacher \
        --musetalk-repo ./vendor/musetalk-stack/MuseTalk
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


def sample_video_indices(src_frame_count: int, src_fps: float, target_fps: int) -> list[int]:
    """Compute source frame indices that resample `src_fps` cleanly to `target_fps`."""
    if src_frame_count <= 0:
        return []
    if src_fps <= 0 or abs(src_fps - target_fps) < 0.25:
        return list(range(src_frame_count))
    duration_s = src_frame_count / src_fps
    out_count = max(1, int(round(duration_s * target_fps)))
    indices = [
        min(src_frame_count - 1, int(round(i * (src_fps / target_fps)))) for i in range(out_count)
    ]
    return indices


def build_cycle_frames(frames: list[Any], *, ping_pong: bool = True) -> list[Any]:
    """Build a seamless loop cycle (forward + reversed interior when `ping_pong=True`)."""
    if not ping_pong or len(frames) <= 2:
        return list(frames)
    return list(frames) + list(frames[-2:0:-1])


def yunet_face_to_musetalk_bbox(
    face_row: np.ndarray | list[float],
    img_w: int,
    img_h: int,
    *,
    bbox_shift: int = 0,
) -> tuple[int, int, int, int]:
    """Convert a YuNet detection row `[x, y, bw, bh, ...]` into a MuseTalk-aligned face crop.

    Expands slightly laterally and below the chin so MuseTalk's 256x256 lower-face
    inpainting has clean jaw/neck margin without clipping open-mouth vowels.
    """
    x, y, bw, bh = (float(face_row[0]), float(face_row[1]), float(face_row[2]), float(face_row[3]))
    pad_x = bw * 0.14
    pad_top = bh * 0.08
    pad_bot = bh * 0.18 + float(bbox_shift)

    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_top)))
    x2 = min(img_w, int(round(x + bw + pad_x)))
    y2 = min(img_h, int(round(y + bh + pad_bot)))
    return (x1, y1, max(x1 + 2, x2), max(y1 + 2, y2))


def smooth_bboxes(
    coords: list[tuple[int, int, int, int]], *, alpha: float = 0.35
) -> list[tuple[int, int, int, int]]:
    """Apply exponential moving-average smoothing to eliminate 1-2 px detector jitter."""
    if len(coords) <= 1 or alpha >= 1.0:
        return list(coords)
    smoothed: list[tuple[int, int, int, int]] = [coords[0]]
    cur = np.array(coords[0], dtype=np.float64)
    for box in coords[1:]:
        cur = alpha * np.array(box, dtype=np.float64) + (1.0 - alpha) * cur
        x1, y1, x2, y2 = (int(round(v)) for v in cur)
        smoothed.append((x1, y1, max(x1 + 2, x2), max(y1 + 2, y2)))
    return smoothed


def _resolve_yunet_model(yunet_model: Path | None, musetalk_repo: Path | None) -> Path:
    """Locate or auto-download the ~230 KB OpenCV YuNet ONNX face detector."""
    if yunet_model is not None and yunet_model.is_file():
        return yunet_model.resolve()

    candidates: list[Path] = []
    if musetalk_repo is not None:
        candidates.append(musetalk_repo / "models" / "yunet" / YUNET_FILENAME)
    candidates.append(Path.cwd() / "models" / "yunet" / YUNET_FILENAME)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    target = yunet_model or candidates[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[prep-avatar] Downloading OpenCV YuNet face detector (~230 KB) -> {target}")
    urllib.request.urlretrieve(YUNET_MODEL_URL, str(target))
    return target.resolve()


def _extract_bboxes_yunet(
    frames_bgr: list[np.ndarray],
    *,
    yunet_model_path: Path,
    bbox_shift: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Extract temporally smoothed face bboxes via OpenCV's built-in YuNet DNN (Python 3.14 native)."""
    import cv2  # type: ignore[import-not-found]

    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError(
            "Installed OpenCV build lacks cv2.FaceDetectorYN. "
            "Install `opencv-python-headless>=4.10.0`."
        )

    h, w = frames_bgr[0].shape[:2]
    detector = cv2.FaceDetectorYN.create(
        str(yunet_model_path), "", (w, h), score_threshold=0.6, nms_threshold=0.3, top_k=5
    )

    coords: list[tuple[int, int, int, int]] = []
    last_good: tuple[int, int, int, int] | None = None
    for idx, bgr in enumerate(frames_bgr):
        fh, fw = bgr.shape[:2]
        if (fw, fh) != (w, h):
            w, h = fw, fh
            detector.setInputSize((w, h))
        _, faces = detector.detect(bgr)
        if faces is not None and len(faces) > 0:
            # Pick largest / highest-confidence primary speaker face
            best = max(faces, key=lambda r: float(r[2]) * float(r[3]) * float(r[14]))
            last_good = yunet_face_to_musetalk_bbox(best, fw, fh, bbox_shift=bbox_shift)
            coords.append(last_good)
        elif last_good is not None:
            coords.append(last_good)
        else:
            raise RuntimeError(
                f"YuNet detected no face in frame {idx}; verify the subject faces the camera."
            )
    return smooth_bboxes(coords, alpha=0.35)


def _extract_bboxes_mediapipe(
    img_paths: list[Path], *, bbox_shift: int = 0
) -> list[tuple[int, int, int, int]]:
    """Optional face bbox extractor using MediaPipe Face Mesh."""
    import cv2  # type: ignore[import-not-found]
    import mediapipe as mp  # type: ignore[import-not-found]

    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "Installed mediapipe build removed `mp.solutions`. "
            "Re-run with the default `--detector yunet` (OpenCV built-in YuNet)."
        )

    coords: list[tuple[int, int, int, int]] = []
    last_good: tuple[int, int, int, int] | None = None

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as mesh:
        for p in img_paths:
            bgr = cv2.imread(str(p))
            h, w = bgr.shape[:2]
            res = mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0].landmark
                xs = [int(lm.x * w) for lm in lms]
                ys = [int(lm.y * h) for lm in lms]
                pad_x = int((max(xs) - min(xs)) * 0.12)
                pad_top = int((max(ys) - min(ys)) * 0.08)
                pad_bot = int((max(ys) - min(ys)) * 0.14) + bbox_shift
                x1 = max(0, min(xs) - pad_x)
                y1 = max(0, min(ys) - pad_top)
                x2 = min(w, max(xs) + pad_x)
                y2 = min(h, max(ys) + pad_bot)
                last_good = (x1, y1, x2, y2)
                coords.append(last_good)
            elif last_good is not None:
                coords.append(last_good)
            else:
                raise RuntimeError(
                    f"MediaPipe detected no face in {p}; check your idle video framing."
                )
    return smooth_bboxes(coords, alpha=0.35)


def _make_elliptical_lower_face_mask(
    frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Generate a feathered lower-face blend mask when BiSeNet face parsing is unavailable."""
    import cv2  # type: ignore[import-not-found]

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad = max(8, int(min(bw, bh) * 0.15))
    x_s, y_s = max(0, x1 - pad), max(0, y1 - pad)
    x_e, y_e = min(w, x2 + pad), min(h, y2 + pad)

    mask = np.zeros((y_e - y_s, x_e - x_s), dtype=np.uint8)
    cx = (x1 + x2) // 2 - x_s
    cy = int(y1 + bh * 0.68) - y_s
    rx = max(4, int(bw * 0.42))
    ry = max(4, int(bh * 0.30))
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    k = max(5, (min(bw, bh) // 10) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask, (x_s, y_s, x_e, y_e)


def prepare_avatar_kit(
    *,
    video_path: Path,
    out_dir: Path,
    musetalk_repo: Path | None,
    target_fps: int = 25,
    max_seconds: float = 12.0,
    ping_pong: bool = True,
    bbox_shift: int = 0,
    detector: str = "yunet",
    yunet_model: Path | None = None,
    musetalk_version: str = "v15",
    dry_run_frames: bool = False,
) -> dict[str, Any]:
    """Extract frames, face bboxes, blend masks, and VAE latents into `out_dir`."""
    import cv2  # type: ignore[import-not-found]

    video_path = video_path.resolve()
    out_dir = out_dir.resolve()
    if musetalk_repo is not None:
        musetalk_repo = musetalk_repo.resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Idle loop video not found: {video_path}")

    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or target_fps)
    raw_frames: list[np.ndarray] = []
    max_src_frames = int(round(max_seconds * src_fps)) if max_seconds > 0 else 10_000
    while len(raw_frames) < max_src_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        raw_frames.append(bgr)
    cap.release()
    if not raw_frames:
        raise RuntimeError(f"No frames decoded from {video_path}")

    sampled_idx = sample_video_indices(len(raw_frames), src_fps, target_fps)
    sampled_frames = [raw_frames[i] for i in sampled_idx]
    cycled_frames = build_cycle_frames(sampled_frames, ping_pong=ping_pong)

    full_imgs_dir = out_dir / "full_imgs"
    mask_dir = out_dir / "mask"
    full_imgs_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    img_paths: list[Path] = []
    for i, frame in enumerate(cycled_frames):
        p = full_imgs_dir / f"{i:08d}.png"
        cv2.imwrite(str(p), frame)
        img_paths.append(p)

    h, w = cycled_frames[0].shape[:2]
    meta: dict[str, Any] = {
        "source_video": str(video_path),
        "width": w,
        "height": h,
        "src_fps": round(src_fps, 2),
        "target_fps": target_fps,
        "base_frames": len(sampled_frames),
        "cycle_frames": len(cycled_frames),
        "ping_pong": ping_pong,
        "musetalk_version": musetalk_version,
        "detector": detector,
        "dry_run_frames": dry_run_frames,
    }

    if dry_run_frames:
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    if musetalk_repo is None or not musetalk_repo.exists():
        raise RuntimeError(
            "Pass --musetalk-repo /path/to/MuseTalk to compute MuseTalk 1.5 VAE latents and masks."
        )

    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to pre-encode MuseTalk 1.5 latents.")

    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    if str(musetalk_repo) not in sys.path:
        sys.path.insert(0, str(musetalk_repo))

    from musetalk.utils.utils import load_all_model  # type: ignore[import-not-found]
    from talking_head.renderer.musetalk_backend import _pushd, _unpack_musetalk_models

    # 1. Detect face bounding boxes (default: OpenCV YuNet -> zero OpenMMLab/Python 3.10 lock-in)
    used_detector = detector
    coords: list[tuple[int, int, int, int]] = []
    if detector in ("yunet", "auto"):
        yunet_path = _resolve_yunet_model(yunet_model, musetalk_repo)
        coords = _extract_bboxes_yunet(
            cycled_frames, yunet_model_path=yunet_path, bbox_shift=bbox_shift
        )
        used_detector = "yunet"
    elif detector == "musetalk":
        with _pushd(musetalk_repo):
            from musetalk.utils.preprocessing import get_landmark_and_bbox  # type: ignore[import-not-found]

            coord_list, _ = get_landmark_and_bbox([str(p) for p in img_paths], bbox_shift)
        coords = [tuple(int(v) for v in c) for c in coord_list]
        used_detector = "musetalk"
    else:
        coords = _extract_bboxes_mediapipe(img_paths, bbox_shift=bbox_shift)
        used_detector = "mediapipe"

    valid_fallback = next((c for c in coords if c[2] > c[0] and c[3] > c[1]), None)
    if valid_fallback is None:
        raise RuntimeError("No valid face bounding boxes detected in video.")
    coords = [c if (c[2] > c[0] and c[3] > c[1]) else valid_fallback for c in coords]

    # 2. Load MuseTalk SD-VAE & compute per-frame latents + face-parsing masks
    is_v15 = musetalk_version == "v15"
    unet_path = (
        musetalk_repo / "models" / "musetalkV15" / "unet.pth"
        if is_v15
        else musetalk_repo / "models" / "musetalk" / "pytorch_model.bin"
    )
    unet_cfg = (
        musetalk_repo / "models" / "musetalkV15" / "musetalk.json"
        if is_v15
        else musetalk_repo / "models" / "musetalk" / "musetalk.json"
    )
    vae_dir = musetalk_repo / "models" / "sd-vae"
    device = torch.device("cuda:0")
    with _pushd(musetalk_repo):
        loaded = load_all_model(
            unet_model_path=str(unet_path),
            vae_type=vae_dir.name,
            unet_config=str(unet_cfg),
            device=device,
        )
        vae, _, _ = _unpack_musetalk_models(loaded)

        fp_parser = None
        get_image_prepare_material = None
        try:
            from musetalk.utils.blending import get_image_prepare_material as _gipm  # type: ignore[import-not-found]
            from musetalk.utils.face_parsing import FaceParsing  # type: ignore[import-not-found]

            fp_parser = (
                FaceParsing(left_cheek_width=90, right_cheek_width=90) if is_v15 else FaceParsing()
            )
            get_image_prepare_material = _gipm
        except Exception as exc:
            print(f"[prep-avatar] FaceParsing unavailable ({exc}); using feathered elliptical masks.")

    latents: list[Any] = []
    mask_coords: list[tuple[int, int, int, int]] = []
    for i, (frame_bgr, bbox) in enumerate(zip(cycled_frames, coords)):
        x1, y1, x2, y2 = bbox
        crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        latent = vae.get_latents_for_unet(crop)
        latents.append(latent.detach().cpu())

        if get_image_prepare_material is not None and fp_parser is not None:
            mask, crop_box = get_image_prepare_material(
                frame_bgr, list(bbox), fp=fp_parser, mode="jaw"
            )
            crop_tuple = tuple(int(v) for v in crop_box)
        else:
            mask, crop_tuple = _make_elliptical_lower_face_mask(frame_bgr, bbox)

        mask_arr = np.asarray(mask)
        if mask_arr.dtype != np.uint8:
            mask_arr = mask_arr.astype(np.uint8)
        cv2.imwrite(str(mask_dir / f"{i:08d}.png"), mask_arr)
        mask_coords.append(crop_tuple)

    with (out_dir / "coords.pkl").open("wb") as f:
        pickle.dump(coords, f)
    with (out_dir / "mask_coords.pkl").open("wb") as f:
        pickle.dump(mask_coords, f)
    torch.save(latents, str(out_dir / "latents.pt"))

    # Write a visual sanity-check preview of frame 0 with the live inpaint box drawn
    from talking_head.renderer.musetalk_backend import draw_inpaint_box_bgr

    preview = draw_inpaint_box_bgr(cycled_frames[0], coords[0])
    cv2.imwrite(str(out_dir / "preview_inpaint.jpg"), preview)

    meta["detector"] = used_detector
    meta["prep_seconds"] = round(time.perf_counter() - t0, 2)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess a 5-15s idle portrait MP4 into a MuseTalk 1.5 avatar kit."
    )
    parser.add_argument("--video", type=Path, required=True, help="Source idle portrait MP4")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output avatar kit directory")
    parser.add_argument(
        "--musetalk-repo",
        type=Path,
        default=None,
        help="Local clone of TMElyralab/MuseTalk (required unless --dry-run-frames)",
    )
    parser.add_argument("--fps", type=int, default=25, help="Target video FPS (default 25)")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=12.0,
        help="Trim source clip to at most N seconds before ping-pong cycling (default 12)",
    )
    parser.add_argument(
        "--no-ping-pong",
        action="store_true",
        help="Disable ping-pong loop mirroring (use forward loop only)",
    )
    parser.add_argument("--bbox-shift", type=int, default=0, help="MuseTalk jaw-margin shift")
    parser.add_argument(
        "--detector",
        choices=["yunet", "auto", "musetalk", "mediapipe"],
        default="yunet",
        help="Face detector backend (default: yunet -> OpenCV built-in YuNet, Python 3.14 native)",
    )
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=None,
        help="Optional local path to face_detection_yunet_2023mar.onnx (auto-downloaded if omitted)",
    )
    parser.add_argument("--version", choices=["v15", "v1"], default="v15")
    parser.add_argument(
        "--dry-run-frames",
        action="store_true",
        help="Extract resampled loop frames only (no CUDA/MuseTalk needed)",
    )
    args = parser.parse_args()

    meta = prepare_avatar_kit(
        video_path=args.video,
        out_dir=args.out_dir,
        musetalk_repo=args.musetalk_repo,
        target_fps=args.fps,
        max_seconds=args.max_seconds,
        ping_pong=not args.no_ping_pong,
        bbox_shift=args.bbox_shift,
        detector=args.detector,
        yunet_model=args.yunet_model,
        musetalk_version=args.version,
        dry_run_frames=args.dry_run_frames,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
