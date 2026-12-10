"""RTX 4090 MuseTalk 1.5 backend (prepared 1080p idle loop + real-time lower-face lip-sync).

Architecture:
- Consumes a prepared MuseTalk avatar kit directory created by
  `talking-head-prep-avatar` (or MuseTalk's `scripts/realtime_inference.py`),
  holding `full_imgs/`, `mask/`, `coords.pkl`, `mask_coords.pkl`, and `latents.pt`.
- Also supports multi-persona hot-swap: if `musetalk_avatar_dir` is a parent
  folder containing `<persona_id>/latents.pt` subdirectories (e.g. `teacher/`,
  `babushka/`, `interviewer/`), switching persona in the X-Ray UI swaps the active
  1080p avatar kit live.
- Resamples incoming streaming PCM16 (e.g. 24 kHz from Qwen3-TTS) -> 16 kHz float32,
  maintains a sliding left-context audio buffer across chunks for seamless lip
  transitions, extracts Whisper-tiny encoder features in memory, runs single-step
  MuseTalk 1.5 U-Net + VAE decoding in FP16 on CUDA, and blends the 256x256 lower
  face back into the 1080p idle frame.
- When `show_inpaint_box` is toggled ON in the X-Ray HUD, overlays the exact live
  `[x1, y1, x2, y2]` face-crop bounding box so viewers immediately see that only
  the lower face is being synthesized over a looping video.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import pickle
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import numpy as np
from PIL import Image, ImageDraw

from talking_head.audio_utils import resample_pcm16_to_16k_float32  # noqa: F401
from talking_head.config import RendererConfig
from talking_head.protocol import BoundedIdSet, RenderedFrameEvent
from talking_head.renderer.base import AvatarBackend, query_cuda_vram_mb

logger = logging.getLogger(__name__)
_WHISPER_SR = 16000


@contextmanager
def _pushd(target: Path) -> Iterator[None]:
    """Temporarily chdir into `target` because upstream MuseTalk loads `./models/...` relative to CWD."""
    prev = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev)


def _unpack_musetalk_models(loaded: Any) -> tuple[Any, Any, Any]:
    """Accept both MuseTalk v1.5's 3-tuple `(vae, unet, pe)` and v1.0's 4-tuple `(_, vae, unet, pe)`."""
    if isinstance(loaded, tuple) and len(loaded) == 4:
        _, vae, unet, pe = loaded
        return vae, unet, pe
    if isinstance(loaded, tuple) and len(loaded) == 3:
        vae, unet, pe = loaded
        return vae, unet, pe
    raise RuntimeError(f"Unexpected load_all_model() return shape: {type(loaded)}")


@dataclass
class TurnAudioWindow:
    """Per-turn streaming audio accumulator aligned to video frame boundaries.

    Stores both the original-rate PCM16 bytes (for lossless browser playback) and
    resampled 16 kHz float32 samples (for Whisper feature extraction), plus a short
    left-context tail from the previous chunk so phoneme transitions stay smooth.
    """

    fps: int = 25
    src_sample_rate: int = 24000
    context_frames_left: int = 2
    pcm16_buf: bytearray = field(default_factory=bytearray)
    f16k_buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    left_context_16k: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    pts_ms: float = 0.0

    @property
    def samples_per_frame_16k(self) -> int:
        return max(1, int(round(_WHISPER_SR / float(self.fps))))

    @property
    def bytes_per_frame_src(self) -> int:
        samples = max(1, int(round(self.src_sample_rate / float(self.fps))))
        return samples * 2

    def push(self, pcm16: bytes, sample_rate: int) -> None:
        if not pcm16:
            return
        self.src_sample_rate = sample_rate
        self.pcm16_buf.extend(pcm16)
        f16k = resample_pcm16_to_16k_float32(pcm16, sample_rate)
        if len(f16k):
            self.f16k_buf = np.concatenate([self.f16k_buf, f16k])

    def pop_ready(self, *, flush: bool = False) -> tuple[int, np.ndarray, list[bytes], int]:
        """Pop complete video frames' worth of audio.

        Returns `(num_frames, audio_16k_with_left_ctx, src_pcm_slices, left_ctx_frames)`.
        """
        spf16 = self.samples_per_frame_16k
        bpf_src = self.bytes_per_frame_src

        if flush and len(self.f16k_buf) > 0:
            rem16 = len(self.f16k_buf) % spf16
            if rem16 != 0:
                pad16 = np.zeros(spf16 - rem16, dtype=np.float32)
                self.f16k_buf = np.concatenate([self.f16k_buf, pad16])
            rem_src = len(self.pcm16_buf) % bpf_src
            if rem_src != 0:
                self.pcm16_buf.extend(b"\x00" * (bpf_src - rem_src))

        n_frames_16k = len(self.f16k_buf) // spf16
        n_frames_src = len(self.pcm16_buf) // bpf_src if self.pcm16_buf else n_frames_16k
        num_frames = min(n_frames_16k, n_frames_src) if not flush else max(n_frames_16k, 0)
        if num_frames <= 0:
            return 0, np.zeros(0, dtype=np.float32), [], 0

        take_16k = num_frames * spf16
        cur_16k = self.f16k_buf[:take_16k]
        self.f16k_buf = self.f16k_buf[take_16k:]

        pcm_slices: list[bytes] = []
        for _ in range(num_frames):
            if len(self.pcm16_buf) >= bpf_src:
                pcm_slices.append(bytes(self.pcm16_buf[:bpf_src]))
                del self.pcm16_buf[:bpf_src]
            elif len(self.pcm16_buf) > 0:
                chunk = bytes(self.pcm16_buf) + b"\x00" * (bpf_src - len(self.pcm16_buf))
                self.pcm16_buf.clear()
                pcm_slices.append(chunk)
            else:
                pcm_slices.append(b"\x00" * bpf_src)

        left_ctx = self.left_context_16k
        left_ctx_frames = len(left_ctx) // spf16
        combined = np.concatenate([left_ctx, cur_16k]) if len(left_ctx) else cur_16k

        max_ctx_samples = self.context_frames_left * spf16
        if max_ctx_samples > 0:
            self.left_context_16k = combined[-max_ctx_samples:].copy()
        else:
            self.left_context_16k = np.zeros(0, dtype=np.float32)

        return num_frames, combined, pcm_slices, left_ctx_frames


@dataclass
class PreparedAvatarKit:
    """In-memory MuseTalk 1.5 avatar assets loaded from a prepared kit directory."""

    avatar_dir: Path
    frames_bgr: list[np.ndarray]
    masks: list[np.ndarray]
    coords: list[tuple[int, int, int, int]]
    mask_coords: list[tuple[int, int, int, int]]
    latents: list[Any]

    @property
    def cycle_len(self) -> int:
        return len(self.latents)

    @classmethod
    def is_valid_dir(cls, path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "latents.pt").is_file()
            and (path / "coords.pkl").is_file()
            and (path / "mask_coords.pkl").is_file()
            and (path / "full_imgs").is_dir()
            and (path / "mask").is_dir()
        )

    @classmethod
    def load(cls, avatar_dir: Path) -> "PreparedAvatarKit":
        import cv2  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        if not cls.is_valid_dir(avatar_dir):
            raise RuntimeError(
                f"Prepared MuseTalk avatar kit incomplete at {avatar_dir}. "
                "Expected full_imgs/, mask/, latents.pt, coords.pkl, mask_coords.pkl. "
                "Run `talking-head-prep-avatar --video <idle.mp4> --out-dir <dir> --musetalk-repo <repo>`."
            )

        def _sorted_imgs(folder: Path) -> list[Path]:
            paths = [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            return sorted(paths, key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.name))

        img_paths = _sorted_imgs(avatar_dir / "full_imgs")
        mask_paths = _sorted_imgs(avatar_dir / "mask")
        if not img_paths or not mask_paths:
            raise RuntimeError(f"Empty full_imgs/ or mask/ in prepared avatar kit {avatar_dir}")

        frames_bgr = []
        for p in img_paths:
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"Failed to decode frame {p}")
            frames_bgr.append(img)

        masks = []
        for p in mask_paths:
            m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if m is None:
                raise RuntimeError(f"Failed to decode mask {p}")
            masks.append(m)

        with (avatar_dir / "coords.pkl").open("rb") as f:
            coords = [tuple(int(v) for v in c) for c in pickle.load(f)]
        with (avatar_dir / "mask_coords.pkl").open("rb") as f:
            mask_coords = [tuple(int(v) for v in c) for c in pickle.load(f)]

        # MuseTalk saves a list of torch.Tensor latents (weights_only=False needed on PyTorch 2.6+)
        try:
            latents = torch.load(str(avatar_dir / "latents.pt"), map_location="cpu", weights_only=False)
        except TypeError:
            latents = torch.load(str(avatar_dir / "latents.pt"), map_location="cpu")

        n = min(len(frames_bgr), len(masks), len(coords), len(mask_coords), len(latents))
        if n == 0:
            raise RuntimeError(f"Prepared avatar kit {avatar_dir} has zero usable frames")

        return cls(
            avatar_dir=avatar_dir,
            frames_bgr=frames_bgr[:n],
            masks=masks[:n],
            coords=coords[:n],
            mask_coords=mask_coords[:n],
            latents=list(latents)[:n],
        )


def blend_face_roi_bgr(
    frame_bgr: np.ndarray,
    resized_face_bgr: np.ndarray,
    face_box: tuple[int, int, int, int],
    mask_array: np.ndarray,
    crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Fast ROI-only alpha blend replacing MuseTalk's full-frame PIL conversion.

    Equivalent to upstream `get_image_blending()` (within +-1 uint8 rounding) while
    touching only the face crop ROI instead of copying an entire 1080p frame through PIL.
    """
    out = frame_bgr.copy()
    img_h, img_w = out.shape[:2]
    x1, y1, x2, y2 = face_box
    x_s, y_s, x_e, y_e = crop_box

    # Clamp crop_box safely inside frame bounds
    cx_s = max(0, x_s)
    cy_s = max(0, y_s)
    cx_e = min(img_w, x_e)
    cy_e = min(img_h, y_e)
    if cx_e <= cx_s or cy_e <= cy_s:
        return out

    # Paste synthesized face into a copy of the crop ROI, then alpha-blend with mask
    roi_h, roi_w = cy_e - cy_s, cx_e - cx_s
    face_roi = out[cy_s:cy_e, cx_s:cx_e].copy()

    fx1 = max(cx_s, x1)
    fy1 = max(cy_s, y1)
    fx2 = min(cx_e, x2)
    fy2 = min(cy_e, y2)
    if fx2 > fx1 and fy2 > fy1:
        src_x1, src_y1 = fx1 - x1, fy1 - y1
        src_x2, src_y2 = src_x1 + (fx2 - fx1), src_y1 + (fy2 - fy1)
        face_roi[fy1 - cy_s : fy2 - cy_s, fx1 - cx_s : fx2 - cx_s] = resized_face_bgr[
            src_y1:src_y2, src_x1:src_x2
        ]

    m = mask_array
    if m.ndim == 3:
        m = m[:, :, 0]
    m_off_y = cy_s - y_s
    m_off_x = cx_s - x_s
    m_crop = m[m_off_y : m_off_y + roi_h, m_off_x : m_off_x + roi_w]
    if m_crop.shape[:2] != (roi_h, roi_w):
        import cv2  # type: ignore[import-not-found]

        m_crop = cv2.resize(m_crop, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

    alpha = (m_crop.astype(np.float32) * (1.0 / 255.0))[:, :, None]
    dst = out[cy_s:cy_e, cx_s:cx_e].astype(np.float32)
    blended = face_roi.astype(np.float32) * alpha + dst * (1.0 - alpha)
    out[cy_s:cy_e, cx_s:cx_e] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    return out


def draw_inpaint_box_bgr(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Draw the MuseTalk face-inpaint mask bounding box onto a BGR frame for X-Ray demos."""
    x1, y1, x2, y2 = bbox
    out = bgr.copy()
    try:
        import cv2  # type: ignore[import-not-found]

        # Subtle green tint over the inpainted region + crisp border & label
        roi = out[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
        if roi.size > 0:
            tint = np.full_like(roi, (183, 231, 110))  # BGR for #6ee7b7
            cv2.addWeighted(roi, 0.86, tint, 0.14, 0.0, dst=roi)
        cv2.rectangle(out, (x1, y1), (x2, y2), (183, 231, 110), 2)
        label = f"MUSETALK INPAINT ({x2 - x1}x{y2 - y1})"
        ty = max(18, y1 - 8)
        cv2.rectangle(out, (x1, ty - 16), (x1 + 235, ty + 4), (16, 18, 24), -1)
        cv2.putText(
            out,
            label,
            (x1 + 6, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (183, 231, 110),
            1,
            cv2.LINE_AA,
        )
        return out
    except ImportError:
        rgb = Image.fromarray(out[:, :, ::-1])
        draw = ImageDraw.Draw(rgb, "RGBA")
        draw.rectangle([x1, y1, x2, y2], outline=(110, 231, 183, 240), width=2)
        return np.asarray(rgb)[:, :, ::-1].copy()


class MuseTalkBackend(AvatarBackend):
    name = "musetalk"

    def __init__(self, config: RendererConfig) -> None:
        self._cfg = config
        self._aborted = BoundedIdSet(256)
        self._show_inpaint_box: bool = config.show_inpaint_box
        self._persona_id: str = "dirk"
        self._cursor: int = 0
        self._pose_cursors: dict[str, int] = {}
        self._active_pose_key: str | None = None
        self._kits: dict[str, PreparedAvatarKit] = {}
        self._active_kit: PreparedAvatarKit | None = None
        self._turn_windows: dict[str, TurnAudioWindow] = {}

        # Loaded CUDA models (populated in warmup)
        self._device: Any = None
        self._weight_dtype: Any = None
        self._vae: Any = None
        self._unet: Any = None
        self._pe: Any = None
        self._timesteps: Any = None
        self._audio_processor: Any = None
        self._whisper: Any = None
        self._get_image_blending: Any = None

    def _resolve_model_paths(self, repo_dir: Path) -> tuple[Path, Path, Path, Path]:
        is_v15 = self._cfg.musetalk_version == "v15"
        default_unet = (
            repo_dir / "models" / "musetalkV15" / "unet.pth"
            if is_v15
            else repo_dir / "models" / "musetalk" / "pytorch_model.bin"
        )
        default_cfg = (
            repo_dir / "models" / "musetalkV15" / "musetalk.json"
            if is_v15
            else repo_dir / "models" / "musetalk" / "musetalk.json"
        )
        unet_path = Path(self._cfg.musetalk_unet_model_path) if self._cfg.musetalk_unet_model_path else default_unet
        unet_cfg = Path(self._cfg.musetalk_unet_config) if self._cfg.musetalk_unet_config else default_cfg
        vae_dir = Path(self._cfg.musetalk_vae_dir) if self._cfg.musetalk_vae_dir else (repo_dir / "models" / "sd-vae")
        whisper_dir = Path(self._cfg.musetalk_whisper_dir) if self._cfg.musetalk_whisper_dir else (repo_dir / "models" / "whisper")
        return unet_path, unet_cfg, vae_dir, whisper_dir

    def _discover_avatar_kits(self, root: Path) -> dict[str, Path]:
        if PreparedAvatarKit.is_valid_dir(root):
            return {"default": root}
        found: dict[str, Path] = {}
        if root.is_dir():
            for child in sorted(root.iterdir()):
                if PreparedAvatarKit.is_valid_dir(child):
                    found[child.name] = child
        return found

    async def warmup(self) -> None:
        try:
            import cv2  # noqa: F401
            import torch  # type: ignore[import-not-found]
            from transformers import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "MuseTalk backend requires CUDA PyTorch, transformers, and opencv-python-headless. "
                "Run `bash scripts/setup_4090.sh musetalk` on your RTX 4090 machine."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("MuseTalk backend requires an NVIDIA CUDA GPU (RTX 4090 recommended).")

        repo_dir = Path(self._cfg.musetalk_repo_dir).resolve()
        if not self._cfg.musetalk_repo_dir or not repo_dir.exists():
            raise RuntimeError(
                "Set [renderer].musetalk_repo_dir to your local clone of "
                "https://github.com/TMElyralab/MuseTalk (v1.5 weights downloaded)."
            )

        avatar_root = (
            Path(self._cfg.musetalk_avatar_dir).resolve()
            if self._cfg.musetalk_avatar_dir
            else Path()
        )
        if not self._cfg.musetalk_avatar_dir or not avatar_root.exists():
            hint = (
                f"Run `talking-head-prep-avatar --video {self._cfg.musetalk_idle_video} "
                f"--out-dir ./avatars/teacher --musetalk-repo {repo_dir}` first, "
                if self._cfg.musetalk_idle_video
                else "Run `talking-head-prep-avatar --video <idle.mp4> --out-dir ./avatars/teacher` first, "
            )
            raise RuntimeError(
                f"Set [renderer].musetalk_avatar_dir to a prepared MuseTalk avatar directory. {hint}"
                "then point musetalk_avatar_dir at that folder."
            )

        kit_paths = self._discover_avatar_kits(avatar_root)
        if not kit_paths:
            raise RuntimeError(
                f"No valid prepared MuseTalk avatar kits found under {avatar_root}. "
                "Expected full_imgs/, mask/, latents.pt, coords.pkl, mask_coords.pkl."
            )

        unet_path, unet_cfg, vae_dir, whisper_dir = self._resolve_model_paths(repo_dir)
        for label, p in (
            ("UNet weights", unet_path),
            ("UNet config", unet_cfg),
            ("SD-VAE dir", vae_dir),
            ("Whisper dir", whisper_dir),
        ):
            if not p.exists():
                raise RuntimeError(
                    f"Missing MuseTalk {label} at {p}. Run `bash scripts/setup_4090.sh musetalk` to fetch weights."
                )

        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        try:
            from musetalk.utils.audio_processor import AudioProcessor  # type: ignore[import-not-found]
            from musetalk.utils.utils import load_all_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Could not import musetalk utilities from {repo_dir}. "
                "Verify MuseTalk 1.5 dependencies (`uv pip install -e '.[renderer-cuda]'`) are installed."
            ) from exc

        def _load_sync() -> None:
            # Upstream MuseTalk checkpoints may trigger PyTorch 2.6+ weights_only=True defaults
            os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
            device = torch.device("cuda:0")
            vae_arg = vae_dir.name if vae_dir.resolve().parent == (repo_dir / "models").resolve() else str(vae_dir)
            with _pushd(repo_dir):
                loaded = load_all_model(
                    unet_model_path=str(unet_path.resolve()),
                    vae_type=vae_arg,
                    unet_config=str(unet_cfg.resolve()),
                    device=device,
                )
            vae, unet, pe = _unpack_musetalk_models(loaded)
            pe = pe.half().to(device).eval()
            pe.requires_grad_(False)
            vae.vae = vae.vae.half().to(device=device, memory_format=torch.channels_last).eval()
            vae.vae.requires_grad_(False)
            unet.model = unet.model.half().to(device=device, memory_format=torch.channels_last).eval()
            unet.model.requires_grad_(False)
            weight_dtype = unet.model.dtype

            audio_processor = AudioProcessor(feature_extractor_path=str(whisper_dir.resolve()))
            whisper = WhisperModel.from_pretrained(str(whisper_dir.resolve()))
            whisper = whisper.to(device=device, dtype=weight_dtype).eval()
            whisper.requires_grad_(False)

            loaded_kits = {name: PreparedAvatarKit.load(path) for name, path in kit_paths.items()}

            self._device = device
            self._weight_dtype = weight_dtype
            self._vae = vae
            self._unet = unet
            self._pe = pe
            self._timesteps = torch.tensor([0], device=device)
            self._audio_processor = audio_processor
            self._whisper = whisper
            self._get_image_blending = blend_face_roi_bgr
            self._kits = loaded_kits
            self._active_kit = loaded_kits.get(self._persona_id) or next(iter(loaded_kits.values()))

        await asyncio.to_thread(_load_sync)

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
        if portrait_b64:
            logger.debug(
                "MuseTalkBackend.configure received portrait_b64 (persona_id=%r), "
                "which requires offline prepared avatar kits via talking-head-prep-avatar",
                persona_id,
            )
        if persona_id:
            self._persona_id = persona_id
            kit_key = (
                persona_id
                if persona_id in self._kits
                else next(iter(self._kits), None)
            )
            if kit_key and kit_key in self._kits:
                self._active_kit = self._kits[kit_key]
                self._active_pose_key = kit_key
                self._cursor = self._pose_cursors.get(kit_key, 0)
            return kit_key
        return self._active_pose_key

    async def abort(self, turn_id: str, *, pose_key: str | None = None) -> None:
        self._aborted.add(turn_id)
        self._turn_windows.pop(turn_id, None)

    def _encode_bgr(self, bgr: np.ndarray) -> str:
        try:
            import cv2  # type: ignore[import-not-found]

            ok, enc = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(self._cfg.jpeg_quality)]
            )
            if ok:
                return base64.b64encode(enc.tobytes()).decode("ascii")
        except Exception:
            pass
        buf = io.BytesIO()
        Image.fromarray(bgr[:, :, ::-1]).save(buf, format="JPEG", quality=self._cfg.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    async def render_idle_frame(
        self, frame_index: int, *, pose_key: str | None = None
    ) -> RenderedFrameEvent:
        kit = (self._kits.get(pose_key) if pose_key else None) or self._active_kit
        assert kit is not None, "MuseTalkBackend.warmup() must be called first"
        t0 = time.perf_counter()
        if pose_key and pose_key in self._kits:
            cur = self._pose_cursors.get(pose_key, 0)
            idx = cur % kit.cycle_len
            self._pose_cursors[pose_key] = (cur + 1) % kit.cycle_len
        else:
            idx = self._cursor % kit.cycle_len
            self._cursor += 1
        bgr = kit.frames_bgr[idx]
        bbox = kit.coords[idx]
        if self._show_inpaint_box:
            bgr = draw_inpaint_box_bgr(bgr, bbox)
        jpeg_b64 = self._encode_bgr(bgr)
        render_ms = (time.perf_counter() - t0) * 1000.0
        return RenderedFrameEvent(
            turn_id="idle",
            chunk_index=0,
            frame_index=frame_index,
            pts_ms=0.0,
            duration_ms=round(1000.0 / self._cfg.target_fps, 2),
            jpeg_b64=jpeg_b64,
            render_ms=round(render_ms, 2),
            fps=float(self._cfg.target_fps),
            vram_mb=query_cuda_vram_mb(),
            backend=self.name,
            is_idle=True,
            is_chunk_final=True,
            inpaint_bbox=list(bbox) if self._show_inpaint_box else None,
        )

    def _extract_whisper_chunks_sync(
        self, audio_16k: np.ndarray, total_frames: int
    ) -> Any:
        """Extract MuseTalk-aligned Whisper encoder chunks from an in-memory 16 kHz float32 waveform."""
        # Fast path: extract directly via WhisperFeatureExtractor without disk I/O if supported
        fe = getattr(self._audio_processor, "feature_extractor", None)
        if fe is not None:
            feats = fe(audio_16k, return_tensors="pt", sampling_rate=_WHISPER_SR).input_features
            whisper_input_features = [feats.to(dtype=self._weight_dtype)]
            librosa_length = len(audio_16k)
        else:
            # Compatibility path if an upstream AudioProcessor variant expects a file path
            import soundfile as sf  # type: ignore[import-not-found]

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                sf.write(tmp.name, audio_16k, _WHISPER_SR, subtype="PCM_16")
                whisper_input_features, librosa_length = self._audio_processor.get_audio_feature(
                    tmp.name, weight_dtype=self._weight_dtype
                )

        chunks = self._audio_processor.get_whisper_chunk(
            whisper_input_features,
            self._device,
            self._weight_dtype,
            self._whisper,
            librosa_length,
            fps=self._cfg.target_fps,
            audio_padding_length_left=2,
            audio_padding_length_right=2,
        )
        return chunks[:total_frames]

    def _infer_batch_sync(
        self,
        audio_16k: np.ndarray,
        num_frames: int,
        left_ctx_frames: int,
        start_cursor: int,
        kit: PreparedAvatarKit | None = None,
    ) -> list[tuple[str, list[int]]]:
        """Run MuseTalk 1.5 Whisper -> U-Net -> VAE -> Blending for `num_frames` on CUDA."""
        import cv2  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        kit = kit or self._active_kit
        assert kit is not None

        total_ctx_frames = left_ctx_frames + num_frames
        with torch.no_grad():
            whisper_chunks = self._extract_whisper_chunks_sync(audio_16k, total_ctx_frames)
            # Slice off the left-context prefix so we only synthesize the newly arrived frames
            active_chunks = whisper_chunks[left_ctx_frames : left_ctx_frames + num_frames]
            actual_n = len(active_chunks)
            if actual_n == 0:
                return []

            results: list[tuple[str, list[int]]] = []
            bs = max(1, int(self._cfg.musetalk_batch_size))
            cycle_len = kit.cycle_len

            for offset in range(0, actual_n, bs):
                sub_chunks = active_chunks[offset : offset + bs]
                cur_bs = len(sub_chunks)
                if isinstance(sub_chunks, torch.Tensor):
                    whisper_batch = sub_chunks.to(device=self._device, dtype=self._weight_dtype)
                else:
                    whisper_batch = torch.stack(list(sub_chunks)).to(
                        device=self._device, dtype=self._weight_dtype
                    )

                cycle_indices = [(start_cursor + offset + i) % cycle_len for i in range(cur_bs)]
                latent_tensors = [kit.latents[ci] for ci in cycle_indices]
                latent_batch = torch.cat(latent_tensors, dim=0).to(
                    device=self._device, dtype=self._weight_dtype, memory_format=torch.channels_last
                )

                audio_feature_batch = self._pe(whisper_batch)
                pred_latents = self._unet.model(
                    latent_batch, self._timesteps, encoder_hidden_states=audio_feature_batch
                ).sample
                pred_latents = pred_latents.to(
                    device=self._device, dtype=self._vae.vae.dtype, memory_format=torch.channels_last
                )
                recon_faces = self._vae.decode_latents(pred_latents)

                for i, res_face in enumerate(recon_faces):
                    ci = cycle_indices[i]
                    bbox = kit.coords[ci]
                    x1, y1, x2, y2 = bbox
                    resized_face = cv2.resize(res_face.astype(np.uint8), (x2 - x1, y2 - y1))
                    blended = self._get_image_blending(
                        kit.frames_bgr[ci],
                        resized_face,
                        bbox,
                        kit.masks[ci],
                        kit.mask_coords[ci],
                    )
                    if self._show_inpaint_box:
                        blended = draw_inpaint_box_bgr(blended, bbox)
                    results.append((self._encode_bgr(blended), list(bbox)))

            return results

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
        kit = (self._kits.get(pose_key) if pose_key else None) or self._active_kit
        assert kit is not None, "MuseTalkBackend.warmup() must be called first"
        if turn_id in self._aborted:
            return

        win = self._turn_windows.get(turn_id)
        if win is None:
            win = TurnAudioWindow(fps=self._cfg.target_fps, src_sample_rate=sample_rate)
            self._turn_windows[turn_id] = win

        if pcm16:
            win.push(pcm16, sample_rate)

        num_frames, audio_16k, pcm_slices, left_ctx_frames = win.pop_ready(flush=is_final)
        if num_frames == 0:
            if is_final:
                self._turn_windows.pop(turn_id, None)
            return

        t0 = time.perf_counter()
        if pose_key and pose_key in self._kits:
            start_cursor = self._pose_cursors.get(pose_key, 0)
            self._pose_cursors[pose_key] = (start_cursor + num_frames) % kit.cycle_len
        else:
            start_cursor = self._cursor
            self._cursor = (self._cursor + num_frames) % kit.cycle_len

        rendered = await asyncio.to_thread(
            self._infer_batch_sync,
            audio_16k,
            num_frames,
            left_ctx_frames,
            start_cursor,
            kit,
        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_frame_ms = total_ms / max(1, len(rendered))
        eff_fps = min(240.0, 1000.0 / max(per_frame_ms, 0.5))
        vram_mb = query_cuda_vram_mb()
        frame_dur_ms = 1000.0 / float(self._cfg.target_fps)

        for f_idx, (jpeg_b64, bbox) in enumerate(rendered):
            if turn_id in self._aborted:
                break
            pcm_slice = pcm_slices[f_idx] if f_idx < len(pcm_slices) else b""
            is_last = f_idx == len(rendered) - 1
            yield RenderedFrameEvent(
                turn_id=turn_id,
                chunk_index=chunk_index,
                frame_index=f_idx,
                pts_ms=round(win.pts_ms, 2),
                duration_ms=round(frame_dur_ms, 2),
                jpeg_b64=jpeg_b64,
                pcm16_b64=base64.b64encode(pcm_slice).decode("ascii") if pcm_slice else "",
                sample_rate=win.src_sample_rate,
                render_ms=round(per_frame_ms, 2),
                fps=round(eff_fps, 1),
                vram_mb=vram_mb,
                backend=self.name,
                is_idle=False,
                is_chunk_final=is_last,
                is_turn_final=(is_final and is_last),
                inpaint_bbox=bbox if self._show_inpaint_box else None,
            )
            win.pts_ms += frame_dur_ms

        if is_final or turn_id in self._aborted:
            self._turn_windows.pop(turn_id, None)
