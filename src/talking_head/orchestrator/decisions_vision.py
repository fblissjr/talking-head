"""Tier-1 Jev / Google Decisions-style visual observer powered by EmbeddingGemma 2.

Separates continuous, low-latency visual perception (Tier 1) from heavyweight VLM pixel
prefills (Tier 2):

- **Local CUDA (`LocalCudaEmbeddingGemma2`)**: Runs `google/embeddinggemma-2` directly on
  the RTX 4090 (`torch.bfloat16`, vision + text + audio tower by default, ~1.98 GiB VRAM), executing the
  checkpoint's `modules.json` pooling + dense projection stack in pure PyTorch with zero
  `sentence_transformers` dependency and zero Mac LAN/GPU contention.
- **Remote CoreAI ANE (`HeylookAneEmbeddingAdapter`)**: Optional alternative that calls
  `heylook`'s `POST /v1/embeddings` strictly gated on non-evicting `coreai-ane` rows.
- **Fallback (`SmartVisionObserver`)**: Automatic CPU-only 32x32 frame-diff fallback in
  `--mock` mode or when no embedding backend is available.

All default probes strictly follow `CAMERA_RULES`: they observe actions, gestures, props,
presence, gaze, and broad affect — never physical appearance judgments.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from talking_head.background import ThrottledWarning
from talking_head.interfaces import VisionDecision
from talking_head.orchestrator.vision_observer import SmartVisionObserver
from talking_head.vision_geometry import (
    VisionGeometry,
    prepare_aligned_jpeg_b64_with_meta,
    strip_data_url_prefix,
)

logger = logging.getLogger(__name__)
# Per-frame paths: report a persistent fault without one line per frame.
_motion_embed_failed = ThrottledWarning(logger, "2-frame motion embedding failed; using the still")
_align_failed = ThrottledWarning(
    logger, "Patch-aligning a camera frame failed; sending it unaligned (more vision tokens)"
)

# Visual deixis phrases where the caller explicitly asks the avatar to inspect pixels closely.
_DETAIL_DEIXIS_RE = re.compile(
    r"\b("
    r"look at|see this|see that|see what|what is this|what's this|whats this|"
    r"what am i holding|what do i have|read this|what does this say|check this out|"
    r"can you see|do you see|show you|showing you|look here|look closely|"
    r"what color|how many|is this a|guess what i"
    r")\b",
    re.IGNORECASE,
)

# Motion deixis phrases that specifically benefit from a 2-4 frame video burst when supported.
_MOTION_DEIXIS_RE = re.compile(
    r"\b("
    r"watch this|watch me|look what i'?m doing|see me|how am i moving|"
    r"watch what i|did you see that|am i doing this right"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChoiceCue:
    """What one choice option says when it wins: a pill label ('' = none) and the LLM phrase."""

    label: str
    phrase: str
    min_confidence: float
    # An exclusive cue (caller away, several people) replaces the other choice cues.
    exclusive: bool = False


@dataclass(frozen=True)
class ChoiceProbe:
    """Single-select (`choice`) Decisions probe scored via temperature-scaled softmax."""

    name: str
    options: dict[str, tuple[str, ...]]
    temperature: float = 0.07
    cues: dict[str, ChoiceCue] = field(default_factory=dict)


@dataclass(frozen=True)
class BinaryProbe:
    """Yes/No (`binary`) Decisions probe scored via contrastive positive/negative margin."""

    name: str
    positive_prompts: tuple[str, ...]
    negative_prompts: tuple[str, ...]
    scale: float = 16.0
    bias: float = 0.0
    on_threshold: float = 0.68
    off_threshold: float = 0.45
    cooldown_s: float = 20.0
    proactive: bool = False
    escalates_media: Literal["none", "still_detail", "video_burst"] = "none"
    cue_phrase: str = ""
    # Short text for the camera pill while active ('' = no pill).
    cue_label: str = ""
    reflex_pose: str | None = None


@dataclass(frozen=True)
class ScoreProbe:
    """Rubric (`score`) Decisions probe scored via expected value over ordered anchors."""

    name: str
    anchor_prompts: tuple[tuple[str, ...], ...]
    temperature: float = 0.08


@dataclass(frozen=True)
class DeixisProbe:
    """Semantic visual/motion deixis probe over spoken or typed user turns."""

    detail_positive_prompts: tuple[str, ...]
    detail_negative_prompts: tuple[str, ...]
    motion_positive_prompts: tuple[str, ...]
    motion_negative_prompts: tuple[str, ...]
    detail_threshold: float = 0.031
    motion_threshold: float = 0.015
    motion_tie_margin: float = 0.03
    min_words: int = 2


@dataclass(frozen=True)
class DeixisDecision:
    """Result of deciding whether a user turn asks for a detail still or motion video burst."""

    kind: Literal["none", "detail", "motion"] = "none"
    source: Literal["none", "semantic", "regex"] = "none"
    detail_margin: float = 0.0
    motion_margin: float = 0.0
    embed_ms: float = 0.0


@dataclass(frozen=True)
class ProbeCatalog:
    """Complete set of Decisions probes embedded once at startup."""

    choices: tuple[ChoiceProbe, ...]
    binaries: tuple[BinaryProbe, ...]
    scores: tuple[ScoreProbe, ...]
    deixis: DeixisProbe | None = None


DEFAULT_PROBE_CATALOG_PATH = Path(__file__).with_name("probes") / "default.json"

# Behaviour around the probes that is not a probe (reasoned starting points, not calibrated):
# looking away this surely stretches the end-of-turn pause by GAZE_PAUSE_SCALE, and coming
# back this surely after being away can start a proactive turn.
GAZE_PAUSE_MIN_CONFIDENCE = 0.72
GAZE_PAUSE_SCALE = 1.25
RETURNED_MIN_CONFIDENCE = 0.65
# Camera pills shown at once.
MAX_CUE_PILLS = 2


def load_probe_catalog(path: str | Path | None = None) -> ProbeCatalog:
    """Read a probe catalog (see probes/default.json for the format)."""
    raw = json.loads(Path(path or DEFAULT_PROBE_CATALOG_PATH).read_text(encoding="utf-8"))
    choices = tuple(
        ChoiceProbe(
            name=str(c["name"]),
            options={str(k): tuple(v) for k, v in c["options"].items()},
            temperature=float(c.get("temperature", 0.07)),
            cues={
                str(k): ChoiceCue(
                    label=str(v.get("label", "")),
                    phrase=str(v["phrase"]),
                    min_confidence=float(v["min_confidence"]),
                    exclusive=bool(v.get("exclusive", False)),
                )
                for k, v in (c.get("cues") or {}).items()
            },
        )
        for c in raw.get("choices", [])
    )
    binaries = tuple(
        BinaryProbe(
            name=str(b["name"]),
            positive_prompts=tuple(b["positive_prompts"]),
            negative_prompts=tuple(b["negative_prompts"]),
            scale=float(b.get("scale", 16.0)),
            bias=float(b.get("bias", 0.0)),
            on_threshold=float(b.get("on_threshold", 0.68)),
            off_threshold=float(b.get("off_threshold", 0.45)),
            cooldown_s=float(b.get("cooldown_s", 20.0)),
            proactive=bool(b.get("proactive", False)),
            escalates_media=b.get("escalates_media", "none"),
            cue_phrase=str(b.get("cue_phrase", "")),
            cue_label=str(b.get("cue_label", "")),
            reflex_pose=b.get("reflex_pose"),
        )
        for b in raw.get("binaries", [])
    )
    scores = tuple(
        ScoreProbe(
            name=str(sc["name"]),
            anchor_prompts=tuple(tuple(a) for a in sc["anchor_prompts"]),
            temperature=float(sc.get("temperature", 0.08)),
        )
        for sc in raw.get("scores", [])
    )
    for cp in choices:
        unknown = set(cp.cues) - set(cp.options)
        if unknown:
            raise ValueError(f"probe {cp.name!r}: cues for unknown options {sorted(unknown)}")
    deixis: DeixisProbe | None = None
    raw_deixis = raw.get("deixis")
    if raw_deixis is not None:
        deixis = DeixisProbe(
            detail_positive_prompts=tuple(raw_deixis["detail_positive_prompts"]),
            detail_negative_prompts=tuple(raw_deixis["detail_negative_prompts"]),
            motion_positive_prompts=tuple(raw_deixis["motion_positive_prompts"]),
            motion_negative_prompts=tuple(raw_deixis["motion_negative_prompts"]),
            detail_threshold=float(raw_deixis.get("detail_threshold", 0.031)),
            motion_threshold=float(raw_deixis.get("motion_threshold", 0.015)),
            motion_tie_margin=float(raw_deixis.get("motion_tie_margin", 0.03)),
            min_words=max(1, int(raw_deixis.get("min_words", 2))),
        )
    return ProbeCatalog(choices=choices, binaries=binaries, scores=scores, deixis=deixis)


DEFAULT_TALKING_HEAD_PROBES = load_probe_catalog()


@dataclass
class FrameObservation:
    """Result of one continuous Tier-1 webcam frame evaluation."""

    should_trigger_proactive: bool = False
    proactive_reason: str = ""
    proactive_cues: list[str] = field(default_factory=list)
    scene_delta: float = 0.0
    escalate_media: Literal["none", "still_detail", "video_burst"] = "none"
    reflex_pose_hint: str | None = None
    vad_pause_scale: float = 1.0
    snapshot: dict[str, Any] = field(default_factory=dict)


from talking_head.clients.embeddings import (  # noqa: E402
    FailoverEmbedder,
    FailoverVisionEmbedder,
    HeylookAneEmbeddingAdapter,
    LocalCudaEmbeddingGemma2,
    MultimodalEmbedder,
    VisionEmbedder,
    is_embed_cancelled_error as _is_embed_cancelled_error,
    l2_normalize_rows as _l2_normalize_rows,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)


def _sigmoid(x: float) -> float:
    clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


class VisualDecisionEngine:
    """Stateless-math + temporal-hysteresis Decisions classifier over `VisionEmbedder` vectors."""

    def __init__(
        self,
        embedder: VisionEmbedder,
        *,
        catalog: ProbeCatalog = DEFAULT_TALKING_HEAD_PROBES,
        ema_alpha: float = 0.45,
        proactive_cooldown_s: float = 12.0,
        semantic_diff_threshold: float = 0.18,
        proactive_scene_delta: float = 0.24,
    ) -> None:
        self.embedder = embedder
        self.catalog = catalog
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.proactive_cooldown_s = float(proactive_cooldown_s)
        self.semantic_diff_threshold = float(semantic_diff_threshold)
        self.proactive_scene_delta = float(proactive_scene_delta)

        self._init_lock = asyncio.Lock()
        self._ready = False
        self._active_proto_backend: str | None = None
        # Per-backend cached normalized prototype bundles so failover across CUDA BF16 <->
        # CoreML ANE FP16 never dot-products vectors from different embedding spaces.
        self._prototypes_by_backend: dict[
            str,
            tuple[
                dict[str, tuple[list[str], np.ndarray, float]],
                dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]],
                dict[str, tuple[np.ndarray, float]],
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None,
            ],
        ] = {}
        # Active normalized prototype vectors (for `_active_proto_backend`):
        self._choice_vecs: dict[str, tuple[list[str], np.ndarray, float]] = {}
        self._binary_vecs: dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]] = {}
        self._score_vecs: dict[str, tuple[np.ndarray, float]] = {}
        self._deixis_vecs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None

        # Temporal smoothing & hysteresis state (reset per session/persona):
        self._ema_choices: dict[str, dict[str, float]] = {}
        self._ema_binaries: dict[str, float] = {}
        self._ema_scores: dict[str, float] = {}
        self._active_binaries: set[str] = set()
        self._probe_last_fired: dict[str, float] = {}
        self._last_proactive_ts: float = 0.0
        self._last_presence: str | None = None
        self._has_baseline: bool = False
        self._last_vlm_vec: np.ndarray | None = None
        self._last_vlm_vec_backend: str | None = None
        self._last_vlm_ts: float = 0.0
        self._last_vec: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self._ready and self._active_proto_backend == self.embedder.backend_name

    @property
    def deixis_ready(self) -> bool:
        return (
            self.ready
            and self.catalog.deixis is not None
            and self._deixis_vecs is not None
            and not self._deixis_vecs[4]
        )

    def reset_temporal_state(self) -> None:
        self._ema_choices.clear()
        self._ema_binaries.clear()
        self._ema_scores.clear()
        self._active_binaries.clear()
        self._probe_last_fired.clear()
        self._last_proactive_ts = 0.0
        self._last_presence = None
        self._has_baseline = False
        self._last_vlm_vec = None
        self._last_vlm_vec_backend = None
        self._last_vlm_ts = 0.0
        self._last_vec = None

    def mark_vlm_sent(self, vec: np.ndarray | None = None, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if vec is not None:
            self._last_vlm_vec = vec.copy()
            self._last_vlm_vec_backend = self.embedder.backend_name
        elif self._last_vec is not None:
            self._last_vlm_vec = self._last_vec.copy()
            self._last_vlm_vec_backend = self.embedder.backend_name
        self._last_vlm_ts = ts

    def current_scene_delta(self) -> float:
        """Compute live cosine delta between the latest frame vector and the last VLM-sent vector."""
        if (
            self._last_vlm_vec is None
            or self._last_vec is None
            or self._last_vlm_vec_backend != self.embedder.backend_name
        ):
            return 1.0
        return float(max(0.0, min(2.0, 1.0 - float(np.dot(self._last_vec, self._last_vlm_vec)))))

    def seconds_since_last_vlm(self, *, now: float | None = None) -> float:
        if self._last_vlm_ts <= 0.0:
            return float("inf")
        ts = time.monotonic() if now is None else now
        return max(0.0, ts - self._last_vlm_ts)

    def _activate_prototype_bundle(self, backend: str) -> bool:
        bundle = self._prototypes_by_backend.get(backend)
        if bundle is None:
            return False
        self._choice_vecs, self._binary_vecs, self._score_vecs, self._deixis_vecs = bundle
        self._active_proto_backend = backend
        self._ready = True
        return True

    async def ensure_ready(self) -> None:
        target_backend = self.embedder.backend_name
        if self._ready and self._active_proto_backend == target_backend:
            return
        async with self._init_lock:
            target_backend = self.embedder.backend_name
            if self._ready and self._active_proto_backend == target_backend:
                return
            if self._activate_prototype_bundle(target_backend):
                return
            all_texts: list[str] = []
            # Record slices into `all_texts` so everything embeds in one batched pass.
            choice_slices: list[tuple[ChoiceProbe, list[tuple[str, int, int]]]] = []
            for cp in self.catalog.choices:
                opt_slices: list[tuple[str, int, int]] = []
                for opt_key, prompts in cp.options.items():
                    s = len(all_texts)
                    all_texts.extend(prompts)
                    opt_slices.append((opt_key, s, len(all_texts)))
                choice_slices.append((cp, opt_slices))

            binary_slices: list[tuple[BinaryProbe, int, int, int, int]] = []
            for bp in self.catalog.binaries:
                ps = len(all_texts)
                all_texts.extend(bp.positive_prompts)
                pe = len(all_texts)
                ns = len(all_texts)
                all_texts.extend(bp.negative_prompts)
                ne = len(all_texts)
                binary_slices.append((bp, ps, pe, ns, ne))

            score_slices: list[tuple[ScoreProbe, list[tuple[int, int]]]] = []
            for sp in self.catalog.scores:
                lvl_slices: list[tuple[int, int]] = []
                for prompts in sp.anchor_prompts:
                    s = len(all_texts)
                    all_texts.extend(prompts)
                    lvl_slices.append((s, len(all_texts)))
                score_slices.append((sp, lvl_slices))

            deixis_slices: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
            dp = self.catalog.deixis
            if (
                dp is not None
                and dp.detail_positive_prompts
                and dp.detail_negative_prompts
                and dp.motion_positive_prompts
                and dp.motion_negative_prompts
            ):
                s0 = len(all_texts)
                all_texts.extend(dp.detail_positive_prompts)
                s1 = len(all_texts)
                all_texts.extend(dp.detail_negative_prompts)
                s2 = len(all_texts)
                all_texts.extend(dp.motion_positive_prompts)
                s3 = len(all_texts)
                all_texts.extend(dp.motion_negative_prompts)
                s4 = len(all_texts)
                deixis_slices = ((s0, s1), (s1, s2), (s2, s3), (s3, s4))

            matrix = await self.embedder.embed_texts(all_texts)
            matrix = _l2_normalize_rows(matrix)
            # Re-read backend_name AFTER embed_texts in case FailoverVisionEmbedder switched.
            actual_backend = self.embedder.backend_name

            choice_vecs: dict[str, tuple[list[str], np.ndarray, float]] = {}
            for cp, opt_slices in choice_slices:
                keys: list[str] = []
                vecs: list[np.ndarray] = []
                for opt_key, s, e in opt_slices:
                    keys.append(opt_key)
                    vecs.append(_l2_normalize_rows(np.mean(matrix[s:e], axis=0)))
                choice_vecs[cp.name] = (keys, np.stack(vecs, axis=0), cp.temperature)

            binary_vecs: dict[str, tuple[BinaryProbe, np.ndarray, np.ndarray]] = {}
            for bp, ps, pe, ns, ne in binary_slices:
                p_vec = _l2_normalize_rows(np.mean(matrix[ps:pe], axis=0))
                n_vec = _l2_normalize_rows(np.mean(matrix[ns:ne], axis=0))
                binary_vecs[bp.name] = (bp, p_vec, n_vec)

            score_vecs: dict[str, tuple[np.ndarray, float]] = {}
            for sp, lvl_slices in score_slices:
                vecs = [_l2_normalize_rows(np.mean(matrix[s:e], axis=0)) for s, e in lvl_slices]
                score_vecs[sp.name] = (np.stack(vecs, axis=0), sp.temperature)

            deixis_vecs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None
            if deixis_slices is not None:
                (dp_s, dp_e), (dn_s, dn_e), (mp_s, mp_e), (mn_s, mn_e) = deixis_slices
                dp_mat = matrix[dp_s:dp_e]
                dn_mat = matrix[dn_s:dn_e]
                mp_mat = matrix[mp_s:mp_e]
                mn_mat = matrix[mn_s:mn_e]
                # Real models separate positive and negative deixis descriptions cleanly
                # (~0.65-0.70 mean cosine); synthetic vision-only mocks collapse them to ~1.0.
                detail_overlap = float(np.mean(dp_mat @ dn_mat.T))
                motion_overlap = float(np.mean(mp_mat @ mn_mat.T))
                degenerate = detail_overlap >= 0.985 or motion_overlap >= 0.985
                deixis_vecs = (dp_mat, dn_mat, mp_mat, mn_mat, degenerate)

            self._prototypes_by_backend[actual_backend] = (
                choice_vecs,
                binary_vecs,
                score_vecs,
                deixis_vecs,
            )
            self._activate_prototype_bundle(actual_backend)
            logger.info(
                "VisualDecisionEngine ready (%s, %d prompts across %d choices / %d binaries / %d scores, deixis=%s)",
                actual_backend,
                len(all_texts),
                len(self._choice_vecs),
                len(self._binary_vecs),
                len(self._score_vecs),
                "semantic" if self.deixis_ready else "regex_fallback",
            )

    def score_deixis_vector(
        self,
        text_vec: np.ndarray,
        *,
        embed_ms: float = 0.0,
    ) -> DeixisDecision:
        """Classify one L2-normalized utterance vector into detail / motion / none deixis."""
        probe = self.catalog.deixis
        if probe is None or self._deixis_vecs is None:
            return DeixisDecision()
        dp_mat, dn_mat, mp_mat, mn_mat, degenerate = self._deixis_vecs
        if degenerate:
            return DeixisDecision()
        u = _l2_normalize_rows(text_vec)
        detail_margin = float(np.mean(dp_mat @ u) - np.mean(dn_mat @ u))
        motion_margin = float(np.mean(mp_mat @ u) - np.mean(mn_mat @ u))
        if motion_margin >= probe.motion_threshold and motion_margin >= (
            detail_margin - probe.motion_tie_margin
        ):
            kind: Literal["none", "detail", "motion"] = "motion"
        elif detail_margin >= probe.detail_threshold or motion_margin >= probe.motion_threshold:
            kind = "detail"
        else:
            kind = "none"
        return DeixisDecision(
            kind=kind,
            source="semantic",
            detail_margin=round(detail_margin, 4),
            motion_margin=round(motion_margin, 4),
            embed_ms=round(embed_ms, 1),
        )

    def score_vector(
        self,
        frame_vec: np.ndarray,
        *,
        motion_vec: np.ndarray | None = None,
        mode: str,
        embed_ms: float = 0.0,
        now: float | None = None,
        allow_video: bool = False,
    ) -> FrameObservation:
        """Score one L2-normalized image embedding (plus optional 2-frame motion embedding)."""
        ts = time.monotonic() if now is None else now
        v = _l2_normalize_rows(frame_vec)
        v_motion = _l2_normalize_rows(motion_vec) if motion_vec is not None else v
        self._last_vec = v

        scene_delta = (
            float(max(0.0, min(2.0, 1.0 - float(np.dot(v, self._last_vlm_vec)))))
            if (
                self._last_vlm_vec is not None
                and self._last_vlm_vec_backend == self.embedder.backend_name
            )
            else 1.0
        )

        # 1) Choice probes (softmax + EMA).
        choices_out: dict[str, dict[str, Any]] = {}
        for name, (keys, mat, temp) in self._choice_vecs.items():
            cosines = mat @ v
            raw_probs = _softmax(cosines / max(temp, 1e-4))
            prev = self._ema_choices.get(name)
            smoothed: dict[str, float] = {}
            for idx, key in enumerate(keys):
                val = float(raw_probs[idx])
                if prev is not None and key in prev:
                    val = self.ema_alpha * val + (1.0 - self.ema_alpha) * prev[key]
                smoothed[key] = round(val, 4)
            # Re-normalize EMA slightly so probabilities sum cleanly to 1.0.
            total = sum(smoothed.values()) or 1.0
            smoothed = {k: round(p / total, 4) for k, p in smoothed.items()}
            self._ema_choices[name] = smoothed
            top_k = max(smoothed, key=lambda k: smoothed[k])
            choices_out[name] = {
                "top": top_k,
                "confidence": smoothed[top_k],
                "probs": smoothed,
                "active": False,
                "cutoff": None,
            }

        # 2) Contrastive binary probes (margin sigmoid + EMA + dual-threshold hysteresis).
        binaries_out: dict[str, dict[str, Any]] = {}
        newly_triggered: list[BinaryProbe] = []
        active_probes: list[BinaryProbe] = []
        for name, (bp, p_vec, n_vec) in self._binary_vecs.items():
            single_margin = float(np.dot(v, p_vec) - np.dot(v, n_vec))
            if bp.escalates_media == "video_burst" and motion_vec is not None:
                motion_margin = float(np.dot(v_motion, p_vec) - np.dot(v_motion, n_vec))
                margin = max(single_margin, motion_margin)
            else:
                margin = single_margin
            raw_p = _sigmoid(bp.scale * margin + bp.bias)
            prev_p = self._ema_binaries.get(name)
            p = raw_p if prev_p is None else (self.ema_alpha * raw_p + (1.0 - self.ema_alpha) * prev_p)
            self._ema_binaries[name] = p

            was_active = name in self._active_binaries
            if not was_active and p >= bp.on_threshold:
                self._active_binaries.add(name)
                newly_triggered.append(bp)
            elif was_active and p <= bp.off_threshold:
                self._active_binaries.discard(name)

            is_active = name in self._active_binaries
            if is_active:
                active_probes.append(bp)
            binaries_out[name] = {
                "prob": round(p, 4),
                "margin": round(margin, 4),
                "active": is_active,
                "on": bp.on_threshold,
                "off": bp.off_threshold,
            }

        # 3) Ordinal score probes (expected value 1..K + EMA).
        scores_out: dict[str, float] = {}
        for name, (mat, temp) in self._score_vecs.items():
            cosines = mat @ v
            probs = _softmax(cosines / max(temp, 1e-4))
            levels = np.arange(1, len(probs) + 1, dtype=np.float32)
            raw_score = float(np.dot(levels, probs))
            prev_s = self._ema_scores.get(name)
            val = raw_score if prev_s is None else (self.ema_alpha * raw_score + (1.0 - self.ema_alpha) * prev_s)
            self._ema_scores[name] = val
            scores_out[name] = round(val, 2)

        # Cues for the user turn (strictly actions/broad affect), decided here once: the LLM
        # reads their phrases and the browser shows their labels, nothing else.
        choice_cues: list[dict[str, Any]] = []
        for cp in self.catalog.choices:
            info = choices_out.get(cp.name)
            if not info:
                continue
            cue = cp.cues.get(str(info["top"]))
            info["cutoff"] = cue.min_confidence if cue else None
            if cue is None or float(info["confidence"]) < cue.min_confidence:
                continue
            choice_cues.append(
                {
                    "key": f"{cp.name}:{info['top']}",
                    "label": cue.label,
                    "phrase": cue.phrase.format(confidence=float(info["confidence"])),
                    "probe": cp.name,
                    "exclusive": cue.exclusive,
                }
            )
        exclusive = [c for c in choice_cues if c["exclusive"]]
        if exclusive:
            choice_cues = exclusive[:1]
        for c in choice_cues:
            choices_out[c["probe"]]["active"] = True
        binary_cues = [
            {"key": bp.name, "label": bp.cue_label, "phrase": bp.cue_phrase, "probe": bp.name}
            for bp in active_probes
            if bp.cue_phrase
        ]
        cues = [
            {k: c[k] for k in ("key", "label", "phrase")} for c in (*choice_cues, *binary_cues)
        ]
        cue_phrases = [c["phrase"] for c in cues]
        pills = [c["label"] for c in (*binary_cues, *choice_cues) if c["label"]][:MAX_CUE_PILLS]

        visual_summary = (
            f"[Live camera cues: {', '.join(cue_phrases)}]"
            if cue_phrases
            else ""
        )

        # Gentle gaze-aware VAD pause scaling when caller looks away to think.
        gaze = choices_out.get("gaze", {})
        pres = choices_out.get("presence", {})
        vad_pause_scale = (
            GAZE_PAUSE_SCALE
            if (
                gaze.get("top") == "looking_away"
                and float(gaze.get("confidence", 0.0)) >= GAZE_PAUSE_MIN_CONFIDENCE
            )
            else 1.0
        )

        # Reflex pose hint (only on fresh edge-trigger so it never flickers).
        reflex_pose_hint: str | None = None
        for bp in newly_triggered:
            if bp.reflex_pose:
                reflex_pose_hint = bp.reflex_pose
                break

        # Media escalation recommendation for the next VLM turn.
        escalate_media: Literal["none", "still_detail", "video_burst"] = "none"
        for bp in active_probes:
            if bp.escalates_media == "video_burst" and allow_video:
                escalate_media = "video_burst"
                break
            if bp.escalates_media == "still_detail":
                escalate_media = "still_detail"
            elif bp.escalates_media == "video_burst" and not allow_video and escalate_media == "none":
                escalate_media = "still_detail"

        # Proactive trigger evaluation (never fires on very first baseline frame).
        should_trigger = False
        proactive_reason = ""
        proactive_cues: list[str] = []
        cur_presence = str(pres.get("top") or "present")
        returned_to_camera = (
            self._last_presence == "away"
            and cur_presence in ("present", "multiple")
            and float(pres.get("confidence", 0.0)) >= RETURNED_MIN_CONFIDENCE
        )
        self._last_presence = cur_presence

        if not self._has_baseline:
            self._has_baseline = True
            self._last_proactive_ts = ts
            proactive_reason = "proactive_baseline"
        elif mode == "proactive":
            global_ready = (ts - self._last_proactive_ts) >= self.proactive_cooldown_s
            if global_ready:
                for bp in newly_triggered:
                    if not bp.proactive:
                        continue
                    last_f = self._probe_last_fired.get(bp.name, 0.0)
                    if (ts - last_f) >= bp.cooldown_s:
                        should_trigger = True
                        proactive_reason = f"cue:{bp.name}"
                        proactive_cues = [bp.cue_phrase or bp.name]
                        self._probe_last_fired[bp.name] = ts
                        self._last_proactive_ts = ts
                        break
                if not should_trigger and returned_to_camera:
                    last_ret = self._probe_last_fired.get("returned", 0.0)
                    if (ts - last_ret) >= 25.0:
                        should_trigger = True
                        proactive_reason = "cue:returned_to_camera"
                        proactive_cues = ["caller just returned to the camera"]
                        self._probe_last_fired["returned"] = ts
                        self._last_proactive_ts = ts
                if (
                    not should_trigger
                    and self._last_vlm_vec is not None
                    and scene_delta >= self.proactive_scene_delta
                ):
                    should_trigger = True
                    proactive_reason = f"semantic_change:{scene_delta:.3f}"
                    proactive_cues = list(cue_phrases[:3])
                    self._last_proactive_ts = ts

        snapshot = {
            "ready": True,
            "backend": self.embedder.backend_name,
            "embed_ms": round(embed_ms, 1),
            "scene_delta": round(scene_delta, 4),
            "choices": choices_out,
            "binaries": binaries_out,
            "scores": scores_out,
            "active_cues": cue_phrases,
            "cues": cues,
            "pills": pills,
            "visual_summary": visual_summary,
            "escalate_media": escalate_media,
            "vad_pause_scale": vad_pause_scale,
        }
        return FrameObservation(
            should_trigger_proactive=should_trigger,
            proactive_reason=proactive_reason,
            proactive_cues=proactive_cues,
            scene_delta=scene_delta,
            escalate_media=escalate_media,
            reflex_pose_hint=reflex_pose_hint,
            vad_pause_scale=vad_pause_scale,
            snapshot=snapshot,
        )


class DecisionsVisionObserver:
    """Session-level VisionObserver uniting Tier-1 Decisions + ring buffer + Tier-2 escalation.

    Implements the `VisionObserver` protocol cleanly and falls back to `SmartVisionObserver`
    whenever `embedder` is None or fails to initialize.
    """

    def __init__(
        self,
        embedder: VisionEmbedder | None = None,
        *,
        catalog: ProbeCatalog = DEFAULT_TALKING_HEAD_PROBES,
        ema_alpha: float = 0.45,
        heartbeat_s: float = 30.0,
        proactive_cooldown_s: float = 12.0,
        semantic_diff_threshold: float = 0.18,
        proactive_scene_delta: float = 0.24,
        ring_maxlen: int = 6,
        retry_cooldown_s: float = 30.0,
        video_burst_max_frames: int = 4,
        video_burst_max_tokens: int = 108,
        video_burst_max_edge: int = 384,
    ) -> None:
        self._fallback = SmartVisionObserver(
            heartbeat_s=heartbeat_s,
            proactive_cooldown_s=proactive_cooldown_s,
        )
        self._engine = (
            VisualDecisionEngine(
                embedder,
                catalog=catalog,
                ema_alpha=ema_alpha,
                proactive_cooldown_s=proactive_cooldown_s,
                semantic_diff_threshold=semantic_diff_threshold,
                proactive_scene_delta=proactive_scene_delta,
            )
            if embedder is not None
            else None
        )
        self.heartbeat_s = float(heartbeat_s)
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.video_burst_max_frames = max(2, min(8, int(video_burst_max_frames)))
        self.video_burst_max_tokens = max(32, int(video_burst_max_tokens))
        self.video_burst_max_edge = max(128, int(video_burst_max_edge))
        self._ring: deque[tuple[float, str]] = deque(maxlen=max(2, int(ring_maxlen)))
        self._last_obs: FrameObservation | None = None
        self._last_obs_ts: float = 0.0
        self._last_motion_gray: np.ndarray | None = None
        self._embedder_disabled_reason: str | None = None
        self._embedder_permanent_error: bool = False
        self._embedder_retry_after: float = 0.0

    def _embedder_in_backoff(self, ts: float | None = None) -> bool:
        if self._embedder_disabled_reason is None:
            return False
        if self._embedder_permanent_error:
            return True
        now = time.monotonic() if ts is None else ts
        return now < self._embedder_retry_after

    @property
    def active_backend(self) -> str:
        if self._engine is not None and self._embedder_disabled_reason is None:
            return self._engine.embedder.backend_name
        return "pixel_diff"

    def reset(self) -> None:
        self._fallback.reset()
        if self._engine is not None:
            self._engine.reset_temporal_state()
        self._ring.clear()
        self._last_obs = None
        self._last_obs_ts = 0.0
        self._last_motion_gray = None

    def mark_vlm_sent(
        self,
        *,
        now: float | None = None,
        jpeg_b64: str | None = None,
    ) -> None:
        """Record that a frame/video burst was just sent to the VLM (syncs engine + pixel_diff baseline)."""
        ts = time.monotonic() if now is None else now
        if self._engine is not None:
            self._engine.mark_vlm_sent(now=ts)
        if jpeg_b64:
            gray = SmartVisionObserver._decode_tiny_gray(jpeg_b64)
            if gray is not None:
                self._fallback._last_sent_gray = gray
            self._fallback._last_sent_ts = ts

    def push_frame(self, jpeg_b64: str, *, now: float | None = None) -> None:
        clean = strip_data_url_prefix(jpeg_b64)
        if not clean:
            return
        ts = time.monotonic() if now is None else now
        self._ring.append((ts, clean))

    def get_ring_frames(
        self,
        *,
        max_frames: int = 4,
        max_age_s: float = 2.6,
        now: float | None = None,
    ) -> list[str]:
        """Return up to `max_frames` recent frames (even count >= 2 for Qwen4 temporal_patch=2)."""
        ts = time.monotonic() if now is None else now
        recent = [b for t, b in self._ring if (ts - t) <= max_age_s]
        if len(recent) < 2:
            return []
        cap = max(2, int(max_frames))
        if cap % 2 == 1:
            cap -= 1
        if len(recent) <= cap:
            # Ensure even frame count so temporal_patch_size=2 never pads unevenly.
            return recent[-(len(recent) - (len(recent) % 2)) :]
        # Evenly sample `cap` frames preserving first & latest frame.
        indices = np.linspace(0, len(recent) - 1, cap).round().astype(int).tolist()
        return [recent[i] for i in indices]

    def collect_aligned_video_burst_with_meta(
        self,
        geometry: VisionGeometry,
        *,
        now: float | None = None,
        max_frames: int | None = None,
        max_tokens: int | None = None,
        max_edge: int | None = None,
    ) -> tuple[list[str], str | None, dict[str, Any] | None]:
        """Collect recent ring frames, align them for VLM video-burst attachment, and summarize meta."""
        burst = self.get_ring_frames(
            max_frames=self.video_burst_max_frames if max_frames is None else max_frames,
            now=now,
        )
        if len(burst) < 2:
            return [], None, None
        tok_cap = self.video_burst_max_tokens if max_tokens is None else max_tokens
        edge_cap = self.video_burst_max_edge if max_edge is None else max_edge
        aligned: list[str] = []
        metas: list[dict[str, Any]] = []
        for f in burst:
            a, m = self._safe_align_jpeg_with_meta(
                f, max_tokens=tok_cap, geometry=geometry, max_edge=edge_cap
            )
            aligned.append(a)
            if m:
                metas.append(m)
        summary_meta: dict[str, Any] | None = None
        if metas:
            last_m = metas[-1]
            temporal = max(1, int(geometry.temporal_patch_size or 2))
            per_frame_tok = int(last_m.get("est_tokens") or 0)
            total_tok = per_frame_tok * max(1, (len(aligned) + temporal - 1) // temporal)
            summary_meta = {
                "width": int(last_m["width"]),
                "height": int(last_m["height"]),
                "est_tokens": total_tok,
                "passthrough": all(bool(m.get("passthrough")) for m in metas),
                "resized": any(bool(m.get("resized")) for m in metas),
                "patch_align_px": int(last_m.get("patch_align_px") or geometry.patch_align_px),
                "frames": len(aligned),
            }
        return aligned, burst[-1], summary_meta

    def collect_aligned_video_burst(
        self,
        geometry: VisionGeometry,
        *,
        now: float | None = None,
        max_frames: int | None = None,
        max_tokens: int | None = None,
        max_edge: int | None = None,
    ) -> tuple[list[str], str | None]:
        """Collect recent ring frames and align them for VLM video-burst attachment.

        Returns `(aligned_frames, last_raw_jpeg_b64)`; returns `([], None)` when fewer than
        2 frames are available in the ring buffer.
        """
        aligned, last_raw, _meta = self.collect_aligned_video_burst_with_meta(
            geometry,
            now=now,
            max_frames=max_frames,
            max_tokens=max_tokens,
            max_edge=max_edge,
        )
        return aligned, last_raw

    async def process_frame(
        self,
        jpeg_b64: str,
        *,
        mode: str,
        now: float | None = None,
        allow_video: bool = False,
        request_id: str | None = None,
        push_to_ring: bool = True,
    ) -> FrameObservation:
        """Async Tier-1 classification of one incoming webcam frame."""
        ts = time.monotonic() if now is None else now
        if push_to_ring:
            self.push_frame(jpeg_b64, now=ts)

        norm_mode = "smart_kv" if mode == "smart" else mode
        if norm_mode == "off" or not jpeg_b64:
            return FrameObservation(snapshot={"ready": False, "backend": self.active_backend})

        if self._engine is None or self._embedder_in_backoff(ts):
            trig, diff, reason = self._fallback.observe_frame(jpeg_b64, mode=norm_mode, now=ts)
            retry_in = (
                round(max(0.0, self._embedder_retry_after - ts), 1)
                if (self._embedder_disabled_reason and not self._embedder_permanent_error)
                else None
            )
            obs = FrameObservation(
                should_trigger_proactive=trig,
                proactive_reason=reason,
                scene_delta=diff,
                snapshot={
                    "ready": True,
                    "backend": "pixel_diff",
                    "scene_delta": round(diff, 4),
                    "active_cues": [],
                    "visual_summary": "",
                    "disabled_reason": self._embedder_disabled_reason,
                    "retry_in_s": retry_in,
                },
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs

        was_degraded = self._embedder_disabled_reason is not None
        try:
            t0 = time.monotonic()
            rid = request_id or f"th-emb-{uuid.uuid4().hex[:8]}"
            # Embed image FIRST so FailoverVisionEmbedder settles any primary <-> secondary
            # transition before ensure_ready() matches text prototypes to the exact active backend.
            vec = await self._engine.embedder.embed_image(jpeg_b64, request_id=rid)
            await self._engine.ensure_ready()
            if was_degraded:
                logger.info(
                    "Tier-1 VisionEmbedder (%s) recovered after transient fallback",
                    self._engine.embedder.backend_name,
                )
                self._embedder_disabled_reason = None
                self._embedder_retry_after = 0.0
            # When consecutive frames show real pixel motion and the active embedder supports
            # native multi-frame video clips (e.g. local CUDA; skipped on image-only heylook_ane),
            # run a 2-frame temporal clip pass for motion/gesture probes (`waving`, `active_motion`).
            motion_vec: np.ndarray | None = None
            cur_gray = SmartVisionObserver._decode_tiny_gray(jpeg_b64)
            motion_diff = (
                SmartVisionObserver._frame_diff(cur_gray, self._last_motion_gray)
                if (cur_gray is not None and self._last_motion_gray is not None)
                else 0.0
            )
            if cur_gray is not None:
                self._last_motion_gray = cur_gray
            supports_vid = bool(getattr(self._engine.embedder, "supports_video_frames", True))
            if supports_vid and motion_diff >= 0.025 and len(self._ring) >= 2:
                prev_ts, prev_b64 = self._ring[-2]
                if 0.0 <= (ts - prev_ts) <= 2.5:
                    pair = [prev_b64, self._ring[-1][1]]
                    try:
                        motion_vec = await self._engine.embedder.embed_frames(
                            pair, request_id=f"{rid}-m"
                        )
                    except Exception as exc:
                        _motion_embed_failed(exc)
            embed_ms = (time.monotonic() - t0) * 1000.0
            obs = self._engine.score_vector(
                vec,
                motion_vec=motion_vec,
                mode=norm_mode,
                embed_ms=embed_ms,
                now=ts,
                allow_video=allow_video,
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs
        except Exception as exc:
            if _is_embed_cancelled_error(exc):
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return self._last_obs or FrameObservation(
                    snapshot={"ready": False, "backend": self.active_backend}
                )
            is_permanent = isinstance(exc, FileNotFoundError)
            self._embedder_permanent_error = is_permanent
            self._embedder_disabled_reason = str(exc)
            self._embedder_retry_after = float("inf") if is_permanent else (ts + self.retry_cooldown_s)
            logger.warning(
                "Tier-1 VisionEmbedder (%s) unavailable (%s); falling back to SmartVisionObserver: %s",
                self._engine.embedder.backend_name,
                "permanent" if is_permanent else f"retrying in {self.retry_cooldown_s:.0f}s",
                exc,
            )
            trig, diff, reason = self._fallback.observe_frame(jpeg_b64, mode=norm_mode, now=ts)
            obs = FrameObservation(
                should_trigger_proactive=trig,
                proactive_reason=reason,
                scene_delta=diff,
                snapshot={
                    "ready": True,
                    "backend": "pixel_diff",
                    "scene_delta": round(diff, 4),
                    "active_cues": [],
                    "visual_summary": "",
                    "disabled_reason": self._embedder_disabled_reason,
                    "retry_in_s": None if is_permanent else round(self.retry_cooldown_s, 1),
                },
            )
            self._last_obs = obs
            self._last_obs_ts = ts
            return obs

    @staticmethod
    def _safe_align_jpeg_with_meta(
        jpeg_b64: str,
        *,
        max_tokens: int,
        geometry: VisionGeometry,
        max_edge: int | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Patch-align JPEG bytes and return `(aligned_b64, meta)`; preserve synthetic test payloads."""
        try:
            aligned, meta = prepare_aligned_jpeg_b64_with_meta(
                jpeg_b64,
                max_tokens=max_tokens,
                patch_align_px=geometry.patch_align_px,
                min_pixels=geometry.min_pixels,
                max_pixels=geometry.max_pixels,
                max_edge=max_edge,
                quality=85,
            )
            meta["frames"] = 1
            return aligned, meta
        except Exception as exc:
            _align_failed(exc)
            return strip_data_url_prefix(jpeg_b64), None

    @staticmethod
    def _safe_align_jpeg(
        jpeg_b64: str,
        *,
        max_tokens: int,
        geometry: VisionGeometry,
        max_edge: int | None = None,
    ) -> str:
        """Patch-align JPEG bytes; preserve synthetic test payloads verbatim if not real JPEG."""
        aligned, _meta = DecisionsVisionObserver._safe_align_jpeg_with_meta(
            jpeg_b64,
            max_tokens=max_tokens,
            geometry=geometry,
            max_edge=max_edge,
        )
        return aligned

    @staticmethod
    def _regex_deixis(user_text: str) -> DeixisDecision:
        text = (user_text or "").strip()
        if not text:
            return DeixisDecision()
        if _MOTION_DEIXIS_RE.search(text):
            return DeixisDecision(kind="motion", source="regex")
        if _DETAIL_DEIXIS_RE.search(text):
            return DeixisDecision(kind="detail", source="regex")
        return DeixisDecision(kind="none", source="regex")

    async def classify_deixis(
        self,
        user_text: str,
        *,
        now: float | None = None,
    ) -> DeixisDecision:
        """Classify whether spoken/typed `user_text` asks for a detail still or motion video burst.

        Uses EmbeddingGemma 2 contrastive text probes when the Tier-1 embedder is active and
        non-degenerate; falls back transparently to `_MOTION_DEIXIS_RE` / `_DETAIL_DEIXIS_RE`
        when running in pixel-diff / mock mode or on a transient embedder error.
        """
        text = (user_text or "").strip()
        if not text:
            return DeixisDecision()
        ts = time.monotonic() if now is None else now
        if (
            self._engine is None
            or self._engine.catalog.deixis is None
            or self._embedder_in_backoff(ts)
        ):
            return self._regex_deixis(text)
        min_words = max(1, int(self._engine.catalog.deixis.min_words))
        if len(text.split()) < min_words:
            return self._regex_deixis(text)
        try:
            t0 = time.monotonic()
            await self._engine.ensure_ready()
            if not self._engine.deixis_ready:
                return self._regex_deixis(text)
            mat = await self._engine.embedder.embed_texts([text])
            # Re-sync prototypes if FailoverEmbedder switched backend during embed_texts.
            if not self._engine.ready:
                await self._engine.ensure_ready()
            if not self._engine.deixis_ready:
                return self._regex_deixis(text)
            embed_ms = (time.monotonic() - t0) * 1000.0
            return self._engine.score_deixis_vector(mat[0], embed_ms=embed_ms)
        except Exception as exc:
            logger.debug("Semantic deixis probe failed; falling back to regex: %s", exc)
            return self._regex_deixis(text)

    async def inspect_turn(
        self,
        *,
        latest_jpeg_b64: str | None,
        detail_jpeg_b64: str | None = None,
        vision_enabled: bool,
        mode: str = "smart",
        now: float | None = None,
        user_text: str = "",
        allow_video: bool = False,
        force_detail: bool = False,
        geometry: VisionGeometry | None = None,
        ambient_max_tokens: int = 128,
        detail_max_tokens: int = 260,
        video_burst_fps: float = 2.0,
        deixis: DeixisDecision | None = None,
    ) -> VisionDecision:
        """Select Tier-1 cues-only, patch-aligned still, or zero-MP4 video burst for a turn."""
        norm_mode = "smart_kv" if mode == "smart" else mode
        if not vision_enabled or norm_mode == "off" or not (latest_jpeg_b64 or detail_jpeg_b64):
            return VisionDecision(attach_image_b64=None, reason="vision_off", media_tier="none")

        geom = geometry or VisionGeometry()
        ts = time.monotonic() if now is None else now
        detail_src = detail_jpeg_b64 or latest_jpeg_b64 or ""
        ambient_src = latest_jpeg_b64 or detail_src

        # Fallback path when no Tier-1 embedding engine is active.
        if self._engine is None or self._embedder_in_backoff(ts):
            resolved_deixis = deixis if deixis is not None else self._regex_deixis(user_text)
            has_motion_deixis = resolved_deixis.kind == "motion"
            has_detail_deixis = resolved_deixis.kind == "detail"
            if force_detail or has_detail_deixis or has_motion_deixis:
                if allow_video and has_motion_deixis:
                    aligned_burst, last_raw, burst_meta = self.collect_aligned_video_burst_with_meta(
                        geom, now=ts
                    )
                    if aligned_burst:
                        self.mark_vlm_sent(now=ts, jpeg_b64=last_raw)
                        return VisionDecision(
                            attach_image_b64=None,
                            attach_video_frames_b64=aligned_burst,
                            attach_video_fps=video_burst_fps,
                            media_tier="video_burst",
                            reason="motion_deixis_video_burst",
                            media_meta=burst_meta,
                        )
                aligned, img_meta = self._safe_align_jpeg_with_meta(
                    detail_src, max_tokens=detail_max_tokens, geometry=geom
                )
                self.mark_vlm_sent(now=ts, jpeg_b64=detail_src)
                return VisionDecision(
                    attach_image_b64=aligned,
                    media_tier="still_detail",
                    reason="show_and_tell_forced" if force_detail else "visual_deixis_detail",
                    media_meta=img_meta,
                )
            dec = await self._fallback.inspect_turn(
                latest_jpeg_b64=detail_src if norm_mode == "show_and_tell" else ambient_src,
                vision_enabled=vision_enabled,
                mode=norm_mode,
                now=ts,
            )
            if dec.attach_image_b64:
                tok_budget = detail_max_tokens if norm_mode == "show_and_tell" else ambient_max_tokens
                aligned, img_meta = self._safe_align_jpeg_with_meta(
                    dec.attach_image_b64, max_tokens=tok_budget, geometry=geom
                )
                return VisionDecision(
                    attach_image_b64=aligned,
                    visual_summary=dec.visual_summary,
                    reason=dec.reason,
                    media_tier="still_detail" if norm_mode == "show_and_tell" else "still_ambient",
                    media_meta=img_meta,
                )
            return VisionDecision(
                attach_image_b64=None,
                visual_summary=dec.visual_summary,
                reason=dec.reason,
                media_tier="cues_only" if dec.visual_summary else "none",
            )

        # Tier-1 EmbeddingGemma 2 active path: ensure we have a fresh observation.
        obs = self._last_obs
        if obs is None or (ts - self._last_obs_ts) > 1.2:
            obs = await self.process_frame(
                ambient_src,
                mode=norm_mode,
                now=ts,
                allow_video=allow_video,
                push_to_ring=False,
            )
        # If process_frame triggered fallback due to an error, delegate cleanly.
        if self._embedder_in_backoff(ts):
            return await self.inspect_turn(
                latest_jpeg_b64=latest_jpeg_b64,
                detail_jpeg_b64=detail_jpeg_b64,
                vision_enabled=vision_enabled,
                mode=norm_mode,
                now=ts,
                user_text=user_text,
                allow_video=allow_video,
                force_detail=force_detail,
                geometry=geom,
                ambient_max_tokens=ambient_max_tokens,
                detail_max_tokens=detail_max_tokens,
                video_burst_fps=video_burst_fps,
                deixis=deixis,
            )

        if deixis is not None:
            resolved_deixis = deixis
        elif user_text and not (force_detail and not allow_video):
            resolved_deixis = await self.classify_deixis(user_text, now=ts)
        else:
            resolved_deixis = DeixisDecision()
        has_motion_deixis = resolved_deixis.kind == "motion"
        has_detail_deixis = resolved_deixis.kind == "detail"

        snap = obs.snapshot
        cues = list(snap.get("active_cues") or [])
        summary = str(snap.get("visual_summary") or "")
        scene_delta = self._engine.current_scene_delta()
        elapsed_vlm = self._engine.seconds_since_last_vlm(now=ts)

        # 1) Motion burst escalation (zero-MP4 2-4 frames when supported by heylook + Qwen4).
        want_video = allow_video and (has_motion_deixis or obs.escalate_media == "video_burst")
        if want_video:
            aligned_burst, last_raw, burst_meta = self.collect_aligned_video_burst_with_meta(
                geom, now=ts
            )
            if aligned_burst:
                self.mark_vlm_sent(now=ts, jpeg_b64=last_raw)
                motion_reason = (
                    "semantic_motion_deixis_video"
                    if (has_motion_deixis and resolved_deixis.source == "semantic")
                    else ("motion_deixis_video" if has_motion_deixis else "tier1_motion_video")
                )
                return VisionDecision(
                    attach_image_b64=None,
                    visual_summary="",  # the VLM sees the pixels; cue text would only bias it
                    reason=motion_reason,
                    attach_video_frames_b64=aligned_burst,
                    attach_video_fps=video_burst_fps,
                    media_tier="video_burst",
                    cues=cues,
                    media_meta=burst_meta,
                )

        # 2) Detail still escalation (Show & Tell, explicit button, visual deixis, or salient prop).
        if (
            force_detail
            or norm_mode == "show_and_tell"
            or has_detail_deixis
            or has_motion_deixis
            or obs.escalate_media in ("still_detail", "video_burst")
        ):
            aligned, img_meta = self._safe_align_jpeg_with_meta(
                detail_src, max_tokens=detail_max_tokens, geometry=geom
            )
            self.mark_vlm_sent(now=ts, jpeg_b64=detail_src)
            if force_detail:
                why = "show_and_tell_forced"
            elif norm_mode == "show_and_tell":
                why = "show_and_tell"
            elif has_detail_deixis or has_motion_deixis:
                why = (
                    "semantic_visual_deixis"
                    if resolved_deixis.source == "semantic"
                    else "visual_deixis"
                )
            else:
                why = f"tier1_escalate:{obs.escalate_media}"
            return VisionDecision(
                attach_image_b64=aligned,
                visual_summary="",  # the VLM sees the pixels; cue text would only bias it
                reason=why,
                media_tier="still_detail",
                cues=cues,
                media_meta=img_meta,
            )

        # 3) First VLM frame, large semantic delta, or periodic heartbeat -> compact ambient still.
        is_first = self._engine._last_vlm_vec is None
        if (
            is_first
            or scene_delta >= self._engine.semantic_diff_threshold
            or elapsed_vlm >= self.heartbeat_s
        ):
            aligned, img_meta = self._safe_align_jpeg_with_meta(
                ambient_src, max_tokens=ambient_max_tokens, geometry=geom
            )
            self.mark_vlm_sent(now=ts, jpeg_b64=ambient_src)
            if is_first:
                why = "first_frame"
            elif scene_delta >= self._engine.semantic_diff_threshold:
                why = f"semantic_delta:{scene_delta:.3f}"
            else:
                why = f"heartbeat:{elapsed_vlm:.1f}s"
            return VisionDecision(
                attach_image_b64=aligned,
                visual_summary="",  # the VLM sees the pixels; cue text would only bias it
                reason=why,
                media_tier="still_ambient",
                cues=cues,
                media_meta=img_meta,
            )

        # 4) Routine static scene -> cues-only text on user turn (0 image tokens, full KV cache hit).
        return VisionDecision(
            attach_image_b64=None,
            # Image-free turn: the probes are the only camera signal, so their cues go in. With
            # none firing, say only what the scene-change check measured.
            visual_summary=summary or "[Live camera cues: scene unchanged]",
            reason=f"tier1_cues_kv_reuse:{scene_delta:.3f}",
            media_tier="cues_only",
            cues=cues,
        )
