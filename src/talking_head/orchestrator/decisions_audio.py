"""Phase 2A: Live Tier-1 Audio Decisions probes powered by EmbeddingGemma 2.

Runs in parallel with STT on each spoken turn (typically on heylook's non-evicting
`coreai-ane` `embeddinggemma-2-ane` worker, or local CUDA if its audio tower is enabled)
to catch paralinguistic affect that raw pitch/RMS acoustics cannot distinguish reliably
from Turn 1: laughter/chuckling, frustration/anger, downcast/sad tone, and genuine
excitement.

Design invariants:
- **Zero-eviction & non-blocking**: Runs concurrently with ANE STT under a tight post-STT
  timeout budget (`TurnManager.audio_probe_max_wait_s`), with cooperative `abort_request()`
  on barge-in. A cold or slow audio worker never stalls a live turn.
- **Runtime space parity**: Text prototypes are embedded via `embed_texts_for_audio()` on
  the exact runtime that handles `embed_audio()` (`heylook_ane` when local CUDA keeps
  `enable_audio_tower=False`), cached once per runtime.
- **Whisper-first preservation**: Whisper detection stays exclusively in
  `ParalinguisticVoiceObserver` (AGC-safe voicing drop + breath tilt); `merge_caller_voice_cues`
  never overrides or mixes cues into a whispered turn.
- **KV-cache safe**: Merged `[Caller voice: ...]` cues are placed strictly on the user turn,
  never in `system_prompt`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from talking_head.audio_utils import pcm16_to_wav_bytes, resample_pcm16_mono
from talking_head.background import ThrottledWarning
from talking_head.clients.embeddings import (
    MIN_AUDIO_PROBE_SECONDS,
    is_embed_cancelled_error,
    l2_normalize_rows,
)
from talking_head.orchestrator.decisions_vision import DEFAULT_PROBE_CATALOG_PATH
from talking_head.orchestrator.paralinguistic_voice import VoiceCueObservation

logger = logging.getLogger(__name__)
_audio_probe_failed = ThrottledWarning(
    logger, "Live audio Decisions probe unavailable; continuing with STT acoustics only"
)

_AUDIO_SR = 16000
_MAX_LIVE_AUDIO_SECONDS = 15.0
_ACTIVE_RMS_WINDOW_S = 0.1


def pcm16_active_rms(pcm16: bytes, sample_rate: int = _AUDIO_SR) -> float:
    """Return peak 100 ms window RMS in `[0.0, 1.0]` for mono little-endian PCM16 bytes.

    Using the peak short window avoids penalizing crisp laughs, sighs, or claps surrounded
    by VAD pre-roll and trailing silence while still rejecting quiet room hiss or faint breath.
    """
    n_even = len(pcm16) - (len(pcm16) % 2)
    if n_even <= 0:
        return 0.0
    samples = np.frombuffer(pcm16[:n_even], dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    sr = max(1, int(sample_rate))
    win = max(1, int(round(sr * _ACTIVE_RMS_WINDOW_S)))
    if samples.size <= win:
        return float(np.sqrt(np.mean(samples * samples)))
    n_full = samples.size // win
    frames = samples[: n_full * win].reshape(n_full, win)
    peak_rms = float(np.max(np.sqrt(np.mean(frames * frames, axis=1))))
    tail = samples[n_full * win :]
    if tail.size >= max(1, win // 4):
        tail_rms = float(np.sqrt(np.mean(tail * tail)))
        if tail_rms > peak_rms:
            peak_rms = tail_rms
    return peak_rms

# Generic acoustic phrases suppressed when a more specific semantic audio probe fires.
_REDUNDANT_ACOUSTIC_CUES: dict[str, frozenset[str]] = {
    "excited": frozenset({"bright and animated", "expressive and upbeat"}),
    "sad_downcast": frozenset({"quiet and subdued", "low-energy and hesitant"}),
    "angry_frustrated": frozenset({"urgent and intense"}),
}


@dataclass(frozen=True)
class AudioProbe:
    """One contrastive audio-to-text Decisions probe (`mean(pos) - mean(neg) >= threshold`)."""

    name: str
    positive_prompts: tuple[str, ...]
    negative_prompts: tuple[str, ...]
    threshold: float
    cue_phrase: str
    suppresses: tuple[str, ...] = ()
    # Optional standalone cue injected when STT returns empty text (e.g. "[Caller laughed]")
    # so the avatar still reacts naturally to wordless laughter, sighs, or applause.
    non_speech_cue: str = ""
    # Optional per-session cooldown (seconds) between repeated injections for steady-state
    # background probes (e.g. room music).
    cooldown_s: float = 0.0
    # When True, yield cue slots to vocal affect and ParalinguisticVoiceObserver cues first.
    low_priority: bool = False


@dataclass(frozen=True)
class AudioProbeCatalog:
    """Set of live audio probes embedded once per audio runtime."""

    probes: tuple[AudioProbe, ...]


@dataclass
class AudioCueObservation:
    """Result of scoring one spoken turn's audio waveform against live audio probes."""

    cues: list[str] = field(default_factory=list)
    fired: list[str] = field(default_factory=list)
    margins: dict[str, float] = field(default_factory=dict)
    backend: str = ""
    embed_ms: float = 0.0
    skipped_reason: str = ""
    non_speech_reaction: str = ""
    probe_cues: dict[str, str] = field(default_factory=dict)
    low_priority_cues: list[str] = field(default_factory=list)
    probe_cooldowns_s: dict[str, float] = field(default_factory=dict)

    @property
    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": self.backend,
            "embed_ms": round(self.embed_ms, 1),
            "fired": list(self.fired),
            "cues": list(self.cues),
            "margins": dict(self.margins),
        }
        if self.non_speech_reaction:
            out["non_speech_reaction"] = self.non_speech_reaction
        if self.skipped_reason:
            out["skipped_reason"] = self.skipped_reason
        return out


def _parse_audio_probes(raw_list: Any) -> AudioProbeCatalog:
    probes = tuple(
        AudioProbe(
            name=str(p["name"]),
            positive_prompts=tuple(p["positive_prompts"]),
            negative_prompts=tuple(p["negative_prompts"]),
            threshold=float(p["threshold"]),
            cue_phrase=str(p["cue_phrase"]),
            suppresses=tuple(str(s) for s in (p.get("suppresses") or ())),
            non_speech_cue=str(p.get("non_speech_cue") or "").strip(),
            cooldown_s=max(0.0, float(p.get("cooldown_s") or 0.0)),
            low_priority=bool(p.get("low_priority", False)),
        )
        for p in (raw_list or ())
    )
    return AudioProbeCatalog(probes=probes)


def load_audio_probe_catalog(path: str | Path | None = None) -> AudioProbeCatalog:
    """Read `"audio_probes"` from a probe catalog JSON (defaults to `probes/default.json`).

    If a custom camera-only catalog path omits `"audio_probes"`, inherit `DEFAULT_AUDIO_PROBES`.
    Passing `"audio_probes": []` explicitly disables all audio probes.
    """
    raw = json.loads(Path(path or DEFAULT_PROBE_CATALOG_PATH).read_text(encoding="utf-8"))
    if "audio_probes" in raw:
        return _parse_audio_probes(raw["audio_probes"])
    if path is not None:
        return DEFAULT_AUDIO_PROBES
    return AudioProbeCatalog(probes=())


DEFAULT_AUDIO_PROBES = load_audio_probe_catalog()


async def _embed_audio_probe_texts(embedder: Any, texts: list[str]) -> np.ndarray:
    fn = getattr(embedder, "embed_texts_for_audio", embedder.embed_texts)
    try:
        mat = await fn(texts, task="query")
    except TypeError:
        mat = await fn(texts)
    return l2_normalize_rows(np.asarray(mat, dtype=np.float32))


class DecisionsAudioObserver:
    """Stateless-per-turn Tier-1 audio affect observer over the multimodal embedder."""

    def __init__(
        self,
        embedder: Any | None = None,
        *,
        catalog: AudioProbeCatalog = DEFAULT_AUDIO_PROBES,
        enabled: bool = True,
        min_audio_s: float = MIN_AUDIO_PROBE_SECONDS,
        max_audio_s: float = _MAX_LIVE_AUDIO_SECONDS,
        retry_cooldown_s: float = 30.0,
        max_cues: int = 2,
    ) -> None:
        self._embedder = embedder
        self.catalog = catalog
        self.enabled = bool(enabled)
        self.min_audio_s = max(0.25, float(min_audio_s))
        self.max_audio_s = max(self.min_audio_s, float(max_audio_s))
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.max_cues = max(1, int(max_cues))

        self._init_lock = asyncio.Lock()
        # backend_key -> ([(probe, pos_mat, neg_mat), ...], degenerate)
        self._prototypes_by_backend: dict[
            str, tuple[list[tuple[AudioProbe, np.ndarray, np.ndarray]], bool]
        ] = {}
        self._disabled_reason: str | None = None
        self._permanent_error: bool = False
        self._retry_after: float = 0.0

    @property
    def supports_audio(self) -> bool:
        return (
            self.enabled
            and self._embedder is not None
            and bool(self.catalog.probes)
            and hasattr(self._embedder, "embed_audio")
            and bool(getattr(self._embedder, "supports_audio", False))
        )

    def _audio_backend_name(self) -> str:
        if self._embedder is None:
            return "none"
        return str(getattr(self._embedder, "audio_backend_name", self._embedder.backend_name))

    def _in_backoff(self, ts: float | None = None) -> bool:
        if self._disabled_reason is None:
            return False
        if self._permanent_error:
            return True
        now = time.monotonic() if ts is None else ts
        return now < self._retry_after

    def _mark_recovered(self) -> None:
        if self._disabled_reason is not None:
            logger.info(
                "Live audio Decisions observer (%s) recovered",
                self._audio_backend_name(),
            )
            self._disabled_reason = None
            self._retry_after = 0.0

    def _mark_failed(self, exc: Exception, *, ts: float) -> None:
        is_permanent = isinstance(exc, (FileNotFoundError, NotImplementedError))
        self._permanent_error = is_permanent
        self._disabled_reason = str(exc)
        self._retry_after = float("inf") if is_permanent else (ts + self.retry_cooldown_s)
        _audio_probe_failed(exc)

    async def ensure_ready(self) -> tuple[list[tuple[AudioProbe, np.ndarray, np.ndarray]], bool]:
        """Embed audio probe text prompts once per audio runtime and cache normalized matrices."""
        assert self._embedder is not None
        backend = self._audio_backend_name()
        cached = self._prototypes_by_backend.get(backend)
        if cached is not None:
            return cached
        async with self._init_lock:
            backend = self._audio_backend_name()
            cached = self._prototypes_by_backend.get(backend)
            if cached is not None:
                return cached
            all_texts: list[str] = []
            slices: list[tuple[AudioProbe, int, int, int, int]] = []
            for probe in self.catalog.probes:
                if not probe.positive_prompts or not probe.negative_prompts:
                    continue
                ps = len(all_texts)
                all_texts.extend(probe.positive_prompts)
                pe = len(all_texts)
                ns = len(all_texts)
                all_texts.extend(probe.negative_prompts)
                ne = len(all_texts)
                slices.append((probe, ps, pe, ns, ne))
            if not slices:
                empty: tuple[list[tuple[AudioProbe, np.ndarray, np.ndarray]], bool] = ([], True)
                self._prototypes_by_backend[backend] = empty
                return empty

            mat = await _embed_audio_probe_texts(self._embedder, all_texts)
            actual_backend = self._audio_backend_name()
            bundles: list[tuple[AudioProbe, np.ndarray, np.ndarray]] = []
            overlaps: list[float] = []
            for probe, ps, pe, ns, ne in slices:
                pos_mat = mat[ps:pe]
                neg_mat = mat[ns:ne]
                overlaps.append(float(np.mean(pos_mat @ neg_mat.T)))
                bundles.append((probe, pos_mat, neg_mat))
            degenerate = bool(overlaps) and all(ov >= 0.985 for ov in overlaps)
            entry = (bundles, degenerate)
            self._prototypes_by_backend[actual_backend] = entry
            logger.info(
                "DecisionsAudioObserver ready (%s, %d probes, %d prompts%s)",
                actual_backend,
                len(bundles),
                len(all_texts),
                ", degenerate_mock" if degenerate else "",
            )
            return entry

    async def warm(self) -> bool:
        """Best-effort startup warm: pre-embed prototypes and compile the ANE audio graph."""
        if not self.supports_audio:
            return False
        assert self._embedder is not None
        try:
            await self.ensure_ready()
            # 0.5 s of 16 kHz PCM16 compiles/warms the ANE audio subgraph ahead of Turn 1.
            dummy_pcm = b"\x00\x00" * int(_AUDIO_SR * 0.5)
            dummy_wav = pcm16_to_wav_bytes(dummy_pcm, sample_rate=_AUDIO_SR)
            await self._embedder.embed_audio(dummy_wav, request_id=f"th-audwarm-{uuid.uuid4().hex[:6]}")
            self._mark_recovered()
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("DecisionsAudioObserver warm skipped: %s", exc)
            return False

    def score_vector(
        self,
        audio_vec: np.ndarray,
        bundles: list[tuple[AudioProbe, np.ndarray, np.ndarray]],
        *,
        backend: str,
        embed_ms: float = 0.0,
    ) -> AudioCueObservation:
        """Score one L2-normalized audio embedding against cached contrastive probe prototypes."""
        v = l2_normalize_rows(audio_vec)
        margins: dict[str, float] = {}
        passing: list[tuple[float, AudioProbe]] = []
        for probe, pos_mat, neg_mat in bundles:
            margin = float(np.mean(pos_mat @ v) - np.mean(neg_mat @ v))
            margins[probe.name] = round(margin, 4)
            if margin >= probe.threshold:
                passing.append((margin - probe.threshold, probe))

        # Primary probes outrank low-priority background probes; within each tier, strongest
        # excess over threshold wins first and suppresses lower-priority overlapping cues.
        passing.sort(key=lambda item: (item[1].low_priority, -item[0]))
        suppressed: set[str] = set()
        fired: list[str] = []
        cues: list[str] = []
        probe_cues: dict[str, str] = {}
        low_priority_cues: list[str] = []
        probe_cooldowns_s: dict[str, float] = {}
        non_speech_reaction = ""
        for _excess, probe in passing:
            if probe.name in suppressed:
                continue
            fired.append(probe.name)
            if probe.cue_phrase:
                cues.append(probe.cue_phrase)
                probe_cues[probe.name] = probe.cue_phrase
                if probe.low_priority:
                    low_priority_cues.append(probe.cue_phrase)
            if probe.cooldown_s > 0.0:
                probe_cooldowns_s[probe.name] = probe.cooldown_s
            if not non_speech_reaction and probe.non_speech_cue:
                non_speech_reaction = probe.non_speech_cue
            suppressed.update(probe.suppresses)
            if len(cues) >= self.max_cues:
                break

        return AudioCueObservation(
            cues=cues,
            fired=fired,
            margins=margins,
            backend=backend,
            embed_ms=round(embed_ms, 1),
            non_speech_reaction=non_speech_reaction,
            probe_cues=probe_cues,
            low_priority_cues=low_priority_cues,
            probe_cooldowns_s=probe_cooldowns_s,
        )

    async def observe_pcm16(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = _AUDIO_SR,
        request_id: str | None = None,
        now: float | None = None,
    ) -> AudioCueObservation:
        """Evaluate one spoken utterance's raw PCM16 waveform against live audio probes."""
        if not self.supports_audio:
            return AudioCueObservation(skipped_reason="disabled")
        ts = time.monotonic() if now is None else now
        if self._in_backoff(ts):
            return AudioCueObservation(backend=self._audio_backend_name(), skipped_reason="backoff")

        n_even = len(pcm16) - (len(pcm16) % 2)
        sr = max(1, int(sample_rate))
        duration_s = (n_even / 2.0) / float(sr)
        if duration_s < self.min_audio_s:
            return AudioCueObservation(
                backend=self._audio_backend_name(),
                skipped_reason="too_short",
            )

        clip_pcm = pcm16[:n_even]
        max_bytes = int(round(self.max_audio_s * sr)) * 2
        if len(clip_pcm) > max_bytes:
            # Keep the most recent tail so long turns stay fast and within model audio limits.
            clip_pcm = clip_pcm[-max_bytes:]

        if sr != _AUDIO_SR:
            clip_pcm = resample_pcm16_mono(clip_pcm, sr, _AUDIO_SR).tobytes()
        wav_bytes = pcm16_to_wav_bytes(clip_pcm, sample_rate=_AUDIO_SR)

        assert self._embedder is not None
        t0 = time.monotonic()
        try:
            # Embed audio FIRST so FailoverEmbedder settles backend before ensure_ready().
            vec = await self._embedder.embed_audio(wav_bytes, request_id=request_id)
            bundles, degenerate = await self.ensure_ready()
            self._mark_recovered()
            embed_ms = (time.monotonic() - t0) * 1000.0
            backend = self._audio_backend_name()
            if degenerate or not bundles:
                return AudioCueObservation(
                    backend=backend,
                    embed_ms=round(embed_ms, 1),
                    skipped_reason="degenerate",
                )
            return self.score_vector(vec, bundles, backend=backend, embed_ms=embed_ms)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if is_embed_cancelled_error(exc):
                return AudioCueObservation(
                    backend=self._audio_backend_name(),
                    embed_ms=round((time.monotonic() - t0) * 1000.0, 1),
                    skipped_reason="cancelled",
                )
            self._mark_failed(exc, ts=ts)
            return AudioCueObservation(
                backend=self._audio_backend_name(),
                embed_ms=round((time.monotonic() - t0) * 1000.0, 1),
                skipped_reason="error",
            )

    async def abort_request(self, request_id: str) -> None:
        if self._embedder is not None and hasattr(self._embedder, "abort_request"):
            await self._embedder.abort_request(request_id)


def merge_caller_voice_cues(
    voice_obs: VoiceCueObservation,
    audio_obs: AudioCueObservation | None,
    *,
    max_cues: int = 2,
    suppressed_probes: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[str], str]:
    """Merge STT acoustic cues and EmbeddingGemma 2 audio cues into one `[Caller voice: ...]` tag.

    - Whisper-first guard: when `voice_obs.is_whisper` is True, acoustic whisper wins alone.
    - Primary semantic audio cues (laughter, frustration, downcast, excitement, sigh, cough,
      applause) take priority and suppress overlapping generic acoustic energy labels while
      preserving pace/volume cues.
    - Low-priority background cues (e.g. `music_background`) yield to both primary audio cues
      and `ParalinguisticVoiceObserver` cues so steady room noise never crowds out speech cues.
    """
    if voice_obs.is_whisper:
        return list(voice_obs.cues), voice_obs.summary
    if audio_obs is None or not audio_obs.cues:
        return list(voice_obs.cues), voice_obs.summary

    suppressed_cues = {
        audio_obs.probe_cues[p]
        for p in suppressed_probes
        if p in audio_obs.probe_cues
    }
    low_priority_set = set(audio_obs.low_priority_cues)

    suppress_acoustic: set[str] = set()
    for probe_name in audio_obs.fired:
        if probe_name not in suppressed_probes:
            suppress_acoustic.update(_REDUNDANT_ACOUSTIC_CUES.get(probe_name, ()))

    merged: list[str] = []
    # 1) Primary (non-background) audio cues first
    for cue in audio_obs.cues:
        if cue and cue not in suppressed_cues and cue not in low_priority_set and cue not in merged:
            merged.append(cue)
    # 2) Acoustic speech cues next (never crowded out by low-priority background cues)
    for cue in voice_obs.cues:
        if cue and cue not in suppress_acoustic and cue not in merged:
            merged.append(cue)
    # 3) Low-priority background cues only if a slot remains
    for cue in audio_obs.cues:
        if cue and cue not in suppressed_cues and cue in low_priority_set and cue not in merged:
            merged.append(cue)
    merged = merged[: max(1, int(max_cues))]
    summary = f"[Caller voice: {', '.join(merged)}]" if merged else ""
    return merged, summary
