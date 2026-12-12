"""Fit the camera probe cut-offs to labeled photos, for high precision.

A wrong camera cue reaching the LLM is worse than a missed one, so each cut-off is the lowest
value at which the labeled photos show at least `--precision` of firings to be right.

Photos go in one folder per probe and option:

    <photos>/presence/away/*.jpg        choice probe: one folder per option
    <photos>/presence/present/*.jpg
    <photos>/thumbs_up/yes/*.jpg        on/off probe: yes and no
    <photos>/thumbs_up/no/*.jpg
    <photos>/waving/yes/clip1/*.jpg     motion probe: one subfolder of frames per clip

Probes that escalate to a video burst (waving, active_motion) are scored live on the still
and on a two-frame motion clip, whichever is higher, so stills alone understate them: they
take clips, the last two frames of each in name order. Photos are shrunk and re-encoded the
way the browser prepares classifier frames. Only probes with photos are touched; everything
else is copied unchanged. Run on the machine
that runs the orchestrator, with the stack stopped (it loads the embedder onto the GPU):

    .venv/bin/python -m talking_head.orchestrator.probe_calibration PHOTOS --out probes.json

then point `[vision] probe_catalog` at the output.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import io
import json
import sys
from pathlib import Path
from typing import Any

from talking_head.orchestrator.decisions_vision import (
    DEFAULT_PROBE_CATALOG_PATH,
    VisionEmbedder,
    VisualDecisionEngine,
    load_probe_catalog,
)

# Reasoned, not measured: below this many photos on either side of a cut-off, a precision
# figure is noise, so the probe keeps its current numbers.
MIN_PHOTOS_PER_SIDE = 10
# Precision a cue must reach on the photos (prefer missing a cue over a false one).
DEFAULT_PRECISION = 0.95
# A cut-off no probability reaches: the cue never fires.
NEVER = 1.01
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
# Inherited from the browser's classifier frames (web/js/call.js: toDataURL("image/jpeg", 0.85)).
CLASSIFIER_JPEG_QUALITY = 85


def precision_cutoff(
    positives: list[float], negatives: list[float], target: float
) -> tuple[float, float, float] | None:
    """Lowest cut-off whose firings are at least `target` right.

    Returns (cut-off, precision, recall) at that cut-off, or None when no cut-off reaches the
    target (the cue should not fire).
    """
    best: tuple[float, float, float] | None = None
    for cut in sorted(set(positives), reverse=True):
        tp = sum(1 for s in positives if s >= cut)
        fp = sum(1 for s in negatives if s >= cut)
        prec = tp / (tp + fp)
        if prec >= target:
            best = (cut, prec, tp / len(positives))
    return best


def _photos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _samples(folder: Path, *, clips: bool) -> list[list[Path]]:
    """Each sample is its frames: one photo, or the frames of one clip subfolder."""
    if not clips:
        return [[p] for p in _photos(folder)]
    if not folder.is_dir():
        return []
    found = (_photos(d) for d in sorted(folder.iterdir()) if d.is_dir())
    return [frames for frames in found if len(frames) >= 2]


def _frame_b64(path: Path, max_edge: int | None) -> str:
    """The file as the browser would send it: longest edge at most max_edge, JPEG."""
    if max_edge is None:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_edge, max_edge))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=CLASSIFIER_JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _snapshots(
    engine: VisualDecisionEngine, samples: list[list[Path]], max_edge: int | None
) -> list[dict[str, Any]]:
    """Score each sample alone: no smoothing or hysteresis carried from the one before."""
    out: list[dict[str, Any]] = []
    for frames in samples:
        engine.reset_temporal_state()
        b64 = [_frame_b64(f, max_edge) for f in frames[-2:]]
        vec = await engine.embedder.embed_image(b64[-1])
        motion = await engine.embedder.embed_frames(b64) if len(b64) == 2 else None
        out.append(engine.score_vector(vec, motion_vec=motion, mode="smart_kv").snapshot)
    return out


async def calibrate(
    embedder: VisionEmbedder,
    photos: Path,
    catalog_path: Path,
    *,
    precision: float = DEFAULT_PRECISION,
    max_edge: int | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Return the calibrated catalog (as JSON data) and a report, one line per cue."""
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    out = copy.deepcopy(raw)
    # ema_alpha=1.0: each photo's probabilities are its own, as on a first frame.
    engine = VisualDecisionEngine(embedder, catalog=load_probe_catalog(catalog_path), ema_alpha=1.0)
    await engine.ensure_ready()
    report: list[str] = []

    for choice in out.get("choices", []):
        name = choice["name"]
        by_option = {opt: _samples(photos / name / opt, clips=False) for opt in choice["options"]}
        if not any(by_option.values()):
            continue
        snaps = {opt: await _snapshots(engine, ss, max_edge) for opt, ss in by_option.items()}
        for opt, cue in choice.get("cues", {}).items():
            # The cue fires only when its option is on top, so a photo counts with the
            # option's probability when on top, else 0.
            def score(s: dict[str, Any], opt: str = opt) -> float:
                c = s["choices"][name]
                return float(c["probs"][opt]) if c["top"] == opt else 0.0

            pos = [score(s) for s in snaps[opt]]
            neg = [score(s) for o, ss in snaps.items() if o != opt for s in ss]
            report.append(_apply(cue, "min_confidence", f"{name}:{opt}", pos, neg, precision))

    for binary in out.get("binaries", []):
        name = binary["name"]
        clips = binary.get("escalates_media") == "video_burst"
        yes = _samples(photos / name / "yes", clips=clips)
        no = _samples(photos / name / "no", clips=clips)
        if not (yes or no):
            if clips and (_photos(photos / name / "yes") or _photos(photos / name / "no")):
                report.append(
                    f"{name}: kept (scored live with two-frame motion; give clips, "
                    "one subfolder of frames each, not single photos)"
                )
            continue
        pos = [float(s["binaries"][name]["prob"]) for s in await _snapshots(engine, yes, max_edge)]
        neg = [float(s["binaries"][name]["prob"]) for s in await _snapshots(engine, no, max_edge)]
        old_on = binary.get("on_threshold")
        gap = float(binary.get("on_threshold", 0.68)) - float(binary.get("off_threshold", 0.45))
        report.append(_apply(binary, "on_threshold", name, pos, neg, precision))
        if binary.get("on_threshold") != old_on:
            # Keep the hysteresis gap the probe had, so a cue does not flicker at the cut-off.
            binary["off_threshold"] = round(max(0.0, float(binary["on_threshold"]) - gap), 4)

    return out, report


def _apply(
    target: dict[str, Any], key: str, label: str, pos: list[float], neg: list[float], precision: float
) -> str:
    old = target.get(key)
    if len(pos) < MIN_PHOTOS_PER_SIDE or len(neg) < MIN_PHOTOS_PER_SIDE:
        return f"{label}: kept {old} (need {MIN_PHOTOS_PER_SIDE}+ photos each side; have {len(pos)} / {len(neg)})"
    found = precision_cutoff(pos, neg, precision)
    if found is None:
        target[key] = NEVER
        return f"{label}: never fires (no cut-off reaches precision {precision}; was {old})"
    cut, prec, recall = found
    target[key] = round(cut, 4)
    return f"{label}: {old} -> {target[key]} (precision {prec:.2f}, catches {recall:.0%} of {len(pos)})"


def main(argv: list[str] | None = None) -> int:
    from talking_head.clients.embeddings import LocalCudaEmbeddingGemma2
    from talking_head.config import load_config

    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("photos", type=Path, help="folder of labeled photos (see module docs)")
    ap.add_argument("--out", type=Path, required=True, help="where to write the calibrated catalog")
    ap.add_argument("--catalog", type=Path, default=None, help="catalog to start from (default: the configured one)")
    ap.add_argument("--config", default="talking-head.toml")
    ap.add_argument("--precision", type=float, default=DEFAULT_PRECISION)
    args = ap.parse_args(argv)

    config = load_config(args.config)
    catalog_path = args.catalog or Path(config.vision.probe_catalog or DEFAULT_PROBE_CATALOG_PATH)
    embedder = LocalCudaEmbeddingGemma2(
        config.vision.embedding_model_path,
        device=config.vision.embedding_device,
        prompt_name=config.vision.embedding_prompt_name,
        dimensions=config.vision.embedding_dimensions,
        vision_tokens=config.vision.embedding_vision_tokens,
        min_free_vram_mb=config.vision.classifier_min_free_vram_mb,
    )

    async def run() -> tuple[dict[str, Any], list[str]]:
        try:
            return await calibrate(
                embedder,
                args.photos,
                catalog_path,
                precision=args.precision,
                max_edge=config.vision.classifier_max_edge,
            )
        finally:
            await embedder.aclose()

    data, report = asyncio.run(run())
    if not report:
        print(f"No labeled photos found under {args.photos}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"Wrote {args.out}; set [vision] probe_catalog to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
