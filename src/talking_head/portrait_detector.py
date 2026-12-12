"""Finds the face a Workshop portrait is cropped around.

Grounding DINO is asked for "a face", which finds people, cartoons and puppets. It loads on the
first upload, not at startup, and runs on the CPU so it never takes GPU memory from a live call.
`ingest.py` falls back to YuNet, which finds people only, when this model is not available.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

Box = tuple[int, int, int, int]  # x, y, width, height
FaceFinder = Callable[[np.ndarray], "Box | None"]

PROMPT = "a face."
SCORE_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.2
# Smaller than the model's default, which is much slower on a CPU. The sizes tried are compared in
# the portrait-detector file under bench/results/; the smallest of them lost a distant face.
INPUT_SIZE = {"shortest_edge": 640, "longest_edge": 1066}
# A box that fills the picture is how the model says it saw no face in particular. A face that
# really does fill the picture needs no crop either, so nothing is lost by discarding it.
WHOLE_PICTURE_SHARE = 0.9
# Detections this close to the surest one count as equally sure; the largest of them wins.
NEAR_BEST_SHARE = 0.8

_FINDERS: dict[Path, FaceFinder | None] = {}
_LOCK = threading.Lock()


def pick_face(
    boxes: Sequence[Sequence[float]], scores: Sequence[float], width: int, height: int
) -> Box | None:
    """The face to crop around among `(x0, y0, x1, y1)` detections, or None."""
    kept: list[tuple[float, float, Box]] = []
    for box, score in zip(boxes, scores):
        x0, y0 = max(0, round(box[0])), max(0, round(box[1]))
        x1, y1 = min(width, round(box[2])), min(height, round(box[3]))
        area = (x1 - x0) * (y1 - y0)
        if x1 <= x0 or y1 <= y0 or area >= WHOLE_PICTURE_SHARE * width * height:
            continue
        kept.append((float(score), area, (x0, y0, x1 - x0, y1 - y0)))
    if not kept:
        return None
    best = max(score for score, _, _ in kept)
    return max((k for k in kept if k[0] >= NEAR_BEST_SHARE * best), key=lambda k: k[1])[2]


def find_model_dir(configured: str) -> Path | None:
    """The model folder named by `[vision] portrait_detector_path`, if it is on this machine.

    A relative path is looked for under the working directory and then the project root.
    """
    if not configured.strip():
        return None
    path = Path(configured).expanduser()
    roots = [path] if path.is_absolute() else [
        root / path for root in (Path.cwd(), Path(__file__).resolve().parents[2])
    ]
    return next((p.resolve() for p in roots if (p / "config.json").is_file()), None)


def _load_grounding_dino(model_dir: Path) -> FaceFinder:
    import torch
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = GroundingDinoForObjectDetection.from_pretrained(model_dir, local_files_only=True).eval()

    def find(bgr: np.ndarray) -> Box | None:
        height, width = bgr.shape[:2]
        inputs = processor(
            images=np.ascontiguousarray(bgr[:, :, ::-1]), text=PROMPT, size=INPUT_SIZE, return_tensors="pt"
        )
        with _LOCK, torch.inference_mode():  # imports run on worker threads
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=SCORE_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[(height, width)],
        )[0]
        return pick_face(result["boxes"].tolist(), result["scores"].tolist(), width, height)

    return find


def face_finder(configured: str) -> FaceFinder | None:
    """The detector for this model folder, loaded once. None, said once, when it cannot run."""
    if not configured.strip():
        return None
    key = Path(configured)
    with _LOCK:
        if key in _FINDERS:
            return _FINDERS[key]
        finder: FaceFinder | None = None
        model_dir = find_model_dir(configured)
        if model_dir is None:
            logger.warning(
                "No portrait face model at %s (scripts/setup_4090.sh portrait downloads it); "
                "using YuNet, which only finds people.",
                configured,
            )
        else:
            try:
                finder = _load_grounding_dino(model_dir)
            except Exception as exc:
                logger.warning(
                    "Portrait face model at %s could not be loaded (%s); using YuNet, which only finds people.",
                    model_dir,
                    exc,
                )
        _FINDERS[key] = finder
        return finder
