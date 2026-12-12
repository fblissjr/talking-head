"""Camera cues are decided once, on the server, from the probe catalog file.

The LLM's `[Live camera cues: ...]` text and the browser's pills come from the same decision,
so the pills can never show something the LLM was not told (or the reverse).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest

from talking_head.orchestrator.decisions_vision import (
    DEFAULT_TALKING_HEAD_PROBES,
    VisualDecisionEngine,
    load_probe_catalog,
)
from talking_head.orchestrator.probe_calibration import (
    MIN_PHOTOS_PER_SIDE,
    NEVER,
    calibrate,
    precision_cutoff,
)

AXES = ["present", "away", "neutral", "smiling", "wave", "nowave"]

CATALOG = {
    "choices": [
        {
            "name": "presence",
            "temperature": 0.035,
            "options": {"present": ["x present"], "away": ["x away"]},
            "cues": {
                "away": {
                    "label": "away",
                    "phrase": "caller stepped away from camera",
                    "min_confidence": 0.65,
                    "exclusive": True,
                }
            },
        },
        {
            "name": "affect",
            "temperature": 0.035,
            "options": {"neutral": ["x neutral"], "smiling": ["x smiling"]},
            "cues": {"smiling": {"label": "smiling", "phrase": "smiling", "min_confidence": 0.55}},
        },
    ],
    "binaries": [
        {
            "name": "waving",
            "positive_prompts": ["x wave"],
            "negative_prompts": ["x nowave"],
            "cue_phrase": "waving at the camera",
            "cue_label": "waving",
        }
    ],
    "scores": [],
}


class _AxisEmbedder:
    """Each prompt `x <axis>` embeds to that axis; frames are given as vectors directly."""

    backend_name = "axis"
    dimensions = len(AXES)
    prompt_name = "Retrieval-query"

    async def embed_texts(self, texts: list[str], *, prompt_name: str | None = None) -> np.ndarray:
        rows = np.zeros((len(texts), len(AXES)), dtype=np.float32)
        for i, t in enumerate(texts):
            rows[i, AXES.index(t.split()[-1])] = 1.0
        return rows

    async def embed_image(self, jpeg_b64: str, *, request_id: str | None = None) -> np.ndarray:
        # Test "photos" are text files naming their axes with weights, e.g. "wave:0.6 present:1".
        weights = dict(w.split(":") for w in base64.b64decode(jpeg_b64).decode().split())
        v = np.array([float(weights.get(a, 0.0)) for a in AXES], dtype=np.float32)
        return v / np.linalg.norm(v)

    async def embed_frames(self, frames_b64: list[str], *, request_id: str | None = None) -> np.ndarray:
        v = np.mean([await self.embed_image(f) for f in frames_b64], axis=0)
        return v / np.linalg.norm(v)

    async def abort_request(self, request_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _frame(*axes: str) -> np.ndarray:
    v = np.array([1.0 if a in axes else 0.0 for a in AXES], dtype=np.float32)
    return v / np.linalg.norm(v)


async def _engine(tmp_path: Path) -> VisualDecisionEngine:
    path = tmp_path / "probes.json"
    path.write_text(json.dumps(CATALOG))
    engine = VisualDecisionEngine(_AxisEmbedder(), catalog=load_probe_catalog(path), ema_alpha=1.0)
    await engine.ensure_ready()
    return engine


@pytest.mark.asyncio
async def test_pills_and_llm_text_come_from_one_decision(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    snap = engine.score_vector(_frame("present", "smiling", "wave"), mode="smart_kv").snapshot

    assert snap["visual_summary"] == "[Live camera cues: smiling, waving at the camera]"
    assert [c["phrase"] for c in snap["cues"]] == ["smiling", "waving at the camera"]
    assert snap["pills"] == ["waving", "smiling"]
    # X-Ray's "active" is the server's verdict, with the cut-off it used.
    assert snap["choices"]["affect"]["active"] is True
    assert snap["choices"]["affect"]["cutoff"] == 0.55
    assert snap["choices"]["presence"]["active"] is False
    assert snap["binaries"]["waving"]["active"] is True


@pytest.mark.asyncio
async def test_an_exclusive_cue_replaces_the_other_choice_cues(tmp_path: Path) -> None:
    engine = await _engine(tmp_path)
    snap = engine.score_vector(_frame("away", "smiling"), mode="smart_kv").snapshot

    assert snap["visual_summary"] == "[Live camera cues: caller stepped away from camera]"
    assert snap["pills"] == ["away"]
    assert snap["choices"]["affect"]["active"] is False


def test_a_cue_for_an_option_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    bad = json.loads(json.dumps(CATALOG))
    bad["choices"][1]["cues"]["grinning"] = {"label": "", "phrase": "grinning", "min_confidence": 0.5}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="grinning"):
        load_probe_catalog(path)


def test_shipped_cue_text_carries_no_scores() -> None:
    # A number in the LLM's cue text ("smiling (0.71)") reads as evidence; keep the words only.
    phrases = [cue.phrase for cp in DEFAULT_TALKING_HEAD_PROBES.choices for cue in cp.cues.values()]
    phrases += [bp.cue_phrase for bp in DEFAULT_TALKING_HEAD_PROBES.binaries]
    assert phrases
    assert not [p for p in phrases if any(ch.isdigit() or ch in "{}" for ch in p)]


def test_precision_cutoff_is_the_lowest_value_that_stays_precise() -> None:
    pos = [0.9, 0.8, 0.7, 0.6]
    neg = [0.75, 0.3, 0.2, 0.1]
    # 0.6 would fire on the 0.75 negative (4 of 5 right); 0.8 is the lowest all-right cut.
    assert precision_cutoff(pos, neg, 0.95) == (0.8, 1.0, 0.5)
    assert precision_cutoff(pos, neg, 0.8)[0] == 0.6  # type: ignore[index]
    assert precision_cutoff([0.5], [0.9], 0.95) is None


def _photo(folder: Path, name: str, weights: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.jpg").write_text(weights)


@pytest.mark.asyncio
async def test_calibration_moves_only_the_probes_with_photos(tmp_path: Path) -> None:
    catalog = tmp_path / "probes.json"
    catalog.write_text(json.dumps(CATALOG))
    photos = tmp_path / "photos"
    n = MIN_PHOTOS_PER_SIDE
    # Waving photos have a strong wave axis; most non-waving ones none, a few a weak one.
    for i in range(n):
        _photo(photos / "waving" / "yes", f"y{i}", f"present:1 wave:{1.0 + i / n}")
        _photo(photos / "waving" / "no", f"n{i}", "present:1 nowave:1" if i < n - 2 else "present:1 wave:0.3")
    out, report = await calibrate(_AxisEmbedder(), photos, catalog, precision=0.95)

    waving = out["binaries"][0]
    assert 0.5 < waving["on_threshold"] < NEVER
    gap = 0.68 - 0.45
    assert waving["off_threshold"] == pytest.approx(waving["on_threshold"] - gap, abs=1e-3)
    assert out["choices"] == CATALOG["choices"]  # no photos: untouched
    assert len(report) == 1 and report[0].startswith("waving:")


@pytest.mark.asyncio
async def test_too_few_photos_keeps_the_old_numbers(tmp_path: Path) -> None:
    catalog = tmp_path / "probes.json"
    catalog.write_text(json.dumps(CATALOG))
    photos = tmp_path / "photos"
    _photo(photos / "waving" / "yes", "y", "wave:1")
    _photo(photos / "waving" / "no", "n", "nowave:1")
    out, report = await calibrate(_AxisEmbedder(), photos, catalog)
    assert out["binaries"][0].get("on_threshold") is None  # CATALOG never set it
    assert "kept" in report[0]


@pytest.mark.asyncio
async def test_motion_probes_need_clips_and_score_them_with_motion(tmp_path: Path) -> None:
    data = json.loads(json.dumps(CATALOG))
    data["binaries"][0]["escalates_media"] = "video_burst"
    catalog = tmp_path / "probes.json"
    catalog.write_text(json.dumps(data))
    photos = tmp_path / "photos"
    n = MIN_PHOTOS_PER_SIDE

    # Stills only: a motion probe keeps its numbers and says why.
    for i in range(n):
        _photo(photos / "waving" / "yes", f"y{i}", "present:1 wave:1")
        _photo(photos / "waving" / "no", f"n{i}", "present:1 nowave:1")
    out, report = await calibrate(_AxisEmbedder(), photos, catalog)
    assert out["binaries"][0] == data["binaries"][0]
    assert "give clips" in report[0]

    # Clips: the wave is only in the earlier frame, so only the two-frame motion pass sees it.
    for i in range(n):
        _photo(photos / "waving" / "yes" / f"c{i}", "a", f"present:1 wave:{1.0 + i / n}")
        _photo(photos / "waving" / "yes" / f"c{i}", "b", "present:1")
        _photo(photos / "waving" / "no" / f"c{i}", "a", "present:1")
        _photo(photos / "waving" / "no" / f"c{i}", "b", "present:1")
    out, report = await calibrate(_AxisEmbedder(), photos, catalog)
    # Last frames alike on both sides: without the motion pass no cut-off would separate them.
    assert report[0].startswith("waving: ") and "->" in report[0]
    assert 0.5 < out["binaries"][0]["on_threshold"] < NEVER


def test_photos_are_prepared_like_browser_classifier_frames(tmp_path: Path) -> None:
    from PIL import Image

    from talking_head.orchestrator.probe_calibration import _frame_b64

    path = tmp_path / "big.png"
    Image.new("RGB", (1600, 900), (10, 20, 30)).save(path)
    with Image.open(io.BytesIO(base64.b64decode(_frame_b64(path, 384)))) as im:
        assert im.format == "JPEG"
        assert max(im.size) == 384
