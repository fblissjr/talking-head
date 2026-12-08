"""Portrait cropping finds the face with YuNet, and says so when it cannot."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest

from talking_head import ingest


class _FakeYuNet:
    """Stands in for cv2.FaceDetectorYN: returns fixed rows in the coordinates it was sized for."""

    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.input_size: tuple[int, int] | None = None

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 (OpenCV's name)
        self.input_size = size

    def detect(self, image: np.ndarray) -> tuple[int, Any]:
        assert self.input_size == (image.shape[1], image.shape[0])
        return 1, (np.array(self.rows, dtype=np.float32) if self.rows else None)


def test_largest_face_is_returned_in_the_coordinates_of_the_full_picture(monkeypatch: Any) -> None:
    # A 1280 x 960 picture is searched at half size; boxes must come back doubled.
    fake = _FakeYuNet([[100, 50, 40, 50, 0.9], [300, 200, 100, 120, 0.8]])
    monkeypatch.setattr(ingest, "_get_face_detector", lambda: fake)
    frame = np.zeros((960, 1280, 3), dtype=np.uint8)
    assert ingest.detect_primary_face(frame) == (600, 400, 200, 240)
    assert fake.input_size == (640, 480)


def test_small_picture_is_searched_as_it_is_and_boxes_stay_inside_it(monkeypatch: Any) -> None:
    fake = _FakeYuNet([[-6, 380, 90, 60, 0.9]])
    monkeypatch.setattr(ingest, "_get_face_detector", lambda: fake)
    frame = np.zeros((400, 320, 3), dtype=np.uint8)
    assert ingest.detect_primary_face(frame) == (0, 380, 90, 20)
    assert fake.input_size == (320, 400)


def test_no_face_and_no_detector_both_mean_none(monkeypatch: Any) -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    monkeypatch.setattr(ingest, "_get_face_detector", lambda: _FakeYuNet([]))
    assert ingest.detect_primary_face(frame) is None
    monkeypatch.setattr(ingest, "_get_face_detector", lambda: None)
    assert ingest.detect_primary_face(frame) is None


def test_missing_model_is_reported_once_instead_of_silently(monkeypatch: Any, tmp_path: Any, caplog: Any) -> None:
    monkeypatch.setattr(ingest, "_FACE_DETECTOR", None)
    monkeypatch.setattr(ingest, "_FACE_DETECTOR_TRIED", False)
    monkeypatch.setattr(ingest, "find_yunet_model", lambda: None)
    with caplog.at_level(logging.WARNING, logger="talking_head.ingest"):
        assert ingest._get_face_detector() is None
        assert ingest._get_face_detector() is None
    warnings = [r for r in caplog.records if "Face detection is off" in r.getMessage()]
    assert len(warnings) == 1
    assert ingest.YUNET_FILENAME in warnings[0].getMessage()


def test_model_path_can_be_given_by_environment(monkeypatch: Any, tmp_path: Any) -> None:
    model = tmp_path / "anywhere.onnx"
    model.write_bytes(b"onnx")
    monkeypatch.setenv("TALKING_HEAD_YUNET_MODEL", str(model))
    assert ingest.find_yunet_model() == model


@pytest.mark.skipif(ingest.find_yunet_model() is None, reason="YuNet model not on this machine")
def test_real_model_loads(monkeypatch: Any) -> None:
    monkeypatch.setattr(ingest, "_FACE_DETECTOR", None)
    monkeypatch.setattr(ingest, "_FACE_DETECTOR_TRIED", False)
    assert ingest._get_face_detector() is not None
    assert ingest.detect_primary_face(np.zeros((480, 640, 3), dtype=np.uint8)) is None
