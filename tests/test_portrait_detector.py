"""Which box a portrait is cropped around, and what happens when the model cannot run."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head import ingest, portrait_detector
from talking_head.config import AppConfig
from talking_head.orchestrator.app import create_orchestrator_app
from talking_head.orchestrator.routes import workshop as workshop_routes
from talking_head.orchestrator.turn_manager import TurnManager
from talking_head.portrait_detector import face_finder, find_model_dir, pick_face


@pytest.fixture(autouse=True)
def _forget_loaded_finders():
    portrait_detector._FINDERS.clear()
    yield
    portrait_detector._FINDERS.clear()


def test_a_box_that_fills_the_picture_means_no_face() -> None:
    assert pick_face([[0, 0, 200, 100]], [0.7], 200, 100) is None
    assert pick_face([[0, 0, 200, 100], [20, 10, 60, 50]], [0.7, 0.4], 200, 100) == (20, 10, 40, 40)


def test_the_largest_of_the_nearly_equally_sure_faces_wins() -> None:
    small_sure = [0, 0, 20, 20]
    large_nearly = [30, 30, 90, 90]
    huge_doubtful = [0, 0, 100, 100]
    got = pick_face([small_sure, large_nearly, huge_doubtful], [0.9, 0.8, 0.3], 200, 200)
    assert got == (30, 30, 60, 60)


def test_boxes_are_clipped_and_empty_ones_dropped() -> None:
    assert pick_face([[-10, -10, 40, 40]], [0.5], 100, 100) == (0, 0, 40, 40)
    assert pick_face([[120, 0, 130, 10]], [0.9], 100, 100) is None
    assert pick_face([], [], 100, 100) is None


def test_a_missing_model_is_reported_once_and_gives_no_finder(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="talking_head.portrait_detector"):
        assert face_finder(str(tmp_path / "nothing")) is None
        assert face_finder(str(tmp_path / "nothing")) is None
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_a_relative_model_folder_is_found_under_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "models" / "detector"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    assert find_model_dir("models/detector") == folder.resolve()
    assert find_model_dir("") is None


def test_mock_mode_loads_no_face_model() -> None:
    cfg = AppConfig().with_mock_mode()
    assert cfg.vision.portrait_detector_path == ""
    assert face_finder(cfg.vision.portrait_detector_path) is None


def _photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.png"
    cv2.imwrite(str(path), np.full((600, 900, 3), 128, np.uint8))
    return path


def test_the_detector_decides_the_crop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "detect_primary_face", lambda bgr: (10, 10, 50, 50))
    [cand] = ingest.extract_portrait_candidates(_photo(tmp_path), face_finder=lambda bgr: (700, 200, 80, 90))
    assert cand["crop_meta"]["face_box"] == [700, 200, 80, 90]


@pytest.mark.parametrize("fails", [False, True])
def test_yunet_is_used_when_the_detector_sees_nothing_or_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    def finder(bgr: np.ndarray):
        if fails:
            raise RuntimeError("boom")
        return None

    monkeypatch.setattr(ingest, "detect_primary_face", lambda bgr: (10, 10, 50, 50))
    [cand] = ingest.extract_portrait_candidates(_photo(tmp_path), face_finder=finder)
    assert cand["crop_meta"]["face_box"] == [10, 10, 50, 50]


@pytest.mark.parametrize("busy", [False, True])
def test_an_upload_during_a_reply_leaves_the_cpu_to_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, busy: bool
) -> None:
    asked: list[str] = []
    monkeypatch.setattr(workshop_routes, "face_finder", lambda path: asked.append(path))
    monkeypatch.setattr(TurnManager, "is_busy", property(lambda self: busy))
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    with TestClient(app) as client, client.websocket_connect("/ws/session") as ws:
        ws.receive_json()  # the session is registered once it has spoken
        res = client.post("/api/ingest/media?filename=photo.png", content=_photo(tmp_path).read_bytes())
    assert res.status_code == 200
    assert len(asked) == (0 if busy else 1)
