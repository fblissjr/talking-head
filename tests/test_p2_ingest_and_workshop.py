"""Tests for Wave 2 Track P2: PyAV/OpenCV MP4 ingest, non-destructive framing, voice cloning, Co-Creator, Audition, and RBAC."""

from __future__ import annotations

import base64
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, AuthConfig
from talking_head.ingest import (
    MAX_UPLOAD_BYTES,
    crop_portrait_non_destructive,
    extract_audio_pcm16,
    extract_portrait_candidates,
    parse_cocreator_tags,
    pick_clean_voice_clip,
)
from talking_head.orchestrator.app import create_orchestrator_app


def _make_synthetic_mp4(dest: Path, *, duration_s: float = 2.0) -> Path:
    """Create a small valid MP4 with video + AAC audio via PyAV (0 GPU)."""
    fps = 15
    sr = 24000
    with av.open(str(dest), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = 320
        vstream.height = 240
        vstream.pix_fmt = "yuv420p"

        astream = container.add_stream("aac", rate=sr)
        astream.layout = "mono"

        total_frames = int(round(duration_s * fps))
        for i in range(total_frames):
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            img[:, :, 0] = 40
            img[50:190, 90:230, 1] = 160 + (i * 3) % 80
            img[80:160, 120:200, 2] = 200
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        frame_samples = 1024
        total_samples = int(round(duration_s * sr))
        t = np.arange(total_samples, dtype=np.float64) / float(sr)
        tone = (np.sin(2.0 * np.pi * 240.0 * t) * 9000.0).astype("<i2")
        pts = 0
        for off in range(0, len(tone), frame_samples):
            chunk = tone[off : off + frame_samples]
            if len(chunk) < frame_samples:
                chunk = np.pad(chunk, (0, frame_samples - len(chunk)))
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            af.sample_rate = sr
            af.pts = pts
            af.time_base = Fraction(1, sr)
            pts += len(chunk)
            for pkt in astream.encode(af):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    return dest


def test_ingest_helpers_extract_crop_clean_clip_and_parse_tags(tmp_path: Path) -> None:
    mp4 = _make_synthetic_mp4(tmp_path / "sample.mp4", duration_s=5.0)

    cands_hs = extract_portrait_candidates(mp4, framing="head_shoulders", max_candidates=3)
    assert len(cands_hs) >= 2
    assert cands_hs[0]["crop_meta"]["framing"] == "head_shoulders"
    assert len(cands_hs[0]["cropped_jpeg"]) > 500
    assert len(cands_hs[0]["full_jpeg"]) > 500

    # Non-destructive upper_body & full_frame modes keep broader bounds
    dummy_bgr = np.full((720, 1280, 3), 120, dtype=np.uint8)
    _, meta_hs = crop_portrait_non_destructive(dummy_bgr, framing="head_shoulders", face_box=(540, 140, 180, 180))
    _, meta_ub = crop_portrait_non_destructive(dummy_bgr, framing="upper_body", face_box=(540, 140, 180, 180))
    _, meta_ff = crop_portrait_non_destructive(dummy_bgr, framing="full_frame", face_box=(540, 140, 180, 180))
    assert meta_ub["crop_box"][3] > meta_hs["crop_box"][3]
    assert meta_ff["crop_box"] == [0, 0, 1280, 720]

    pcm24 = extract_audio_pcm16(mp4, target_sr=24000)
    assert len(pcm24) > 24000 * 2 * 3
    clip, clip_meta = pick_clean_voice_clip(pcm24, sample_rate=24000)
    assert 4.5 <= clip_meta["duration_s"] <= 5.2
    assert len(clip) >= 24000 * 2 * 4

    tags = parse_cocreator_tags(
        "<name>Captain Nova</name>\n<tagline>Cosmic buddy</tagline>\n"
        "<badge>NOVA · LIVE</badge>\n<greeting>Ahoy!</greeting>\n"
        "<tts_instruct>Warm cheerful tone.</tts_instruct>\n"
        "<system_prompt>Speak briefly and playfully.</system_prompt>"
    )
    assert tags["name"] == "Captain Nova"
    assert tags["badge"] == "NOVA · LIVE"
    assert tags["tts_instruct"] == "Warm cheerful tone."
    assert tags["system_prompt"] == "Speak briefly and playfully."


def test_p2_ingest_voice_draft_audition_and_full_frame_pose(tmp_path: Path) -> None:
    mp4 = _make_synthetic_mp4(tmp_path / "clip.mp4", duration_s=2.0)
    app = create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )

    with TestClient(app) as client:
        # 1. Stream MP4 upload -> portraits (cropped + full_frame) + clean WAV + STT transcript
        ing = client.post(
            "/api/ingest/media?filename=clip.mp4&framing=upper_body&transcribe=true",
            content=mp4.read_bytes(),
        )
        assert ing.status_code == 200
        body = ing.json()
        assert body["framing"] == "upper_body"
        assert len(body["portraits"]) >= 1
        p0 = body["portraits"][0]
        assert client.get(p0["portrait_url"]).status_code == 200
        assert client.get(p0["full_frame_url"]).status_code == 200
        assert body["voice_clip"] is not None
        assert client.get(body["voice_clip"]["voice_url"]).status_code == 200

        # 2. Create character storing BOTH default crop and preserved full_frame pose
        created = client.post(
            "/api/characters",
            json={
                "name": "Ember",
                "tagline": "Test creator",
                "system_prompt": "Keep it short.",
                "primary_portrait_sha256": p0["portrait_sha256"],
                "full_frame_sha256": p0["full_frame_sha256"],
                "portrait_crop": p0["crop_meta"],
            },
        )
        assert created.status_code == 200
        ember = created.json()
        pose_keys = {pose["pose_key"] for pose in ember["poses"]}
        assert "default" in pose_keys and "full_frame" in pose_keys

        # 3. Clone voice route updates voice_mode="cloned_voice" and persists voice_ref_sha256
        v_res = client.post(
            f"/api/characters/{ember['id']}/voice",
            json={
                "row_version": ember["row_version"],
                "voice_name": "ember_test_v1",
                "voice_ref_sha256": body["voice_clip"]["voice_ref_sha256"],
                "ref_text": body["voice_clip"]["transcript"],
            },
        )
        assert v_res.status_code == 200
        updated = v_res.json()
        assert updated["active_version"]["voice_mode"] == "cloned_voice"
        assert updated["active_version"]["voice_id"] == "ember_test_v1"
        assert updated["active_version"]["voice_ref_sha256"] == body["voice_clip"]["voice_ref_sha256"]

        # 4. Free-form Workshop draft (no response_format)
        draft = client.post(
            "/api/workshop/draft",
            json={"idea": "Friendly space mechanic", "transcript": "Engines are warm."},
        )
        assert draft.status_code == 200
        assert "system_prompt" in draft.json()["draft"]

        # 5. Audition WAV endpoint (with PyAV DSP)
        aud = client.post(
            f"/api/characters/{ember['id']}/audition",
            json={"text": "Hello from workshop!", "speech_speed": 1.15, "voice_fx_preset": "warm"},
        )
        assert aud.status_code == 200
        assert aud.headers["content-type"].startswith("audio/wav")
        assert aud.content[:4] == b"RIFF" and aud.content[8:12] == b"WAVE"


def test_p2_ingest_rejects_oversized_body(tmp_path: Path, monkeypatch) -> None:
    import talking_head.orchestrator.app as app_mod

    from talking_head.orchestrator.routes import workshop as workshop_routes

    monkeypatch.setattr(workshop_routes, "MAX_UPLOAD_BYTES", 1024)
    app = app_mod.create_orchestrator_app(
        AppConfig().with_mock_mode(), in_process_renderer=True, data_dir=tmp_path / "data"
    )
    with TestClient(app) as client:
        r = client.post("/api/ingest/media?filename=too_big.mp4", content=b"x" * 2048)
        assert r.status_code == 413


def test_p2_trusted_proxy_role_guardrails_protect_builtins(tmp_path: Path) -> None:
    cfg = AppConfig(
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="caddy-secret-123",
            admin_group="admins",
        )
    ).with_mock_mode()
    app = create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")

    member_h = {
        "X-Proxy-Secret": "caddy-secret-123",
        "Remote-User": "kid-1",
        "Remote-Name": "Kid",
        "Remote-Groups": "family",
    }
    admin_h = {
        "X-Proxy-Secret": "caddy-secret-123",
        "Remote-User": "dad-1",
        "Remote-Name": "Dad",
        "Remote-Groups": "family, admins",
    }

    with TestClient(app) as client:
        chars = client.get("/api/characters", headers=member_h).json()["characters"]
        builtin = next(c for c in chars if c["is_builtin"])

        # Member CANNOT overwrite or archive built-ins, and CANNOT call /api/tune
        assert (
            client.patch(
                f"/api/characters/{builtin['id']}",
                headers=member_h,
                json={"row_version": builtin["row_version"], "tagline": "Hijacked"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/characters/{builtin['id']}?row_version={builtin['row_version']}",
                headers=member_h,
            ).status_code
            == 403
        )
        assert client.post("/api/tune", headers=member_h, json={"dry_run": True}).status_code == 403

        # Member CAN freely create and edit their own custom character
        own = client.post(
            "/api/characters",
            headers=member_h,
            json={"name": "KidBot", "system_prompt": "Hi!"},
        )
        assert own.status_code == 200
        own_char = own.json()
        assert (
            client.patch(
                f"/api/characters/{own_char['id']}",
                headers=member_h,
                json={"row_version": own_char["row_version"], "tagline": "My bot"},
            ).status_code
            == 200
        )

        # Admin CAN update built-ins
        assert (
            client.patch(
                f"/api/characters/{builtin['id']}",
                headers=admin_h,
                json={"row_version": builtin["row_version"], "tagline": "Admin updated"},
            ).status_code
            == 200
        )


def test_pick_clean_voice_clip_selects_pause_aligned_8_to_10s_window() -> None:
    sr = 24000
    # (a) A 7.5 s voiced clip is preserved whole (under the 10 s cap, no truncation to 4 s)
    t_short = np.arange(int(7.5 * sr), dtype=np.float32) / sr
    tone_short = (0.35 * np.sin(2.0 * np.pi * 210.0 * t_short) * 32767.0).astype("<i2").tobytes()
    kept, kept_meta = pick_clean_voice_clip(tone_short, sample_rate=sr)
    assert len(kept) == len(tone_short)
    assert kept_meta["duration_s"] == 7.5

    # (b) A 16 s signal with speech bursts separated by 0.6 s silence valleys:
    # burst segments [2.0..5.2], [5.8..9.4], [10.0..13.5] with valleys around ~5.5 s, ~9.7 s, ~13.8 s
    n_total = int(16.0 * sr)
    sig = np.zeros(n_total, dtype=np.float32)

    def _fill_burst(start_s: float, end_s: float, freq: float = 190.0) -> None:
        lo = int(start_s * sr)
        hi = int(end_s * sr)
        tt = np.arange(hi - lo, dtype=np.float32) / sr
        sig[lo:hi] = 0.4 * np.sin(2.0 * np.pi * freq * tt)

    _fill_burst(1.2, 4.4, 180.0)
    _fill_burst(5.0, 9.2, 210.0)
    _fill_burst(9.8, 14.0, 230.0)

    pcm16 = (sig * 32767.0).astype("<i2").tobytes()
    chosen, meta = pick_clean_voice_clip(pcm16, sample_rate=sr)
    assert 6.0 <= meta["duration_s"] <= 10.0
    assert abs((len(chosen) / (2.0 * sr)) - meta["duration_s"]) <= 0.01
    # Check boundary RMS (first/last 50 ms) is quiet/valley-aligned relative to active speech (~0.28)
    chosen_arr = np.frombuffer(chosen, dtype="<i2").astype(np.float32) / 32768.0
    edge = int(0.05 * sr)
    start_rms = float(np.sqrt(np.mean(chosen_arr[:edge] ** 2)))
    end_rms = float(np.sqrt(np.mean(chosen_arr[-edge:] ** 2)))
    assert start_rms < 0.08
    assert end_rms < 0.08
