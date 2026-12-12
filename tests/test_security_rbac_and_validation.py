"""Security RBAC, per-profile isolation, validation, CSP, and streaming blob tests."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from talking_head.config import AppConfig, AuthConfig
from talking_head.db import BlobStore, Database
from talking_head.orchestrator.app import create_orchestrator_app


def _make_jpeg_data_url() -> str:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")


def _make_minimal_wav_b64() -> str:
    from talking_head.audio_utils import pcm16_to_wav_bytes

    wav = pcm16_to_wav_bytes(np.zeros(400, dtype="<i2").tobytes(), sample_rate=16000)
    return base64.b64encode(wav).decode("ascii")


def _trusted_app(tmp_path: Path):
    from talking_head.config import StorageConfig

    cfg = AppConfig(
        storage=StorageConfig(save_conversations=True),
        auth=AuthConfig(
            mode="trusted_proxy",
            trusted_proxy_ips=["testclient"],
            proxy_secret="caddy-secret-sec",
            admin_group="admins",
        ),
    ).with_mock_mode()
    return create_orchestrator_app(cfg, in_process_renderer=True, data_dir=tmp_path / "data")


def _headers(user: str, *, admin: bool = False) -> dict[str, str]:
    h = {
        "X-Proxy-Secret": "caddy-secret-sec",
        "Remote-User": user,
        "Remote-Name": user.title(),
    }
    if admin:
        h["Remote-Groups"] = "admins,family"
    else:
        h["Remote-Groups"] = "family"
    return h


def test_trusted_proxy_profile_isolation_memories_turns_webrtc_and_models(tmp_path: Path) -> None:
    app = _trusted_app(tmp_path)
    alice_h = _headers("alice", admin=False)
    bob_h = _headers("bob", admin=False)
    admin_h = _headers("parent", admin=True)

    with TestClient(app) as client:
        # Touch /api/me for each user so profiles are provisioned
        alice_prof = client.get("/api/me", headers=alice_h).json()["profile"]
        bob_prof = client.get("/api/me", headers=bob_h).json()["profile"]
        assert alice_prof["id"] != bob_prof["id"]

        # Non-admin cannot create profiles or export bundles
        assert client.post("/api/profiles", headers=alice_h, json={"display_name": "Evil", "role": "admin"}).status_code == 403
        assert client.get("/api/characters/teacher/export.zip", headers=alice_h).status_code == 403

        # Admin zip export succeeds cleanly in trusted_proxy mode without exposing server paths
        exp = client.get("/api/characters/teacher/export.zip", headers=admin_h)
        assert exp.status_code == 200
        assert exp.content[:2] == b"PK"

        # Alice creates a memory even while trying to spoof bob's profile_id -> scoped to alice
        m_resp = client.post(
            "/api/characters/teacher/memories",
            headers=alice_h,
            json={"fact_text": "Alice secret allergy", "profile_id": bob_prof["id"]},
        )
        assert m_resp.status_code == 200
        mem = m_resp.json()
        assert mem["profile_id"] == alice_prof["id"]

        # Bob reads memories (trying ?profile_id=alice) -> only sees bob's (empty), never Alice's
        bob_list = client.get(
            f"/api/characters/teacher/memories?profile_id={alice_prof['id']}",
            headers=bob_h,
        )
        assert bob_list.status_code == 200
        assert bob_list.json()["memories"] == []

        # Bob cannot patch Alice's memory (403); Alice or admin can
        patch_bob = client.patch(
            f"/api/memories/{mem['id']}",
            headers=bob_h,
            json={"row_version": mem["row_version"], "fact_text": "tampered"},
        )
        assert patch_bob.status_code == 403
        assert (
            client.patch(
                f"/api/memories/{mem['id']}",
                headers=alice_h,
                json={"row_version": mem["row_version"], "fact_text": "Alice updated"},
            ).status_code
            == 200
        )

        # Alice & Bob run WS sessions -> telemetry turns are scoped per profile for non-admins
        with client.websocket_connect("/ws/session", headers=alice_h) as ws_a:
            ready_a = ws_a.receive_json()
            alice_sid = ready_a["session_id"]
            ws_a.send_json({"type": "text_turn", "text": "Alice private xylophone secret"})
            while ws_a.receive_json()["type"] != "turn_complete":
                pass

            # Bob cannot hijack or close Alice's WebRTC session
            offer_r = client.post(
                "/api/webrtc/offer",
                headers=bob_h,
                json={"session_id": alice_sid, "sdp": "v=0", "type": "offer"},
            )
            assert offer_r.status_code == 403
            assert client.delete(f"/api/webrtc/{alice_sid}", headers=bob_h).status_code == 403

            # Non-admin WS set_config model/tts_model switch is refused
            ws_a.send_json({"type": "set_config", "model": "Other-30B"})
            err_ev = ws_a.receive_json()
            while err_ev["type"] != "error":
                err_ev = ws_a.receive_json()
            assert "admin role" in err_ev["message"]

        with client.websocket_connect("/ws/session", headers=bob_h) as ws_b:
            ws_b.receive_json()
            ws_b.send_json({"type": "text_turn", "text": "Bob mango turn"})
            while ws_b.receive_json()["type"] != "turn_complete":
                pass

        bob_turns = client.get("/api/telemetry/turns", headers=bob_h).json()["turns"]
        assert len(bob_turns) == 1
        assert "Bob mango" in bob_turns[0]["user_text"]
        assert client.get("/api/telemetry/turns?q=xylophone", headers=bob_h).json()["turns"] == []

        admin_turns = client.get("/api/telemetry/turns", headers=admin_h).json()["turns"]
        assert len(admin_turns) >= 2


def test_voice_ownership_scoping_base64_validation_csp_and_put_file(tmp_path: Path) -> None:
    app = _trusted_app(tmp_path)
    alice_h = _headers("alice", admin=False)
    bob_h = _headers("bob", admin=False)
    admin_h = _headers("parent", admin=True)

    with TestClient(app) as client:
        # CSP header present on root and API responses
        home = client.get("/", headers=alice_h)
        assert home.status_code == 200
        assert "Content-Security-Policy" in home.headers
        assert "object-src 'none'" in home.headers["Content-Security-Policy"]

        # Reject invalid base64, non-image magic bytes, and oversized portrait_b64
        r_bad_b64 = client.post(
            "/api/characters",
            headers=alice_h,
            json={"name": "BadImg", "system_prompt": "hi", "portrait_b64": "!!!notbase64!!!"},
        )
        assert r_bad_b64.status_code == 400

        r_fake_img = client.post(
            "/api/characters",
            headers=alice_h,
            json={
                "name": "FakeImg",
                "system_prompt": "hi",
                "portrait_b64": "data:image/png;base64," + base64.b64encode(b"<html>nope</html>").decode("ascii"),
            },
        )
        assert r_fake_img.status_code == 400

        r_big_img = client.post(
            "/api/characters",
            headers=alice_h,
            json={
                "name": "BigImg",
                "system_prompt": "hi",
                "portrait_b64": "A" * (17 * 1024 * 1024),
            },
        )
        assert r_big_img.status_code == 413

        # Create two custom characters; verify wav_b64 validation + character-scoped voice name
        c1 = client.post(
            "/api/characters",
            headers=alice_h,
            json={"name": "Alice Bot", "system_prompt": "hi", "portrait_b64": _make_jpeg_data_url()},
        ).json()
        c2 = client.post(
            "/api/characters",
            headers=bob_h,
            json={"name": "Bob Bot", "system_prompt": "hi"},
        ).json()

        bad_wav = client.post(
            f"/api/characters/{c1['id']}/voice",
            headers=alice_h,
            json={
                "row_version": c1["row_version"],
                "voice_name": "shared_voice",
                "wav_b64": base64.b64encode(b"not a wav").decode("ascii"),
                "register_on_heylook": False,
            },
        )
        assert bad_wav.status_code == 400

        # Non-admin custom voice gets prefixed by character slug + id; admin collides cleanly (409)
        ok_v1 = client.post(
            f"/api/characters/{c1['id']}/voice",
            headers=alice_h,
            json={
                "row_version": c1["row_version"],
                "voice_name": "ryan",
                "wav_b64": _make_minimal_wav_b64(),
                "register_on_heylook": False,
            },
        )
        assert ok_v1.status_code == 200
        scoped_name = ok_v1.json()["active_version"]["voice_id"]
        assert scoped_name.startswith(f"{c1['slug']}_{c1['id'][:6]}_")

        # Admin explicitly attempting to claim c1's exact voice_id onto c2 is rejected (409)
        conflict_v2 = client.post(
            f"/api/characters/{c2['id']}/voice",
            headers=admin_h,
            json={
                "row_version": c2["row_version"],
                "voice_name": scoped_name,
                "wav_b64": _make_minimal_wav_b64(),
                "register_on_heylook": False,
            },
        )
        assert conflict_v2.status_code == 409

    # BlobStore.put_file matches put_bytes SHA-256 identically
    db = Database(tmp_path / "blobtest.db")
    db.migrate()
    blobs = BlobStore(tmp_path / "blobs", db)
    payload = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x01\x02\x03\x04" * 512)
    src = tmp_path / "upload.wav"
    src.write_bytes(payload)
    sha_file = blobs.put_file(src, kind="audio_raw", mime_type="audio/wav", ext="wav", chunk_bytes=128)
    sha_mem = blobs.put_bytes(payload, kind="audio_raw", mime_type="audio/wav", ext="wav")
    assert sha_file == sha_mem
    assert blobs.read_bytes(sha_file) == payload
    db.close()


def test_trusted_proxy_fail_closed_http_401_ws_4401_and_ipv4_mapped_ipv6(tmp_path: Path) -> None:
    """Missing/bad proxy secret, missing identity header, or untrusted IP must fail closed."""
    from types import SimpleNamespace
    from starlette.websockets import WebSocketDisconnect

    from talking_head.auth import AuthError, RequestAuthResolver
    from talking_head.db import Database, BlobStore, Repository

    app = _trusted_app(tmp_path)
    with TestClient(app) as client:
        # 1. Missing X-Proxy-Secret -> HTTP 401
        r_no_sec = client.get("/api/characters", headers={"Remote-User": "alice"})
        assert r_no_sec.status_code == 401

        # 2. Wrong X-Proxy-Secret -> HTTP 401
        r_bad_sec = client.get(
            "/api/characters",
            headers={"Remote-User": "alice", "X-Proxy-Secret": "wrong-secret"},
        )
        assert r_bad_sec.status_code == 401

        # 3. Missing Remote-User -> HTTP 401
        r_no_user = client.get("/api/characters", headers={"X-Proxy-Secret": "caddy-secret-sec"})
        assert r_no_user.status_code == 401

        # 4. WebSocket without secret or without Remote-User -> closed with 4401
        with pytest.raises(WebSocketDisconnect) as exc_sec:
            with client.websocket_connect("/ws/session", headers={"Remote-User": "alice"}):
                pass
        assert exc_sec.value.code == 4401

        with pytest.raises(WebSocketDisconnect) as exc_user:
            with client.websocket_connect("/ws/session", headers={"X-Proxy-Secret": "caddy-secret-sec"}):
                pass
        assert exc_user.value.code == 4401

    # 5. Untrusted client IP rejected; IPv4-mapped IPv6 (::ffff:127.0.0.1) matches 127.0.0.1/32
    db = Database(tmp_path / "auth_ip.db")
    db.migrate()
    try:
        repo = Repository(db, BlobStore(tmp_path / "auth_blobs", db))
        resolver = RequestAuthResolver(
            AuthConfig(
                mode="trusted_proxy",
                trusted_proxy_ips=["127.0.0.1/32"],
                proxy_secret="sec-ip",
            ),
            repo,
        )
        mapped_conn = SimpleNamespace(
            client=SimpleNamespace(host="::ffff:127.0.0.1"),
            headers={"X-Proxy-Secret": "sec-ip", "Remote-User": "alice"},
        )
        prof = resolver.resolve_profile(mapped_conn)  # type: ignore[arg-type]
        assert prof["external_sub"] == "alice"

        untrusted_conn = SimpleNamespace(
            client=SimpleNamespace(host="10.99.0.42"),
            headers={"X-Proxy-Secret": "sec-ip", "Remote-User": "alice"},
        )
        with pytest.raises(AuthError, match="Untrusted proxy source IP"):
            resolver.resolve_profile(untrusted_conn)  # type: ignore[arg-type]
    finally:
        db.close()


def test_guided_creator_session_cross_profile_isolation_returns_403(tmp_path: Path) -> None:
    """Member B must receive 403 on Member A's guided creator session across answer/back/synthesize."""
    app = _trusted_app(tmp_path)
    alice_h = _headers("alice")
    bob_h = _headers("bob")

    with TestClient(app) as client:
        start = client.post(
            "/api/workshop/guided/start",
            headers=alice_h,
            json={"idea": "An enthusiastic submarine botanist"},
        )
        assert start.status_code == 200
        sid = start.json()["session_id"]

        for endpoint, payload in (
            (f"/api/workshop/guided/{sid}/answer", {"answer": "Co-Conspirator", "option_index": 0}),
            (f"/api/workshop/guided/{sid}/back", {}),
            ("/api/workshop/guided/synthesize", {"session_id": sid}),
        ):
            r_bob = client.post(endpoint, headers=bob_h, json=payload)
            assert r_bob.status_code == 403, f"expected 403 on {endpoint}, got {r_bob.status_code}"
