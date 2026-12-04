# Phase 4B: WebRTC Media Plane (`aiortc`) — Implemented

> **Status:** Implemented in `src/talking_head/transport/webrtc.py`, `src/talking_head/orchestrator/app.py` (`POST /api/webrtc/offer`, `DELETE /api/webrtc/{session_id}`), and `web/app.js`. Enable on your Mac orchestrator with `uv sync --extra webrtc` (falls back seamlessly to PTS-locked WebSockets if not installed).

This document explains the WebRTC (H.264 + Opus) media plane for open-speaker demos (no headphones) and minimal LAN bandwidth.

---

## 1. Why WebRTC Matters for Family / Open-Speaker Demos

The current WebSocket media plane (`web/app.js` + `web/pcm-worklet.js`) already gives millisecond-locked lip-sync via `audioCtx.currentTime` and instant `.stop()` barge-in, which works cleanly with headphones.

However, when demonstrating on room speakers **without headphones**, browsers exhibit a well-known Acoustic Echo Cancellation (AEC) quirk:
- Chrome and Safari reliably feed `<video>` / `<audio>` elements attached to a **WebRTC `MediaStream`** into their hardware/software AEC reference loop.
- Raw `Web Audio API` (`AudioBufferSourceNode -> audioCtx.destination`) is **not** reliably included in the browser's AEC reference path—so loud speaker output can leak back into the microphone and trigger false `vad_barge_in`.

Moving video + audio to WebRTC solves three things at once:
1. **Working browser AEC** on speakers without headphones.
2. **Hardware H.264 video encoding** (NVENC on the RTX 4090) instead of per-frame base64 JPEG (~6–10× lower LAN bitrate at 1080p 25 FPS).
3. **Single media hop** (`4090 -> Browser` directly) instead of bouncing video frames through the Mac orchestrator.

---

## 2. Target Split-Plane Topology

Keep the existing **Mac Orchestrator WebSocket (`/ws/session`)** as the **Control + X-Ray Telemetry Plane** (tiny JSON events: STT transcripts, `<think>` traces, clause pills, latency waterfall, live persona/prompt edits, barge-in signals), and move **only media** onto WebRTC:

```
Browser
  ├── WS  ws://<mac>:8765/ws/session          (X-Ray HUD, persona/prompt controls, barge-in)
  └── RTC PeerConnection <-> 4090:8766        (Upstream mic Opus -> VAD/STT; Downstream H.264 + Opus)
                               ▲
                               │  LAN Control WS (tiny PCM/text + abort only)
                               ▼
                         Mac Orchestrator (VAD + Smart Turn + STT + heylook LLM + mlx-audio TTS)
```

*(Simpler Phase 4B-1 variant: terminate WebRTC on the **Mac Orchestrator** via `aiortc` first so the browser still connects to a single origin `http://<mac>:8765` with zero CORS/ICE headaches on LAN, then optionally move the WebRTC endpoint directly onto the 4090.)*

---

## 3. Signaling Contract (Minimal HTTP SDP Exchange)

No external STUN/TURN server is required on a home LAN (host ICE candidates connect directly):

- **`POST /api/webrtc/offer`**
  - Request JSON: `{"sdp": "<browser offer SDP>", "type": "offer", "session_id": "<ws session id>"}`
  - Response JSON: `{"sdp": "<server answer SDP>", "type": "answer"}`
- **`DELETE /api/webrtc/{session_id}`**
  - Cleanly closes the `RTCPeerConnection` when the browser tab disconnects.

---

## 4. Server Media Tracks (`aiortc`)

Add an optional dependency extra in `pyproject.toml`:
```toml
webrtc = [
    "aiortc>=1.11.0",
    "av>=13.0.0",
]
```

Implement `src/talking_head/transport/webrtc.py` with two coupled tracks sharing one session-scoped **A/V Jitter Ring**:

1. **`AvatarAudioTrack(MediaStreamTrack)`** (`kind = "audio"`, 48 kHz mono `s16`, 20 ms Opus frames = 960 samples):
   - Pulls 20 ms slices from the session's active turn audio queue (resampling 24 kHz → 48 kHz once at enqueue time).
   - Emits 20 ms of silence whenever idle or immediately after `flush()` (barge-in).
   - Advances a shared monotonic audio clock (`clock_ms`) on every emitted 20 ms frame.
2. **`AvatarVideoTrack(MediaStreamTrack)`** (`kind = "video"`, 25 FPS, 90 kHz RTP clock, `yuv420p` `av.VideoFrame`):
   - Pulls `RenderedFrameEvent` RGB/BGR frames tagged with `pts_ms` from the session's video queue.
   - Holds the latest idle frame when `turn_id == "idle"`, and aligns speaking frames to `AvatarAudioTrack.clock_ms` so lip-sync stays locked even across bursty GPU chunks.
3. **Instant Barge-In Without Reconnecting:**
   - Calling `session_media.abort(turn_id)` clears both the audio and video queues synchronously inside `asyncio`—within **20 ms** (one Opus packet), speaker audio drops to silence and video returns to idle while keeping the `RTCPeerConnection` warm.
4. **Inbound Mic Track (Optional):**
   - `pc.on("track")` receives browser Opus mic audio decoded by `aiortc` → resamples 48 kHz → 16 kHz PCM16 → feeds directly into `TurnEndpointDetector.push_pcm16(...)`, replacing browser `AudioWorklet` WS uploads completely.

---

## 5. Browser Client Swap (`web/app.js`)

1. Replace `<img id="avatar-img">` with `<video id="avatar-video" autoplay playsinline></video>` (keeping `<img>` fallback when `transport = "ws"`).
2. Add user mic track via `getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })` onto `pc.addTrack(track, stream)`.
3. Attach remote `ontrack` stream directly to `avatarVideo.srcObject` (unmuted after first user gesture).
4. Keep `/ws/session` open for all X-Ray HUD events (`turn_start`, `stt_result`, `llm_thinking`, `llm_text`, `tts_clause`, `turn_complete`, `vad_turn_incomplete`, `set_config`).

---

## 6. RTX 4090 Hardware Encoding Note (Optional Phase 4B-2)

When running `aiortc` directly on the Ubuntu RTX 4090 box with PyAV compiled against NVENC (`h264_nvenc`):
- Configure `h264_nvenc` with `preset="p1"`, `tune="ull"` (ultra-low latency), `rc="cbr"`, `zerolatency=1`, `bf=0` (zero B-frames), and `g=25` (1-second GOP).
- Encoding a 1080p frame takes **<1.5 ms** on the 4090's dedicated NVENC silicon—zero impact on CUDA Tensor Core utilization for MuseTalk 1.5 or SoulX-FlashHead.
