# `talking-head` Master Architecture, Data Model & Parallel Track Plan

> **Hardware Baseline (Locked)**
> - **Mac Studio M2 Ultra (192 GB unified memory):** Runs [`heylookitsanllm`](https://github.com/fblissjr/heylookitsanllm) — `Qwen4-35B-A3B-MLX-8bit-e4bit` (~32 GB), `Parakeet-TDT-0.6B-v3` (~1.25 GB BF16), `Qwen3-TTS-1.7B` `Base` + `CustomVoice` (~4–6 GB), plus optional 2026 parallel sidecars (`LiquidAI/d1-Omni-2B-MLX-8bit` ~2.7 GB, `LiquidAI/LFM3-VL-2B-MLX-8bit`, `nemotron-3.5-asr-streaming-0.6b`). Active footprint: **~42 GB / 192 GB**.
> - **Ubuntu Linux + NVIDIA RTX 4090 (24 GiB VRAM, SM89):** Runs `talking-head` orchestrator + UI (`:8765`), `talking-head-renderer` (`127.0.0.1:8766`), local SQLite3 (WAL, `STRICT`) + SHA-256 blob store, WebRTC (`h264_nvenc` + 48 kHz Opus), Silero VAD v6.3 + Smart Turn v3.2, PyAV pre-renderer Audio DSP, MP4 Ingest worker, and DiT/Avatar R&D (`FlashHead Lite`, accelerated `FlashHead Pro`, `kyutai/AURA-1.3B`).

---

## 1. End-to-End System Topology & Data Flow

```text
Browser (Zero-Build ES Modules: Call | Workshop | X-Ray Lab)
  ├── AudioWorklet / WebRTC Mic + Webcam JPEG + WebRTC / WS-PTS Playback
  └── WS /ws/session + REST /api/*
         │
         ▼
Ubuntu Linux + RTX 4090 (24 GiB SM89) — talking-head
  ├── Orchestrator FastAPI (:8765)
  │     ├── TurnDetector: Silero VAD v6.3 + Smart Turn v3.2 + 2-Stage Soft-Duck + Gaze Pause Scaling
  │     ├── VisionObserver: DecisionsVisionObserver (RTX 4090 EmbeddingGemma 2 ~33 ms / 0.88 GiB,
  │     │     auto-failover to coreai-ane / SmartVisionObserver) + Patch-Aligned Sizing + [PASS] Watch
  │     ├── Pre-Renderer Audio DSP: PyAV atempo / Pitch / FX (before renderer!)
  │     ├── MP4 Ingest Worker: ffmpeg + pluggable voice isolator + face/pose picker
  │     ├── RequestAuthResolver: none (profile switcher) | trusted_proxy (Caddy forward_auth)
  │     └── SQLite3 WAL (STRICT, 14 tables + 2 FTS5) + data/blobs/ (SHA-256)
  ├── WebRTC Bridge: h264_nvenc + 48 kHz Opus
  └── Renderer Worker (127.0.0.1:8766) — AvatarBackend (FlashHead Lite / Pro / AURA / MuseTalk)
         │
         │ HTTPS / LAN (X-Request-ID: th-<turn_id>-{stt,llm,tts-c<idx>})
         ▼
Mac Studio M2 Ultra (192 GB) — heylookitsanllm (v2.0.347+)
  ├── POST /v1/audio/transcriptions (ANE Cohere / Parakeet-TDT-0.6B)
  ├── POST /v1/cache/warm (system-only prewarm on connect/switch + open_final_user_turn overlap during STT)
  ├── POST /v1/messages (Qwen4-35B-A3B, native system_media + prefix-scoped APC + per-image VisionFeatureCache + MTP)
  ├── POST /v1/audio/speech + /v1/audio/voices (Qwen3-TTS Base + CustomVoice, ~65–95 ms TTFA)
  └── Optional non-evicting CoreAI ANE /v1/embeddings failover & 2026 sidecars
```

### Hard LLM Constraint (Zero Constrained JSON)
Every `heylook` `/v1/messages` call (live turns, Workshop character drafting, memory summarization, proactive vision checks) uses **free-form text** (or lightly tagged sections like `<name>`, `<system_prompt>`, `<tts_instruct>` parsed leniently). Never send `response_format` — it degrades creative diversity *and* forces `heylook` to drop MLX MTP speculative drafting.

---

## 2. Four Locked Plugin Boundaries

| Boundary | Wave 1/2 Default (Core Product) | Parallel 2026 R&D Swaps |
|---|---|---|
| **`ConversationEngine`** | `CascadeEngine` (`heylook` STT → `Qwen4-35B` → `SpeechChunker` → `Qwen3-TTS`) | `FullDuplexEngine` (`kyutai/personaplex-rl-seamless` 8B Mimi audio-to-audio) |
| **`TurnDetector`** | `Silero VAD v6.3` + `Smart Turn v3.2` + **2-Stage Soft-Duck** + 4 Audio Env Presets + PTT | `nemotron-3.5-asr-streaming-0.6b` (Jun 2026 streaming STT + early semantic endpointing) |
| **`VisionObserver`** | `DecisionsVisionObserver` (`LocalCudaEmbeddingGemma2` on RTX 4090 `bfloat16`, `audio_config=None`, ~33 ms / `0.88 GiB`, automatic failover to non-evicting `coreai-ane` -> `SmartVisionObserver`) + 32 px/48 px patch-aligned stills & video-burst ring buffer | Linear probe / Platt calibration over `EmbeddingGemma 2`, `LiquidAI/d1-Omni-2B-MLX-8bit`, `LiquidAI/LFM3-VL-2B` |
| **`AvatarBackend`** | `FlashHead Lite` (2-chunk warmup, VRAM multi-pose `ref_img_latent_dict`) | `FlashHead Pro` (SM89: `SageAttention2++` + `INT8 ConvRot` + `LightVAE` / `lighttaew2_1` / `TAEHV` + `frame_num=13/17`), `kyutai/AURA-1.3B`, optional `MuseTalk 1.5` / `IMTalker` / `LiveTalk-1.3B` |

---

## 3. SQLite3 + Blob Storage Architecture

- **Ubuntu owns `data/talking_head.db`; Mac owns `heylook`'s DB.** Sync strictly over HTTP APIs, never via shared filesystem mounts.
- **SQLite PRAGMAs:** `journal_mode=WAL`, `synchronous=NORMAL`, `foreign_keys=ON`, `busy_timeout=10000`, `cache_size=-64000`, `mmap_size=268435456`, `journal_size_limit=67108864`, `temp_store=MEMORY`.
- **Concurrency:** Single serialized writer using explicit `BEGIN IMMEDIATE` + `PRAGMA query_only=ON` reader connection; clean shutdown executes `PRAGMA optimize;` followed by `PRAGMA wal_checkpoint(TRUNCATE);` after background tasks drain.
- **14 `STRICT` tables** with `CHECK(json_valid(...))` and enum `CHECK` constraints, optimistic `row_version` locking (`WHERE id = ? AND row_version = ? RETURNING *`), `DEFERRABLE INITIALLY DEFERRED` FK on `characters.active_version_id`, and external-content `FTS5` indexes (`turns_fts`, `memories_fts`):
  1. `profiles`
  2. `media_blobs` (content-addressed SHA-256 under `data/blobs/<aa>/<sha256>.<ext>`)
  3. `characters`
  4. `character_inputs` (immutable raw inputs for full regeneration)
  5. `character_versions` (immutable versioned snapshots with engine-agnostic primitives + typed JSON extensions)
  6. `character_poses`
  7. `character_memories` (profile-scoped, Dreaming-ready with `source_session_id`, `source_turn_id`, `superseded_by_id`)
  8. `dream_jobs`
  9. `ingest_jobs`
  10. `ingest_artifacts`
  11. `derived_caches`
  12. `sessions`
  13. `turns` (nullable `character_version_id` for multi-character banter attribution)
  14. `turn_metrics` (wide analytical table including `e2e_turn_ms`, `vision_attached`, correlated `heylook_*_req_id`)

---

## 4. Locked Wave 1 Cross-Repo Wire Contract (`talking-head` ↔ `heylook`)

- **Turn Correlation:** Every HTTP call sends `X-Request-ID`:
  - `POST /v1/audio/transcriptions` → `th-<turn_id>-stt`
  - `POST /v1/messages` → `th-<turn_id>-llm`
  - `POST /v1/audio/speech` → `th-<turn_id>-tts-c<clause_idx>`
- **STT:** Always upload **16 kHz mono PCM16 WAV** (including `ptt_audio`).
- **Named Voice Registry:**
  - `POST /v1/audio/voices` (`multipart/form-data`: `model`, `name` matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`, `file` WAV, optional `ref_text`, `overwrite=true`)
  - `DELETE /v1/audio/voices/{model}/{name}`
  - Discovered via `GET /v1/models` (`engine.audio.voices`).
- **Streaming TTS (`POST /v1/audio/speech`):** Supports `voice="<name>"`, `response_format="pcm"`, `stream=true`, optional capability-gated `instruct`, and optional bounded `language`, `temperature`, `top_p`, `repetition_penalty`, `streaming_interval`. `HTTPTTSClient` yields chunk 1 eagerly (`>=80 ms`) and steady chunks at `160 ms`.
- **Warmups & Prefill-Only Cache Warm (`heylook v2.0.347+`):**
  - `POST /v1/models/{id}/load?warm=true&warm_vision=true` explicitly awaited on startup/switch.
  - `POST /v1/cache/warm` (`X-Request-ID` + `DELETE /v1/requests/{id}` cancellation):
    - System-only warm (`messages: []`, `open_final_user_turn: false`) on session connect and character switch (pre-warms `[system + system_media]`, cutting Turn 1 TTFT from ~1 s to ~146 ms).
    - Open user-turn warm (`open_final_user_turn: true`, trailing user media block with no text) overlapped in parallel with ANE STT so live post-STT webcam turns land at ~215 ms TTFT with `vision_cached_images: 2/2`.
- **Avatar Self-Awareness & Vision Geometry (`engine.vision`):**
  - `GET /v1/models` advertises `capabilities: ["system_media"]` and `engine.vision` (`patch_align_px`, `min_pixels`, `native_grid_px`, `temporal_patch_size`, `supports_system_media`, `supports_video`).
  - `avatar_awareness_mode = "auto"` sends interleaved `system: [text, image, text]` when `supports_system_media` is true, else cached Mirror Pass text (`POST /api/characters/{id}/mirror` backed by SQLite `derived_caches`).
  - `performance.cache` surfaces `vision_cached_images` / `vision_total_images` into `TurnMetrics` and X-Ray HUD (`v-hit X/Y`).

---

## 5. Parallel Execution Roadmap

- **Wave 1 (Foundation & Contracts):**
  - `U1` (**Completed**): Unified console + rotating file logging (`logging_setup.py`), `th-<turn_id>-*` correlation, `audio_utils.py` deduplication, `BoundedIdSet`, `MockHeylookClient` fix, 2-chunk FlashHead warmup + `TORCHINDUCTOR_FX_GRAPH_CACHE=1`, eager 80 ms TTS flush, 16 kHz `ptt_audio` resample, headphone WS barge-in fix.
  - `U2` (**Completed**): SQLite3 WAL/`STRICT`/`FTS5` data layer + SHA-256 blob store + `character.toml` import/export, 4 plugin protocol interfaces, `RequestAuthResolver` (`none` / `trusted_proxy`), zero-build ES-module UI (`Call | Workshop | X-Ray Lab`).
  - `H1–H4` (`heylook` Mac): Unified audio/LLM debug logging, `audio_runtime.py` Day-1 MLX overlays, Named Voice Registry, warmups + TTS knobs, `db.py` WAL hardening.
- **Wave 2 (Parallel Product Tracks):**
  - `P1` (**Completed**): 2-stage Soft-Duck (`soft_duck` / `soft_duck_release` gain ramp) + Room Noise-Floor Calibration (`calibrate_room` + UI button) + PyAV pre-renderer Audio DSP (`audio_dsp.py`: speed `atempo`, pitch semitones `asetrate`/`aresample`/`atempo`, and `warm`/`radio`/`robot`/`phone`/`whisper` FX applied before rendering) + Workshop pitch/FX controls.
  - `P2` (**Completed**): Character Workshop + MP4 Ingest (`ingest.py`: in-process PyAV + OpenCV framing `head_shoulders`/`upper_body`/`full_frame` preserving untouched `full_frame` poses + clean 3.5–4.5 s voice clip picker + `POST /api/ingest/media` + `POST /api/characters/{id}/voice` + dual `CustomVoice`/`Base` routing & self-healing sync + free-form `heylook` Co-Creator + WAV Audition + `admin` vs `member` guardrails).
  - `P3` (**Completed — CPU + RTX 4090 NVENC Verified**): `VoiceDesign -> Base` voice locking (`synthesize_wav` + `POST /api/characters/{id}/voice-design` + UI `"Design & Lock Voice"`), 2-character alternating banter relay (`banter_turn` / `start_banter_turn` / auto host restore), Web Audio procedural Soundboard (`soundboard.js`), MediaRecorder highlight clip export (`recorder.js`), FTS5 SQLite telemetry search + summary, and zero-delay `h264_nvenc` WebRTC hardware video encoding (~3.2–4.4 ms/frame on RTX 4090, automatic `libx264` fallback).
  - `P4` (**Completed — CPU + RTX 4090 VRAM Bank Verified**): `SmartVisionObserver` (`vision_observer.py`: `off`, `show_and_tell` on-demand, `smart_kv` 32×32 perceptual frame-diff + 30 s heartbeat KV reuse, and `proactive` background scene watch with buffered `[PASS]` early-drop skipping TTS/renderer/history), battery-friendly iPhone Safari webcam gating, and FlashHead 24-slot LRU VRAM multi-pose latent bank (`ref_img_latent_dict`: ~4.0 ms incremental encode, `<0.2 ms` persona switch, ~4.0 GB VRAM).
  - `Polish` (**Completed**): Watermarked free-form **Memory Dreaming** (`dreamer.py` + `dream_jobs`, triggered via Workshop button or idle `auto_dream_on_close`), profile-scoped `get_character`/`search_memories`/`search_turns`/bundle exports, per-turn scoped `HTTPTTSClient.abort_active`, FIFO renderer `configure`, FlashHead default-pose restore, `parakeet` STT ranking preference, `scripts/setup_vad.sh`, and frontend PTT/recorder/mute/proactive-overlay polish.
- **Wave 2/3 R&D Tracks:**
  - `R1`: FlashHead Pro SM89 (`SageAttention2++`, INT8 ConvRot, `LightVAE` / `lighttaew2_1` / `TAEHV`, `frame_num=13/17`) + `kyutai/AURA-1.3B`.
  - `R2`: `LiquidAI/d1-Omni-2B-MLX-8bit`, `nemotron-3.5-asr-streaming-0.6b`, `kyutai/personaplex-rl-seamless` + `LiquidAI/LFM3-VL-2B`.

---

## 6. Homelab SSO Deployment (Caddy + Authelia)

`talking-head` separates local zero-auth convenience (`[auth].mode = "none"`, profile pill in top bar) from LAN/WAN reverse-proxy SSO (`[auth].mode = "trusted_proxy"`, enforced fail-closed across all HTTP routes and the `/ws/session` handshake by `RequestAuthResolver` in `src/talking_head/auth.py`):

- **Recommended Stack: `Authelia` (`v4.39+`, WebAuthn passkeys via signed APT repo + `unattended-upgrades`) behind `Caddy` (`v2.11.9+`)**
  - Single-binary identity provider on the proxy host (`auth.<your-domain>`) with passkeys for family members, Caddy `forward_auth`, and zero application-side login code in `talking-head`.
  - **Fail-closed `talking-head` contract (`trusted_proxy` mode):**
    1. Startup refuses an empty `auth.trusted_proxy_ips` list or empty shared secret (`auth.proxy_secret`, `auth.proxy_secret_file`, `TALKING_HEAD_PROXY_SECRET`, or `TALKING_HEAD_PROXY_SECRET_FILE`).
    2. Every HTTP request and `/ws/session` upgrade must come from an allowed proxy IP, pass constant-time verification on `X-Proxy-Secret`, and carry a non-empty `Remote-User` header (else `401` / WS `4401`, with no fallback to default admin).
    3. `Remote-User`, `Remote-Email`, `Remote-Name`, and `Remote-Groups` map automatically to SQLite caller profiles (`role="admin"` when `admin_group` matches).
    4. Browser clients (`web/js/api.js`, `web/js/ws.js`) detect `401`, WS `4401`, or login redirects on session expiry and trigger a debounced page reload back into Authelia.
  - **Required Caddy proxy hardening:**
    1. Run `Caddy v2.11.9+` inside the wildcard site `handle` block, strip any client-supplied `Remote-*` and `X-Proxy-Secret` headers before `forward_auth`, inject the configured `X-Proxy-Secret` header upstream, and blank/strip the Authelia session cookie before proxying to apps.
    2. Gate `talking-head` behind Authelia first; leave `heylook` on the existing LAN device allowlist + its own `x-api-key` auth.
    3. **WebRTC media plane:** WebRTC UDP media (`32768–60999`, DTLS-SRTP encrypted) travels peer-to-peer between the client browser and the `talking-head` GPU host rather than through Caddy; if UDP is blocked on a subnet, the UI automatically falls back to `/ws/session` over HTTPS.
