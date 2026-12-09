# Next Steps & Bring-Up Checklist

This document tracks **what works end-to-end today** vs. **what still needs to be implemented** to move from zero-GPU `--mock` mode to a full real-time **Mac (`heylookitsanllm` MLX) + RTX 4090 (MuseTalk 1.5 / SoulX-FlashHead Lite)** rig.

---

## Honest Current Status

| Component | File(s) | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Orchestrator + Modular ES-Module UI** | `src/talking_head/orchestrator/app.py`, `web/js/*.js` | **Working (Wave 1 U2)** | Zero-build ES-module UI (**Call**, **Workshop**, **X-Ray Lab**), full-duplex WS, PTS-locked A/V playback clock, audio env presets (`speakers`, `headphones`, `noisy`, `ptt` + Hold-to-Talk), headphone WS barge-in, live latency waterfall, SQLite Turn History, and `Export Trace`. |
| **SQLite3 Data Layer, Auth & Interfaces** | `src/talking_head/db/`, `interfaces.py`, `auth.py` | **Working (Wave 1 U2)** | 14 `STRICT` WAL tables + `FTS5` (`turns_fts`, `memories_fts`), `BEGIN IMMEDIATE` writer + `query_only=ON` reader, SHA-256 blob store (`data/blobs/`), immutable `character_versions` + optimistic locking (`409`), `character.toml` export/import, `none` / `trusted_proxy` SSO, and 4 plugin `Protocol`s. |
| **Unified Logging & Correlation** | `src/talking_head/logging_setup.py`, `turn_manager.py` | **Working (Wave 1 U1)** | Unified console + rotating file logs (`--log-level`, `--log-file`, `TALKING_HEAD_LOG_*`), `BoundedIdSet`, and correlated `X-Request-ID: th-<turn_id>-{stt,llm,tts-c<idx>}` propagated through STT/LLM/TTS + `e2e_turn_ms`. |
| **Streaming Clause Chunker** | `src/talking_head/chunking.py` | **Working** | Eagerly splits LLM `text_delta` into speakable clauses (toggleable OFF in HUD to demonstrate commercial SaaS pauses). |
| **`heylookitsanllm` LLM/VLM Client** | `src/talking_head/clients/heylook.py` | **Working (Wave 1 aligned)** | Native `POST /v1/messages` SSE, `register_voice` / `delete_voice` (`/v1/audio/voices`), `load_model(..., warm_vision=True)`, 4-layer sampler cascade omission, and fresh per-request `X-Request-ID` + `DELETE /v1/requests/{id}`. |
| **HTTP STT & Streaming TTS Clients** | `src/talking_head/clients/stt.py`, `clients/tts.py` | **Working (Wave 1 aligned)** | `POST /v1/audio/transcriptions` (auto-resamples to 16 kHz WAV) + streaming `POST /v1/audio/speech` (eager 80 ms chunk 1 + 160 ms steady chunks + optional bounded Qwen3-TTS knobs) with `X-Request-ID` and `x-api-key`. |
| **4090 Renderer Transport + Mock** | `src/talking_head/renderer/server.py`, `mock_backend.py` | **Working** | Standalone WS server (`talking-head-renderer`) with strict per-session FIFO GPU queue, monotonic `pts_ms`, explicit `is_final` turn-end flush, idle heartbeat, and live inpaint-box debug overlay. |
| **MuseTalk 1.5 Backend + Prep CLI** | `src/talking_head/renderer/musetalk_backend.py`, `prep_avatar.py`, `scripts/setup_4090.sh` | **Verified load/YuNet/blend on py3.14 + cu135** | Resamples PCM16 -> 16 kHz with sliding 2-frame left context, runs FP16 `channels_last` Whisper + MuseTalk 1.5 U-Net + SD-VAE + fast NumPy ROI alpha-blending, supports multi-persona hot-swap and live X-Ray inpaint bounding box. Model loading, Whisper hidden states (`transformers 5.26`), `FaceParsing`, OpenCV YuNet, and ROI blending verified in unified `.venv`. |
| **Live Stack Doctor CLI** | `src/talking_head/doctor.py` | **Working** | `uv run talking-head-check --config talking-head.toml --probe-tts` checks `heylook`, STT/TTS (including raw PCM16 streaming check), and 4090 renderer `/health`. |
| **SoulX-FlashHead Lite Backend & VRAM Pose Bank** | `src/talking_head/renderer/flashhead_backend.py`, `scripts/setup_4090.sh` | **Verified on RTX 4090 (Wave 2 P4)** | 24-frame streaming `FlashHeadAudioAccumulator` (`frame_num=33`, `motion_frames_num=9`, 8 s rolling cache), PyTorch built-in FlashAttention-2/cuDNN SDPA (zero `flash-attn`/`xformers`/`xfuser`/`mediapipe`), real fp32 RoPE + GPU-side uint8 slicing (~4.0 GB VRAM), startup JIT warmup, CPU-sway idle, and 24-slot LRU VRAM multi-pose bank (`ref_img_latent_dict`: ~4 ms new portrait encode, `<0.2 ms` cached persona switch). |
| **Pre-Renderer PyAV Audio DSP** | `src/talking_head/audio_dsp.py`, `turn_manager.py`, `web/js/workshop.js` | **Working (Wave 2 P1)** | Stateful PyAV filter graph applying `speech_speed` (`0.75–1.35x`), `speech_pitch_semitones` (`-6..+6`), and voice FX (`warm`, `radio`, `robot`, `phone`, `whisper`) before avatar lip-sync rendering. |
| **Workshop MP4 Ingest, Voice Cloning & Co-Creator** | `src/talking_head/ingest.py`, `orchestrator/app.py`, `web/js/workshop.js` | **Working (Wave 2 P2)** | Streaming 80 MiB PyAV + OpenCV ingest (`POST /api/ingest/media`) with non-destructive framing (`head_shoulders`, `upper_body`, `full_frame`), clean 4 s voice-clip picker, `POST /api/characters/{id}/voice` (`CustomVoice`/`Base` auto-routing + self-healing re-registration), free-form Co-Creator (`POST /api/workshop/draft`), WAV Audition, and `admin` built-in guardrails. |
| **VAD / Smart Turn v3.2 + Soft-Duck** | `src/talking_head/orchestrator/vad.py`, `transport/webrtc.py` | **Working (Wave 2 P1)** | Energy / Silero VAD (64-sample context) + Smart Turn v3.2, 2-stage **Soft-Duck** (`soft_duck` → `soft_duck_release` or hard barge-in) across WebRTC + Web Audio `masterGainNode`, and server-streamed 1.5 s Room Noise-Floor Calibration. |
| **Tier-1 Decisions Vision Observer & Avatar Self-Awareness** | `src/talking_head/orchestrator/decisions_vision.py`, `vision_geometry.py`, `turn_manager.py`, `web/js/{call,xray,workshop}.js` | **Verified on RTX 4090 + `heylook v2.0.349`** | Local RTX 4090 `EmbeddingGemma 2` (`audio_config=None`, `bfloat16`, `0.88 GiB` VRAM, `33 ms` still / `33 ms` 2-frame video, auto-failover to non-evicting `coreai-ane` -> `SmartVisionObserver`) with Decisions `choice`/`binary`/`score` probes (`Retrieval-query`, `T=0.035`), EMA hysteresis, cues-only KV reuse, deixis & Show & Tell escalation, gaze-aware VAD pause scaling, 32 px/48 px patch alignment + budget-aware `/image-plan`, Mirror Pass (`derived_caches`), native `system_media`, parallel `ANE STT ∥ POST /v1/cache/warm`, and zero-MP4 4-frame video bursts (`~193 ms` post-STT TTFT, `v-hit 2/2`, verbatim post-video history replay). |
| **Call Stage Banter, VoiceDesign Lock, Soundboard, Clips & FTS5 Telemetry** | `src/talking_head/orchestrator/app.py`, `db/repository.py`, `web/js/{soundboard,recorder,call,workshop,xray}.js` | **Working (Wave 2 P3 CPU)** | Alternating 2-character banter relay (`banter_turn`), `POST /api/characters/{id}/voice-design` (`VoiceDesign` preview or lock-to-`Base` voice registry), zero-asset Web Audio Soundboard, `MediaRecorder` highlight clip download, and FTS5 telemetry search + aggregate summary. |
| **WebRTC Media Plane (`h264_nvenc`) + Open-Speaker AEC** | `src/talking_head/transport/webrtc.py`, `web/js/webrtc.js`, `docs/WEBRTC_DESIGN.md` | **Verified on RTX 4090 (Wave 2 P3)** | Install `uv sync --extra webrtc` to auto-upgrade media to `<video>` WebRTC (zero-delay RTX `h264_nvenc` ~3–4.4 ms/frame with automatic `libx264` fallback + 48 kHz Opus + browser hardware AEC) with dual-defense VAD echo guard (`barge_in_rms_multiplier`) and automatic WS fallback. |

---

## Bring-Up Order (Each Phase Independently Testable)

### Phase 1 — Wire Live `heylookitsanllm` (Mac Only, Works Right Now)
Test real MLX LLM + Vision + `<think>` stalling + `DELETE /v1/requests/{id}` barge-in **before** touching audio or CUDA.

1. Start `heylookitsanllm` on your Mac (default `http://127.0.0.1:8000`) with a fast local model (e.g., `Qwen3-30B-A3B` or a fast `Qwen3-VL`).
2. Create `talking-head.toml` on your Mac:
   ```toml
   [heylook]
   backend = "heylook_messages"
   base_url = "http://127.0.0.1:8000"
   model = "" # or exact chat model id from /v1/models
   thinking_enabled = false

   [stt]
   backend = "mock"

   [tts]
   backend = "mock"

   [renderer]
   backend = "mock"
   ```
3. Smoke-test connectivity, then run:
   ```bash
   uv run talking-head-check --config talking-head.toml
   uv run talking-head --config talking-head.toml --in-process-renderer
   ```
4. **Verify:**
   - Typed turns stream real tokens from `heylookitsanllm` and populate `tok/s`, `KV cache`, and `LLM TTFT` in the X-Ray waterfall.
   - Unchecking **Eager Clause Chunking** shows the multi-second "Bad SaaS" stall before speech starts.
   - Toggling **Expose `<think>`** shows real `thinking_delta` tokens in amber and visibly delays first speech.
   - Toggling **Attach Webcam Frame (VLM)** sends a real webcam JPEG to `heylook` and surfaces `new_image_set` in the KV cache chip.
   - Clicking **Interrupt** mid-generation triggers `DELETE /v1/requests/{id}` on `heylook` and immediately silences browser playback.

---

### Phase 2 — Real MLX STT + Streaming TTS (Mac)
See [`docs/HEYLOOK_SESSION_HANDOFF.md`](HEYLOOK_SESSION_HANDOFF.md) for full details on both paths:

* **Option A (Recommended First — Standalone `Neywa-Labs/mlx-audio` Server):**
  1. In a separate venv on your Mac: `uv pip install "mlx-audio>=0.6.9" soundfile` and run `mlx_audio.server --host 127.0.0.1 --port 8081`.
  2. Point `[stt]` and `[tts]` in `talking-head.toml` at `http://127.0.0.1:8081` with `backend = "openai_compat"`:
     - STT: `mlx-community/parakeet-tdt-0.6b-v3`
     - TTS: `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` (`response_format="pcm"` raw streaming avoids `mlx-audio` Issue `#898` WAV header seams)
  3. Verify TTFA and raw PCM16 framing: `uv run talking-head-check --config talking-head.toml --probe-tts`.

* **Option B (Unified Server — Isolated Audio Pool in `heylookitsanllm`):**
  1. Share [`docs/HEYLOOK_SESSION_HANDOFF.md`](HEYLOOK_SESSION_HANDOFF.md) with a `heylookitsanllm` session so audio models stay outside the single-model LLM LRU and LLM generation lock.
  2. Point `[stt]` and `[tts]` at `http://127.0.0.1:8000` with `backend = "heylook_audio"`.

---

### Phase 3 — Run the RTX 4090 Neural Avatar Backend

Both backends share **one unified `.venv`** at the repo root (Python 3.14 + latest CUDA PyTorch auto-detected from `nvcc`, e.g. `cu135` / `cu134`, using PyTorch built-in Flash/cuDNN SDPA with zero `flash-attn`, `xformers`, `xfuser`, `mediapipe`, or `mmcv` builds):

```bash
bash scripts/setup_4090.sh            # or: flashhead | musetalk
```

* **Path A — SoulX-FlashHead-1.3B Lite (Single-Photo Full-Head Diffusion, ~102 FPS E2E, ~4.9 GB VRAM):**
  1. Set `backend = "flashhead_lite"` + checkpoint paths in `talking-head.toml`.
  2. Launch `.venv/bin/talking-head-renderer --config talking-head.toml` on the 4090 box (first startup runs a one-time `torch.compile` warmup, cached on disk when `TORCHINDUCTOR_FX_GRAPH_CACHE=1`).

* **Path B — MuseTalk 1.5 (Crisp 1080p AI Teacher Loops):**
  1. Prep any 5–12 s idle portrait loop MP4 (MiniMax H3 6-step or Gemini Omni 1.2 Flash):
     ```bash
     .venv/bin/talking-head-prep-avatar \
       --video /path/to/ms_sterling_idle.mp4 \
       --out-dir ./vendor/musetalk-stack/avatars/teacher \
       --musetalk-repo ./vendor/musetalk-stack/MuseTalk
     ```
     Check `avatars/teacher/preview_inpaint.jpg` to confirm the lower-face crop box.
  2. Launch `.venv/bin/talking-head-renderer --config talking-head.toml` on the 4090 box.
  3. On the Mac, remove `--in-process-renderer`, set `[renderer].ws_url = "ws://<4090-lan-ip>:8766/ws/render"`, and verify with `uv run talking-head-check --config talking-head.toml`.

---

### Phase 4 — Conversational Feel & Production Polish
Once Phases 1–3 are running end-to-end on real hardware:

1. **Refresh Auto-Tuning (`talking-head-tune`):**
   - Run `uv run talking-head-tune --config talking-head.toml --probe-tts` whenever `heylookitsanllm` upgrades or you switch default LLM models so `talking-head.tuned.toml` stays free of capability drift.
2. **Optional Neural Endpointing (Silero VAD + Smart Turn v3.2):**
   - Run `bash scripts/setup_vad.sh` to install `onnxruntime` and download `models/vad/silero_vad.onnx` and `models/vad/smart-turn-v3.2-cpu.onnx`, then set `[vad].backend = "silero_smart_turn"` in `talking-head.toml` so pauses mid-thought ("umm...") wait naturally before committing a turn.
3. **Memory Dreaming (Idle / Session-Close Extraction):**
   - Use **Dream Memories** in the **Workshop** tab or rely on `orchestrator.auto_dream_on_close = true` to distill durable facts, preferences, events, inside jokes, and relationships into `character_memories` (watermarked via `dream_jobs` and skipped automatically if a live voice turn is active).
4. **WebRTC Media (`h264_nvenc`) & Caddy + Authelia SSO:**
   - Install `uv sync --extra webrtc` for automatic zero-delay `h264_nvenc` + 48 kHz Opus browser AEC (with `libx264` and WS-PTS fallbacks), and set `[auth].mode = "trusted_proxy"` per [`MASTER_ARCHITECTURE.md`](MASTER_ARCHITECTURE.md#6-homelab-sso-deployment-caddy--authelia) when exposing over Caddy.

---

## Wave 2 (`P1–P4`) & R&D (`R1–R2`) Roadmap

See [`docs/MASTER_ARCHITECTURE.md`](MASTER_ARCHITECTURE.md) for the full Wave 2 parallel product tracks (Silero v6.3 + Smart Turn + Soft-Duck + PyAV Audio DSP, MP4 Ingest + Character Workshop Co-Creator, 2-character banter + `h264_nvenc` WebRTC, 4 Vision modes + FlashHead multi-pose VRAM bank) and R&D tracks (`FlashHead Pro`, `kyutai/AURA-1.3B`, `d1-Omni-2B`, `nemotron-3.5-asr-streaming-0.6b`).
