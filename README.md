# talking-head

An inspectable, low-latency, two-machine talking-head avatar pipeline that puts the entire **VAD -> STT -> LLM (+ optional Vision) -> Streaming TTS -> GPU Face Renderer** loop behind a live **"Behind the Curtain" X-Ray HUD**.

Built to pair an **Apple Silicon Mac** running [`heylookitsanllm`](https://github.com/fblissjr/heylookitsanllm) (`v2.0.304+`, MLX / GGUF) with a **Linux RTX 4090 CUDA box** for real-time face synthesis (**SoulX-FlashHead-1.3B Lite** or **MuseTalk 1.5**).

---

## How It Works

```text
  Browser (X-Ray HUD)
    ├── AudioWorklet mic (16 kHz PCM16) + optional webcam frame
    └── WSS /ws/session (or optional WebRTC) + PTS-locked audio/video playback
           │
           ▼  (serve behind HTTPS reverse proxy for LAN mic/webcam access)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Linux CUDA Box (RTX 4090)                                           │
  │                                                                     │
  │  1. talking-head (Orchestrator + UI, :8765, 0 MiB VRAM)             │
  │     • VAD / barge-in detection (energy or Silero + Smart Turn)      │
  │     • SpeechChunker: streams speakable clauses to TTS early         │
  │     • Runtime capability profile & drift detection                  │
  │            │                                                        │
  │            │ loopback WS (127.0.0.1:8766) — keeps video off LAN     │
  │            ▼                                                        │
  │  2. talking-head-renderer (GPU worker, :8766)                       │
  │     • Holds compiled FlashHead Lite (~4.9 GiB) or MuseTalk 1.5 hot  │
  │       in VRAM across browser refreshes                              │
  │     • Strict FIFO turn queue + instant turn_id abort                │
  └──────────────────────────┬──────────────────────────────────────────┘
                             │ HTTPS / LAN (lightweight text & audio only)
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Apple Silicon Mac                                                   │
  │                                                                     │
  │  heylookitsanllm (v2.0.304+)                                        │
  │    • POST /v1/messages (streaming SSE, KV prefix cache, MTP spec)   │
  │    • POST /v1/models/{id}/load?warm=true  (explicit cold load)      │
  │    • POST /v1/models/{id}/image-plan      (vision token sizing)     │
  │    • DELETE /v1/requests/{id} & /reasoning-end (barge-in / cutoff)  │
  │    • Audio: standalone mlx_audio.server or isolated /v1/audio/*     │
  └─────────────────────────────────────────────────────────────────────┘
```

### Anatomy of One Conversational Turn

1. **Speech capture & VAD:** The browser captures 16 kHz PCM16 via `AudioWorklet` (with circular `pre_roll_ms` so initial consonants aren't clipped). When you finish speaking, the utterance goes to STT (`POST /v1/audio/transcriptions`), or you can type directly to skip STT.
2. **Overlapped LLM -> TTS -> Renderer streaming:** As `heylook` streams `text_delta` tokens on `POST /v1/messages`, `SpeechChunker` emits the first speakable clause immediately to streaming TTS (`POST /v1/audio/speech`, raw containerless PCM16). Each ~160 ms PCM slice goes straight to the 4090 renderer, which returns synced JPEG frames + PCM16 audio while the LLM is still generating the rest of the reply.
3. **KV prefix reuse & vision discipline:** Multi-turn history replays prior assistant `thinking` blocks so `heylook` preserves KV prefix hits (`cache_read_input_tokens` / `performance.cache`). Webcam frames are only attached when **Attach Webcam Frame (VLM)** is enabled, because adding a new image changes the media hash (`new_image_set`) and forces a fresh prefill.
4. **Instant barge-in abort:** Speaking over the avatar (or clicking **Interrupt**) cancels the entire pipeline simultaneously:
   - Flushes scheduled Web Audio buffers in the browser
   - Sends `DELETE /v1/requests/{id}` to `heylook` for both the active LLM turn and any in-flight `heylook_audio` TTS stream
   - Aborts the active `turn_id` on the 4090 renderer so stale frames are dropped immediately
5. **X-Ray HUD:** Every turn records and displays per-stage timestamps (`STT`, `LLM TTFT`, `TTS first audio`, `E2E first frame`), `tok/s`, KV cache outcome, renderer frame time, VRAM, live `<think>` tokens, and dispatched TTS clauses.

---

## Quickstart (Zero-GPU Mock Mode)

Verify the full pipeline, WebSocket framing, barge-in abort, portrait upload, and X-Ray latency waterfall with zero models or GPU required:

```bash
uv sync
uv run talking-head --mock
```

Open `http://127.0.0.1:8765`:
- Type a message or click **Start Mic (VAD)**
- Click **Upload Portrait** to swap in any portrait photo
- Toggle **Chunking (Overlapped TTS)** OFF to compare overlapped streaming vs. "Bad SaaS" full-response stalls
- Toggle **Expose `<think>`** to observe hidden reasoning dead-air stalls
- Toggle **Attach Webcam Frame (VLM)** to pass webcam snapshots on vision turns
- Edit the **System Prompt** live mid-call or click **Interrupt** to test barge-in cancellation

---

## Live Two-Machine Setup (Mac + RTX 4090)

### 1. Set Up the CUDA Box (One Unified `.venv`)

[`scripts/setup_4090.sh`](scripts/setup_4090.sh) creates one clean Python 3.14 `.venv` with the latest CUDA PyTorch matching your `nvcc` toolkit (e.g. `cu135` / `cu134`) and shared runtime deps for both renderers — zero `flash-attn`, `xformers`, `xfuser`, `mediapipe`, or `mmcv` builds:

```bash
# Install env + SoulX-FlashHead-1.3B Lite weights (~5 GB VRAM, ~102 FPS on 4090)
bash scripts/setup_4090.sh flashhead

# Or MuseTalk 1.5 only, or both ("all")
bash scripts/setup_4090.sh musetalk
bash scripts/setup_4090.sh all
```

### 2. Configure `talking-head.toml`

Copy [`talking-head.example.toml`](talking-head.example.toml) to `talking-head.toml` (gitignored) and set your endpoints:

- **`[heylook]`**: set `base_url` to your Mac `heylookitsanllm` URL (or omit it and export `HEYLOOK_URL`). Leave `api_key = ""` — keys are resolved automatically in order:
  1. `[heylook].api_key`
  2. `HEYLOOK_API_KEY`
  3. `HEYLOOK_API_KEY_FILE`
  4. `~/.heylook/api_key`
  5. `/etc/heylook/api_key`
- **`[stt]` / `[tts]`**: point at `heylook_audio` once `/v1/audio/*` is enabled on `heylook` (see [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md)), a standalone `mlx_audio.server` (`backend = "openai_compat"`), or `"mock"` while testing LLM + video only.
- **`[renderer]`**: set `backend = "flashhead_lite"` (or `"musetalk"`) and paths to the downloaded checkpoints under `vendor/`. Keep `host = "127.0.0.1"` on the renderer when both processes run on the CUDA box so raw video frames stay on loopback.

### 3. Auto-Tune & Verify Your Stack

```bash
# Probe live heylook capabilities, warm TTFT/tok/s, /image-plan, and local GPU headroom
# Writes gitignored talking-head.tuned.toml (never modifies talking-head.toml or writes secrets)
.venv/bin/talking-head-tune --config talking-head.toml --probe-vision

# Verify every endpoint + tuned profile drift status
.venv/bin/talking-head-check --config talking-head.toml --probe-tts
```

### 4. Run

Run the renderer and orchestrator as two processes so the compiled GPU model stays hot in VRAM across browser refreshes:

```bash
# Terminal 1 — 4090 renderer (loads & warms FlashHead Lite once on :8766)
.venv/bin/talking-head-renderer --config talking-head.toml

# Terminal 2 — orchestrator + X-Ray UI (:8765, 0 MiB VRAM)
.venv/bin/talking-head --config talking-head.toml
```

> **Note on LAN / browser mic & webcam:** Browsers only expose `getUserMedia` / `AudioWorklet` in a secure context (`localhost` or HTTPS). For access from another device on your LAN, bind `[orchestrator].host` to your LAN interface behind an HTTPS reverse proxy (e.g. Caddy with WebSocket pass-through) or use `ssh -L 8765:127.0.0.1:8765 <cuda-host>`.

---

## Configuration Layering & Built-In Auto-Tuning

`talking-head` follows a **no-silent-fallback** policy with strict 3-tier precedence:

```text
1. Explicit keys in talking-head.toml          (always wins)
2. Empirical overlay in talking-head.tuned.toml (written by talking-head-tune, gitignored)
3. Layer 1 runtime capability defaults          (auto-resolved from live heylook + GPU)
```

### Layer 1 — Zero-Cost Runtime Adaptation (Startup & Model Switch)

On startup (and whenever you switch models mid-session), `resolve_runtime_profile()` inspects `GET /v1/capabilities`, `GET /v1/models`, `GET /v1/system/metrics`, `/v1/models/{id}/image-plan` (when resident), and local GPU headroom via `nvidia-smi` (without allocating a CUDA context in the orchestrator):

- **Separate cold-load vs. streaming timeouts:** Multi-GB cold model loads are silent on `/v1/messages`, so `talking-head` loads cold models explicitly via `POST /v1/models/{id}/load?warm=true` under `load_timeout_seconds` while keeping per-turn `/v1/messages` `timeout_seconds` tight.
- **Voice-first model selection:** If `[heylook].model` is unset, ranks chat models automatically (prefers resident, autoregressive, vision-capable, speculative MTP drafter, sparse MoE; skips embedding and diffusion models).
- **Per-model `reasoning_effort` & thinking headroom:** Reads `engine.thinking.depth.values` per model so unoffered values never trigger `400`, picks the lowest-latency non-off tier (`low`/`minimal`) when thinking is enabled, expands `max_tokens` when `thinking_budget_tokens` would otherwise starve spoken text, and supports an optional `thinking_max_wait_seconds` cutoff via `POST /v1/requests/{id}/reasoning-end`.
- **Vision sizing:** Queries `POST /v1/models/{id}/image-plan` to pick the sharpest webcam edge (`vision_max_edge`) within a ~260-token voice latency budget.
- **Native audio auto-discovery:** Automatically detects `endpoints.audio_transcriptions` / `endpoints.audio_speech` in `/v1/capabilities` (and `"stt"`/`"tts"` models in `/v1/models`) when present on `heylook`.
- **Capability drift detection:** Fingerprints server version, endpoints, active model metadata, and GPU; both `talking-head-check` and the UI event log notify you when capabilities drift so you can re-run `talking-head-tune` or call `POST /api/tune`.

### Layer 2 — Empirical Tuner (`talking-head-tune` / `POST /api/tune`)

Runs short live probes against your active model (warm load, 2 voice turns, `/image-plan`, optional `--probe-vision` and TTS TTFA probe, GPU free VRAM) and writes `talking-head.tuned.toml`:
- Scales `load_timeout_seconds` from measured cold load or resident `memory_mb`
- Sets tight `timeout_seconds` from measured warm/vision TTFT
- Adapts `SpeechChunker` (`first_chunk_min_chars`, `chunk_min_chars`, `chunk_max_chars`) to measured `generation_tps` and TTS TTFA
- Sizes `musetalk_batch_size` to free VRAM headroom

---

## Renderer Backends (RTX 4090)

| Backend | VRAM | Speed (4090) | Input Required | Notes |
|---|---:|---|---|---|
| **`flashhead_lite`** | ~4.9 GiB | ~102–104 FPS E2E (`29 ms` denoise step) | Any single portrait image | PyTorch Flash/cuDNN SDPA, real-fp32 CUDA RoPE (zero Inductor complex warnings, zero step-1 recompile), opt-in native SM89 `torch._scaled_mm` FP8 (`flashhead_fp8 = true`) |
| **`musetalk`** | ~3–5 GiB | Real-time (25+ FPS) | Prepared avatar kit (`talking-head-prep-avatar`) | OpenCV YuNet face detection (no `mmcv`/`mmpose`), `channels_last` UNet/VAE, pure-NumPy ROI alpha blending |
| **`mock`** | 0 MiB | Instant | Built-in / uploaded portrait | Offline pipeline & UI testing |

---

## CLI Commands & API Endpoints

| CLI Entrypoint | Purpose |
|---|---|
| `talking-head` | Run orchestrator + X-Ray UI (`--config`, `--mock`, `--in-process-renderer`, `--host`, `--port`) |
| `talking-head-renderer` | Run standalone CUDA/mock renderer microservice (`--config`, `--backend`, `--host`, `--port`) |
| `talking-head-tune` | Empirical auto-tuner writing `talking-head.tuned.toml` (`--config`, `--model`, `--probe-vision`, `--dry-run`, `--json`) |
| `talking-head-check` | Live stack doctor verifying LLM, STT, TTS (`--probe-tts`), renderer, and tune-profile drift |
| `talking-head-prep-avatar` | Build reusable MuseTalk 1.5 avatar kits from an idle portrait video using OpenCV YuNet |

**Orchestrator HTTP / WS routes (`:8765`):**
- `GET /` — X-Ray HUD web UI
- `WS /ws/session` — bidirectional audio/text/vision/config/frame stream
- `GET /api/status` — active backends, model, `vision_max_edge`, loading state, drift reasons
- `GET /api/models` — chat-capable `heylook` models with capabilities, drafter, depth, and resident flags
- `GET /api/profile` — Layer 1 `RuntimeProfile` + applied defaults (`?refresh=true` to re-query)
- `POST /api/tune` — trigger Layer 2 empirical re-tune over HTTP
- `GET /api/personas` — available persona presets
- `POST /api/webrtc/offer` / `DELETE /api/webrtc/{session_id}` — optional WebRTC media transport (`uv sync --extra webrtc`)

**Renderer routes (`:8766`):** `GET /health`, `WS /ws/render`.

---

## Tests

```bash
.venv/bin/pytest -q
```

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Two-machine design, wire protocol, latency budget, and 4090 renderer details.
- [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) — Status matrix and phased bring-up checklist.
- [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md) — Wire contract & subprocess isolation spec for native `/v1/audio/*` in `heylookitsanllm`.
- [`docs/HEYLOOK_SESSION_HANDOFF.md`](docs/HEYLOOK_SESSION_HANDOFF.md) — Ready-to-share handoff brief for adding audio to `heylookitsanllm` (plus standalone `mlx-audio` Path A).
- [`docs/WEBRTC_DESIGN.md`](docs/WEBRTC_DESIGN.md) — Optional WebRTC (`aiortc` + H.264/Opus) design for open-speaker browser Echo Cancellation.
