# talking-head

last updated: 2026-12-11

An inspectable, low-latency, two-machine talking-head avatar pipeline that puts the entire **VAD -> STT -> LLM (+ optional Vision) -> Streaming TTS -> GPU Face Renderer** loop behind a live **"Behind the Curtain" X-Ray HUD**.

Built to pair an **Apple Silicon Mac** running [`heylookitsanllm`](https://github.com/fblissjr/heylookitsanllm) (`v2.0.312+`, MLX LLM/VLM + isolated MLX STT/TTS worker) with a **Linux RTX 4090 CUDA box** for real-time face synthesis (**SoulX-FlashHead-1.3B Lite**).

---

## How to Run It (Day-to-Day)

You only run `talking-head` code on **one machine** (your CUDA GPU box).

| Machine | What runs on it |
|---|---|
| **Linux CUDA box (RTX 4090)** | `talking-head-renderer` (`127.0.0.1:8766`) + `talking-head` orchestrator/UI (`:8765`) |
| **Apple Silicon Mac** | `heylookitsanllm` only (`v2.0.312+` with `[audio]`) — plus your browser |
| **Reverse proxy (optional)** | Caddy / HTTPS front door proxying `https://<your-subdomain>` -> `<cuda-lan-ip>:8765` |

### Daily Start (on the CUDA box, once configured)

Make sure `heylookitsanllm` is running on your Mac and the 4090 has ~5 GiB free VRAM, then start both processes from this repo:

```bash
# Terminal 1 — 4090 renderer (loads & warms FlashHead Lite once on 127.0.0.1:8766; ~11s cached)
TORCHINDUCTOR_FX_GRAPH_CACHE=1 .venv/bin/talking-head-renderer --config talking-head.toml

# Terminal 2 — orchestrator + Call/Workshop/X-Ray UI (:8765, 0 MiB VRAM)
.venv/bin/talking-head --config talking-head.toml

# Optional: add rotating debug logs (logs/renderer.log + logs/orchestrator.log, TORCH_LOGS=recompiles)
# --log-level DEBUG --log-file logs/orchestrator.log   (or TALKING_HEAD_LOG_LEVEL / TALKING_HEAD_LOG_FILE)
```

Open the UI (`http://127.0.0.1:8765` locally, or `https://<your-subdomain>` over LAN):
- Use the **Call** view to switch characters via the Cast Strip. The call bar under the portrait has **Mic**, **Camera**, **Sound**, **Stop talking** and **Settings**. Mic and Camera need `localhost` or HTTPS; switching the mic off keeps the call open. **Settings** holds the microphone, speaker and camera pickers (speaker choice only where the browser allows it; Safari and iOS use the system output), a volume slider, the listening setup (speakers, headphones, noisy room, hold-to-talk) and **Measure room noise**. **New conversation** makes the character forget the current chat; conversations are not saved to SQLite unless you toggle **Save chat** on (memories still extract automatically, and webcam media is never saved)
- Open **Workshop** to create/edit SQLite-persisted versioned characters, upload portraits, roll back snapshots, and export `character.toml` bundles
- Importing a photo or video in the Workshop crops the portrait around the face, found by Grounding DINO tiny (people, cartoons and puppets). `scripts/setup_4090.sh portrait` downloads it to `models/IDEA-Research_grounding-dino-tiny` (symlinked into `$MODEL_STORE` when set); `[vision] portrait_detector_path` names another folder, and empty turns it off. It loads on the first upload and runs on the CPU; an upload made while a reply is being produced uses YuNet instead. Without it OpenCV's YuNet is used, which only finds people: it needs `face_detection_yunet_2026may.onnx` (OpenCV Zoo's model for OpenCV 5; the older `face_detection_yunet_2023mar.onnx` also works) in `models/yunet/` or at the path in `TALKING_HEAD_YUNET_MODEL`. With neither, a photo is used whole and a video frame is cropped around its middle. **Adjust framing** in the Workshop and the guided creator lets you drag and zoom the square yourself.
- A voice cloned from an upload is cut from its speech (Silero, the same detector the call uses), and an upload holding a second voice is cloned from the voice with more speech only. The second-voice check uses [Wespeaker](https://github.com/wenet-e2e/wespeaker) ResNet34-LM trained on VoxCeleb (CC-BY-4.0), on the CPU: `scripts/setup_4090.sh speaker` downloads it to `models/Wespeaker_wespeaker-voxceleb-resnet34-LM`; `[vision] voice_speaker_model_path` names another folder, and empty turns the check off. An upload made while a reply is being produced skips the check.
- Toggle **X-Ray Lab** to inspect live latency waterfalls, correlated `th-<turn_id>-*` traces, KV cache telemetry, and SQLite Turn History
- Click **Stop talking** (or speak over the avatar) to cut the character off mid-sentence

### When You Switch Models or Upgrade `heylook`

Re-run the built-in auto-tuner and stack doctor (optional — Layer 1 also adapts automatically at startup):

```bash
# Re-probe live LLM/vision/TTS latency & GPU headroom -> updates gitignored talking-head.tuned.toml
.venv/bin/talking-head-tune --config talking-head.toml

# Verify LLM, STT, streaming PCM16 TTS TTFA, renderer, and tune-profile drift
.venv/bin/talking-head-check --config talking-head.toml --probe-tts
```

Measure a running call end to end (docs/FOUNDATION_PLAN.md, section M). Build the utterance set
once with heylook's TTS, then replay it; each run writes a dated file to `bench/results/`:

```bash
.venv/bin/talking-head-bench --config talking-head.toml --synthesize
.venv/bin/talking-head-bench --config talking-head.toml --repeat 3 --barge-in --label baseline
```

### Offline / Zero-GPU Mock Mode

Test the entire UI, WebSocket framing, barge-in abort, and X-Ray latency waterfall with no Mac or GPU:

```bash
uv sync
uv run talking-head --mock
# Open http://127.0.0.1:8765
```

---

## First-Time Live Setup (Mac + RTX 4090)

### 1. Mac (`heylookitsanllm v2.0.312+`)

Run `heylookitsanllm` with the optional `[audio]` extra (`uv sync --extra audio`) and your MLX checkpoints:
- **LLM / VLM:** e.g. `Qwen4-35B-A3B-MLX-8bit-e4bit` or `gemma-4-26B-A4B-it-8bit` (vision + MTP drafter + `layer_contrast`)
- **STT:** `parakeet-tdt-0.6b-v3` (~170 ms warm, isolated audio worker)
- **TTS:** `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (~200 ms TTFA, headerless 24 kHz PCM16, fixed built-in speakers) or `Qwen3-TTS-12Hz-1.7B-Base-bf16` (for voice cloning via `ref_audio_path`)

### 2. CUDA Box (One Unified `.venv`)

[`scripts/setup_4090.sh`](scripts/setup_4090.sh) installs one Python 3.14 `.venv` with the latest CUDA PyTorch matching your `nvcc` toolkit (`cu135` / `cu134`), SoulX-FlashHead-1.3B Lite weights, OpenCV YuNet and Grounding DINO tiny — zero `flash-attn`, `xformers`, `xfuser`, `mediapipe`, or `mmcv` builds:

```bash
# Env + SoulX-FlashHead-1.3B Lite weights (~4.9 GiB VRAM, ~102 FPS on 4090) + OpenCV YuNet
bash scripts/setup_4090.sh all

# Or OpenCV YuNet face detector only
bash scripts/setup_4090.sh yunet

# Or the portrait face detector only
bash scripts/setup_4090.sh portrait
```

To keep model weights outside the repo, set `MODEL_STORE`. Each model then lives at
`$MODEL_STORE/<org>_<repo>` with a symlink at its `vendor/` path, so the config paths are
unchanged. Weights already under `vendor/` move there on the first run:

```bash
MODEL_STORE=/path/to/models bash scripts/setup_4090.sh all
```

### 3. Create `talking-head.toml`

Copy [`talking-head.example.toml`](talking-head.example.toml) to `talking-head.toml` (gitignored) and set:
- **`[orchestrator]`**: set `host` (`127.0.0.1` for local/SSH tunnel, or your LAN IP behind a Caddy HTTPS reverse proxy), `default_persona` (`"dirk"`, `"babushka"`, `"teacher"`, etc.).
- **`[heylook]`**: set `base_url` to your Mac `heylookitsanllm` URL (or omit and export `HEYLOOK_URL`). Leave `api_key = ""` and `api_key_file = ""` if auth is disabled, or set `[heylook].api_key` (inline) or `[heylook].api_key_file` (path to a readable key file) in `talking-head.toml`.
- **`[stt]` & `[tts]`**: default to `backend = "heylook_audio"`. Leave `base_url` and `model` unset — they automatically inherit `[heylook].base_url` and discover your server's install-local Parakeet STT and `CustomVoice` streaming TTS models from `/v1/models` (or set `voice = "ryan"` / `"aiden"` / `"uncle_fu"` / `"serena"` / `"default"`). For standalone `mlx_audio.server`, switch to `backend = "openai_compat"` with `base_url = "http://<mac-ip>:8081"`.
- **`[renderer]`**: set `backend = "flashhead_lite"`, `host = "127.0.0.1"` (loopback only so raw video frames stay off LAN), checkpoint paths under `vendor/`, and `flashhead_portrait = "assets/uploads/<your_portrait>.jpg"`.
- **`[storage]`, `[auth]`, `[logging]`**: SQLite3 WAL + blob store root (`data_dir = "data"`), profile auth (`mode = "none"` locally or fail-closed `"trusted_proxy"` with `trusted_proxy_ips` + `X-Proxy-Secret` behind Caddy + Authelia `forward_auth`), and unified console + rotating file log defaults (`level = "INFO"`, `log_file = ""`).

### 4. Tune & Verify

```bash
.venv/bin/talking-head-tune --config talking-head.toml
.venv/bin/talking-head-check --config talking-head.toml --probe-tts
```

Then start the two processes in [Daily Start](#daily-start-on-the-cuda-box-once-configured).

---

## How It Works Under the Hood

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
  │     • Holds compiled FlashHead Lite (~4.9 GiB) hot in VRAM across   │
  │       browser refreshes                                             │
  │     • Strict FIFO turn queue + instant turn_id abort                │
  └──────────────────────────┬──────────────────────────────────────────┘
                             │ HTTPS / LAN (lightweight text & audio only)
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Apple Silicon Mac — heylookitsanllm (v2.0.312+)                     │
  │                                                                     │
  │  • POST /v1/messages (SSE, KV prefix cache, MTP spec, DoLa)         │
  │  • POST /v1/audio/transcriptions (isolated MLX Parakeet STT worker) │
  │  • POST /v1/audio/speech (isolated MLX streaming PCM16 TTS worker)  │
  │  • POST /v1/models/{id}/load?warm=true & /image-plan                │
  │  • DELETE /v1/requests/{id} & /reasoning-end (barge-in / cutoff)    │
  └─────────────────────────────────────────────────────────────────────┘
```

### Anatomy of One Turn

1. **VAD & STT:** Browser `AudioWorklet` streams 16 kHz PCM16 (with circular `pre_roll_ms`). On end-of-speech, the clip goes to `POST /v1/audio/transcriptions` (or typed text skips STT).
2. **Overlapped LLM -> TTS -> Renderer:** As `heylook` streams `text_delta` tokens on `POST /v1/messages`, `SpeechChunker` dispatches the first speakable clause immediately to `POST /v1/audio/speech` (raw headerless 24 kHz PCM16 from `heylook`'s isolated audio subprocess, running concurrently with LLM decode with zero LLM eviction). Each ~160 ms PCM slice flows straight to the 4090 renderer, which returns PTS-locked JPEG frames + audio while the LLM is still finishing the reply.
3. **KV prefix reuse & vision:** Multi-turn history replays prior assistant `thinking` blocks so `heylook` keeps KV prefix hits. `heylook` keys its prefix cache on a request's whole image set, so the latest webcam frame stays attached to the message it arrived with and is re-sent in place until a new frame replaces it. The default camera mode (`smart_kv`) sends a new frame only when the scene changes; "every turn" (`show_and_tell`) reprocesses the whole conversation each turn. The history window is trimmed in blocks (`HISTORY_MAX_MESSAGES` / `HISTORY_TRIM_TO` in `orchestrator/turn_manager.py`) for the same reason.
4. **Captions follow the audio:** each clause is announced with its offset into the turn's audio. Over WebSocket the browser pins the clause to the first frame at that offset; over WebRTC the server releases it when the bridge's audio clock reaches it. The X-Ray pane still shows text as the model writes it.
5. **Bounded replies:** every character's prompt is its own sheet plus the shared call rules in `src/talking_head/prompts.py`, and generation is stopped at the first sentence end past `[orchestrator] max_spoken_chars`.
6. **Barge-in:** speaking over audible playback (after a sustained-speech gate) or clicking **Interrupt** flushes Web Audio buffers, sends `DELETE /v1/requests/{id}` to `heylook` for the active LLM turn and any in-flight TTS stream, and aborts the `turn_id` on the renderer. The conversation keeps only the part of the reply that was heard. Speech that starts while a reply is still being prepared interrupts it once it has lasted `[vad] min_speech_ms`, and that half-utterance is merged with what the caller says next. In WebSocket mode on speakers the mic is half-duplex while the avatar is audible, so use **Interrupt**, headphones, or WebRTC to cut in by voice.
7. **Voice failures are visible:** if a character's voice cannot be synthesised the turn retries once with the configured default voice and says so in the call view; if that fails too the turn ends with an error straight away.

---

## Configuration Layering & Auto-Tuning

`talking-head` follows a **no-silent-fallback** policy with strict 3-tier precedence:

```text
1. Explicit keys in talking-head.toml          (always wins)
2. Empirical overlay in talking-head.tuned.toml (written by talking-head-tune, gitignored)
3. Layer 1 runtime capability defaults          (auto-resolved from live heylook + GPU)
```

### Layer 1 — Zero-Cost Runtime Adaptation (Startup & Model Switch)

Inspects `GET /v1/capabilities`, `GET /v1/models`, `GET /v1/system/metrics`, `/v1/models/{id}/image-plan` (when resident), and local GPU headroom via `nvidia-smi` (so the orchestrator holds **0 MiB VRAM**):

- **Separate cold-load vs. streaming timeouts:** Loads cold LLMs and cold `heylook_audio` STT/TTS models explicitly via `POST /v1/models/{id}/load?warm=true` under `load_timeout_seconds` while keeping per-turn `/v1/messages` `timeout_seconds` tight.
- **Voice-first LLM & TTS ranking:** Auto-ranks chat models (vision + MTP drafter + sparse MoE + resident; skips embedding/diffusion) and ranks streaming TTS models with deterministic voices (`CustomVoice` / server-side `voices/`) ahead of unconditioned `Base` checkpoints unless `ref_audio_path` voice cloning is configured.
- **Sampler pass-through & capability gating:** Unset sampler fields (`None`) are omitted so `heylook`'s 4-layer sampler cascade applies by default. Optional overrides (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `layer_contrast`, `max_tokens = 512`) pass through when set, with `layer_contrast` strictly gated on `"layer_contrast"` capability and `reasoning_effort` omitted whenever `thinking_enabled = false`.
- **Thinking safety rails:** Reads per-model `engine.thinking.depth.values`, auto-expands `max_tokens` when `thinking_budget_tokens` is active, and supports optional `thinking_max_wait_seconds` cutoff via `POST /v1/requests/{id}/reasoning-end`.
- **Vision sizing & drift alerts:** Uses `/image-plan` to pick the sharpest webcam edge (`vision_max_edge`) under ~260 vision tokens and flags capability drift whenever `heylook`, models, audio endpoints, or GPU hardware change.

### Layer 2 — Empirical Tuner (`talking-head-tune` / `POST /api/tune`)

Measures what a live turn experiences against the running server: cold load, time to first spoken text with thinking off and with the configured thinking settings, generation `tok/s`, prefix-cache outcome across a short camera conversation (skip with `--no-probe-vision`), streaming TTS time to first audio, and free GPU VRAM. It writes `talking-head.tuned.toml` (never `talking-head.toml`, never secrets) containing the measurements under `[tune_meta]`, model pins, and a setting only where a measurement moves it off its default. Findings that concern your explicit settings (thinking cost, a camera mode that defeats the cache) are reported as recommendations, not applied. An overlay from an older server version, or one that pins a model the server no longer offers, is ignored at startup with a warning to re-run the tuner.

---

## Renderer Backends (RTX 4090)

| Backend | VRAM | Speed (4090) | Input Required | Notes |
|---|---:|---|---|---|
| **`flashhead_lite`** | ~4.9 GiB | ~102–104 FPS E2E (`28–29 ms`/step) | Any single portrait image | PyTorch Flash/cuDNN SDPA, real-fp32 CUDA RoPE (zero Inductor complex warnings, zero step-1 recompile), opt-in native SM89 `torch._scaled_mm` FP8 (`flashhead_fp8 = true`) |
| **`mock`** | 0 MiB | Instant | Built-in / uploaded portrait | Offline pipeline & UI testing |

---

## CLI Commands & API Endpoints

| CLI Entrypoint | Purpose |
|---|---|
| `talking-head` | Run orchestrator + Call/Workshop/X-Ray UI (`--config`, `--mock`, `--in-process-renderer`, `--host`, `--port`, `--log-level`, `--log-file`) |
| `talking-head-renderer` | Run standalone CUDA/mock renderer microservice (`--config`, `--backend`, `--host`, `--port`, `--log-level`, `--log-file`) |
| `talking-head-tune` | Empirical auto-tuner writing `talking-head.tuned.toml` (`--config`, `--model`, `--no-probe-vision`, `--dry-run`, `--json`) |
| `talking-head-check` | Live stack doctor verifying LLM, STT, TTS (`--probe-tts`), renderer, and tune-profile drift |

**Orchestrator routes (`:8765`):** `GET /`, `WS /ws/session`, `GET /api/status`, `GET /api/models`, `GET /api/profile`, `POST /api/tune`, `GET /api/me`, `GET/POST /api/profiles`, `GET/POST /api/characters`, `GET/PATCH/DELETE /api/characters/{id}`, `GET /api/characters/{id}/versions`, `POST /api/characters/{id}/versions/{vid}/activate`, `POST /api/characters/{id}/export`, `GET/POST /api/characters/{id}/memories`, `PATCH/DELETE /api/memories/{id}`, `GET/DELETE /api/sessions`, `DELETE /api/sessions/{id}`, `GET /api/telemetry/turns`, `GET /api/blobs/{sha256}`, `GET /api/personas`, `POST /api/webrtc/offer`, `DELETE /api/webrtc/{session_id}`.
**Renderer routes (`:8766`):** `GET /health`, `WS /ws/render`.

---

## Tests & Docs

```bash
.venv/bin/pytest -q
```

Current reference:

- [`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md) — How it works today: topology, every feature and where its code lives, one turn end to end, and which docs below are stale.
- [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md) — Open issues, the target core design, latency invariants, and the order of work.
- [`docs/MASTER_ARCHITECTURE.md`](docs/MASTER_ARCHITECTURE.md) — Partly current (schema, `heylook` wire contract, SSO). Its plugin-interface and roadmap sections are plans; see `SYSTEM_MAP.md`.

Historical plans and design notes (kept for context, not maintained):

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Original two-machine latency budget, wire protocol overview, and 4090 renderer setup.
- [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) — Status matrix and phased bring-up checklist.
- [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md) — Wire contract & subprocess isolation spec for native `/v1/audio/*` in `heylookitsanllm`.
- [`docs/HEYLOOK_SESSION_HANDOFF.md`](docs/HEYLOOK_SESSION_HANDOFF.md) — Handoff brief for `heylookitsanllm` audio integration & standalone `mlx-audio` fallback.
- [`docs/WEBRTC_DESIGN.md`](docs/WEBRTC_DESIGN.md) — Optional WebRTC (`aiortc` + H.264/Opus) design for open-speaker browser Echo Cancellation.
