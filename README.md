# talking-head

last updated: 2026-12-14

An inspectable, low-latency, two-machine talking-head avatar pipeline that puts the entire **VAD -> STT (+ live audio cues) -> LLM (+ semantic vision/deixis) -> Streaming TTS -> GPU Face Renderer** loop behind a live **"Behind the Curtain" X-Ray HUD**.

Built to pair an **Apple Silicon Mac** running [`heylookitsanllm`](https://github.com/fblissjr/heylookitsanllm) (`v2.0.431+`, MLX LLM/VLM + isolated audio STT/TTS worker + non-evicting CoreAI ANE embeddings) with a **Linux RTX 4090 CUDA box** running **SoulX-FlashHead-1.3B Lite** and local CUDA **EmbeddingGemma 2** perception.

---

## How to Run It (Day-to-Day)

You only run `talking-head` code on **one machine** (your CUDA GPU box).

| Machine | What runs on it |
|---|---|
| **Linux CUDA box (RTX 4090)** | `talking-head-renderer` (`127.0.0.1:8766`, ~4.1 GiB VRAM) + `talking-head` orchestrator/UI (`:8765`, ~2.0 GiB VRAM with local CUDA EmbeddingGemma 2) |
| **Apple Silicon Mac** | `heylookitsanllm` only (LLM/VLM + isolated `/v1/audio/*` + CoreAI ANE failover) — plus your browser |
| **Reverse proxy (optional)** | Caddy / HTTPS front door proxying `https://<your-subdomain>` -> `<cuda-lan-ip>:8765` |

### Daily Start (on the CUDA box, once configured)

Make sure `heylookitsanllm` is running on your Mac and the 4090 has ~8 GiB free VRAM (FlashHead Lite + local CUDA EmbeddingGemma 2; if VRAM is tight, EmbeddingGemma 2 automatically fails over to `heylook`'s non-evicting CoreAI ANE endpoint):

```bash
# Recommended: copy run.example.sh -> run.sh once, then launch renderer + orchestrator together
cp run.example.sh run.sh && chmod +x run.sh
./run.sh start
# Override bind address/port without editing talking-head.toml:
# ./run.sh start --host 0.0.0.0 --port 8765   (or HOST=... PORT=... ./run.sh start)

# Or start each process in its own terminal
TORCHINDUCTOR_FX_GRAPH_CACHE=1 .venv/bin/talking-head-renderer --config talking-head.toml
.venv/bin/talking-head --config talking-head.toml

# Optional rotating debug logs:
# ./run.sh start --debug   (or --log-level DEBUG --log-file logs/orchestrator.log)
```

Open the UI (`http://127.0.0.1:8765` locally, or `https://<your-subdomain>` over LAN):
- **Call**: switch characters via the Cast Strip. The call bar under the portrait has **Mic**, **Camera**, **Sound**, **Stop talking**, and **Settings**. Mic and Camera require `localhost` or HTTPS; muting the mic keeps the call open. **Settings** holds microphone, speaker, and camera pickers (speaker selection where the browser supports it; Safari/iOS use system output), volume, listening presets (`speakers`, `headphones`, `noisy`, `ptt`), and **Measure room noise**. **New conversation** resets the chat; conversations stay ephemeral in SQLite (`ephemeral = 1`, purged on startup & clean shutdown) unless **Save chat** promotes them (durable memories still extract automatically, and webcam media is never written to disk).
- **Workshop**: create/edit SQLite-versioned characters (`max_character_versions`, no-op save guard, version delete), use the **Guided Creator** or **Co-Creator** draft, clone/design/audition expressive unified `CustomVoice` voices (with `acoustics` diagnostics), roll back snapshots, and export/import `character.toml` bundles.
  - Uploading a photo or video crops portraits around the face via OpenCV YuNet (`face_detection_yunet_2026may.onnx` in `models/yunet/` or `TALKING_HEAD_YUNET_MODEL`), rotates phone videos upright from display metadata, and trims cloned voice clips to Silero-detected speech. For puppets or cartoons, **Adjust framing** lets you drag and zoom the crop square manually over the full source image.
- **Admin**: isolated SQLite debug console with offline CodeMirror 6 autocomplete, live `v_*` views, Glass-Box telemetry presets, Heylook NL-to-SQL (`/api/admin/sql/generate`), and `set_authorizer` read-only default (`[storage].admin_sql_allow_write`).
- **X-Ray Lab**: inspect live latency waterfalls, correlated `th-<turn_id>-*` traces, KV cache outcomes, vocal/vision cues, live model/sampler/prosody controls, and Turn History.
- **Barge-in**: click **Stop talking** or speak over the avatar to cut it off mid-sentence.

### Tuning, Health Checks & Benchmarking

Run these after switching models or upgrading `heylook`:

```bash
# Re-probe live LLM, multi-turn vision APC, TTS TTFA & GPU -> writes talking-head.tuned.toml
./run.sh tune
# (or: .venv/bin/talking-head-tune --config talking-head.toml)

# Verify LLM, STT, streaming PCM16 TTS TTFA, local/ANE vision, renderer, and tune sync
.venv/bin/talking-head-check --config talking-head.toml --probe-tts

# Replay recorded utterances through a live call -> bench/results/<date>-<commit>-bench-<label>.json
.venv/bin/talking-head-bench --config talking-head.toml --synthesize   # once
.venv/bin/talking-head-bench --config talking-head.toml --character dirk --repeat 3 --barge-in --label baseline
```

### Offline / Zero-GPU Mock Mode

Test the UI, WebSocket framing, barge-in abort, and X-Ray waterfall with no Mac or GPU:

```bash
uv sync
uv run talking-head --mock
# Open http://127.0.0.1:8765
```

---

## First-Time Live Setup (Mac + RTX 4090)

### 1. Mac (`heylookitsanllm`)

Run `heylookitsanllm` with `[audio]` enabled and your preferred checkpoints:
- **LLM / VLM**: e.g. `Qwen4-35B-A3B-MLX-8bit-e4bit` or `gemma-4-26B-A4B-it-8bit` (vision + MTP drafter)
- **STT**: CoreAI ANE `cohere-transcribe-2.0-nano_q8_ane` or MLX `parakeet-tdt-0.6b-v3` (isolated audio worker)
- **TTS**: `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (headerless 24 kHz PCM16, built-in + cloned voices with live prosody/instruct) and optionally `VoiceDesign` / `Base`
- **Embeddings (optional ANE failover)**: `embeddinggemma-2-ane` (non-evicting CoreAI ANE)

### 2. CUDA Box (One Unified `.venv`)

[`scripts/setup_4090.sh`](scripts/setup_4090.sh) installs a single Python 3.14 `.venv`, SoulX-FlashHead-1.3B Lite weights, and OpenCV YuNet — zero `flash-attn`, `xformers`, `xfuser`, `mediapipe`, or `mmcv` builds:

```bash
bash scripts/setup_4090.sh all     # env + FlashHead Lite + OpenCV YuNet
bash scripts/setup_4090.sh yunet   # OpenCV YuNet face detector only

# Keep large weights outside the repo via symlinks:
MODEL_STORE=/path/to/models bash scripts/setup_4090.sh all
```

### 3. Create `talking-head.toml`

Copy [`talking-head.example.toml`](talking-head.example.toml) to `talking-head.toml` (gitignored) and set:
- **`[orchestrator]`**: `host` (`127.0.0.1` locally or LAN IP behind Caddy), `default_persona` (`"dirk"`, `"babushka"`, `"teacher"`, etc.). Leave `first_chunk_min_chars` / `vision_max_edge` commented so `talking-head-tune` manages them in `talking-head.tuned.toml`.
- **`[heylook]`**: `base_url` (or export `HEYLOOK_URL`), optional `api_key` or `api_key_file`, and optional `model` (leave empty or unset to auto-rank). Leave samplers commented to inherit `heylook`'s per-model `sampler_defaults`.
- **`[stt]` & `[tts]`**: default to `backend = "heylook_audio"`. Leave `base_url` and `model` unset so they inherit `[heylook].base_url` and auto-select your server's best install-local STT/TTS models.
- **`[vision]`**: defaults to `classifier_backend = "local_cuda"` with `embedding_enable_audio_tower = true` (`models/google_embeddinggemma-2` on the 4090, auto-failing over to `heylook` CoreAI ANE if absent or VRAM is below `classifier_min_free_vram_mb`).
- **`[renderer]`**: `backend = "flashhead_lite"`, `host = "127.0.0.1"` (loopback only), checkpoint paths under `vendor/`, and `flashhead_portrait`.
- **`[storage]`, `[auth]`, `[logging]`**: SQLite WAL + blob store (`data_dir = "data"`), `save_conversations = false` (ephemeral SQLite by default, purged on startup & clean shutdown), `[auth]` (`"none"` locally or `"trusted_proxy"` behind Caddy + Authelia), and rotating file log options.

### 4. Tune & Verify

```bash
cp run.example.sh run.sh && chmod +x run.sh
./run.sh tune
./run.sh check
./run.sh start
```

---

## How It Works Under the Hood

```text
  Browser (Call / Workshop / X-Ray HUD)
    ├── WebRTC (48 kHz Opus mic with browser hardware AEC + H.264 NVENC avatar video)
    │   or WS-PTS fallback (AudioWorklet 16 kHz PCM16 mic + PTS-locked JPEG/PCM16)
    └── WSS /ws/session (control, captions, telemetry, aligned webcam frames)
           │
           ▼  (serve behind HTTPS reverse proxy for LAN mic/webcam access)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Linux CUDA Box (RTX 4090)                                           │
  │                                                                     │
  │  1. talking-head (Orchestrator + UI, :8765, ~2.0 GiB VRAM)          │
  │     • CallSession / Conversation / CallRegistry / TurnManager       │
  │     • Silero VAD + Smart Turn end-of-turn & adaptive barge-in       │
  │     • Local CUDA EmbeddingGemma 2 (vision probes, semantic deixis,  │
  │       live audio vocal cues overlapped with STT; ANE failover)      │
  │     • SpeechChunker + PyAV turn-level AudioDSP + WebRTC NVENC       │
  │            │                                                        │
  │            │ loopback WS (127.0.0.1:8766) — keeps video off LAN     │
  │            ▼                                                        │
  │  2. talking-head-renderer (GPU worker, :8766, ~4.1 GiB VRAM)        │
  │     • Compiled FlashHead Lite (~102 FPS, lock-free JPEG encoding)   │
  │     • RenderConnection FIFO queue + per-turn face key + instant     │
  │       turn_id abort + pre-baked idle loops                          │
  └──────────────────────────┬──────────────────────────────────────────┘
                             │ HTTPS / LAN (text, audio & aligned frames)
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Apple Silicon Mac — heylookitsanllm                                 │
  │                                                                     │
  │  • POST /v1/messages (SSE, prefix-scoped media APC, MTP drafter)    │
  │  • POST /v1/cache/warm (call start, mid-call toggle, speculative)   │
  │  • POST /v1/audio/transcriptions & /v1/audio/speech (isolated)      │
  │  • POST /v1/embeddings (CoreAI ANE failover) & /image-plan          │
  │  • DELETE /v1/requests/{id} & /reasoning-end (barge-in / cutoff)    │
  └─────────────────────────────────────────────────────────────────────┘
```

See [`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md) for the complete stage-by-stage turn table, feature map, and caching invariants.

---

## Configuration Layering & Auto-Tuning

`talking-head` follows a **no-silent-fallback** policy with strict 3-tier precedence:

```text
1. Explicit keys in talking-head.toml           (always wins; empty model = "" counts as unset)
2. Empirical overlay in talking-head.tuned.toml (written by talking-head-tune, gitignored)
3. Layer 1 runtime capability defaults          (auto-resolved from live heylook + GPU)
```

- **Layer 1 (startup & model switch)**: queries `/v1/capabilities`, `/v1/models`, `/v1/system/metrics`, `/image-plan` (when resident), and `nvidia-smi` to select the best voice LLM, ANE/MLX STT, and prosody-capable TTS models without altering `talking-head.toml`.
- **Layer 2 (`talking-head-tune` / `POST /api/tune`)**: measures cold load, warm TTFT and `tok/s`, thinking penalty, multi-turn vision prefix-scoped media APC (`max_retained_media_turns`), aspect-aligned `/image-plan` edge (including 16:9), and pooled HTTP/2 streaming TTS TTFA, writing only measurements (`[tune_meta]`), model pins, and settings moved off their built-in defaults to `talking-head.tuned.toml`. Stale overlays (server upgrade, missing model, GPU swap) are discarded cleanly at startup with a warning.

---

## Homelab SSO Deployment (Caddy + Authelia)

`talking-head` supports zero-auth local profiles (`[auth].mode = "none"`) and fail-closed reverse-proxy SSO (`[auth].mode = "trusted_proxy"`, enforced across all HTTP routes and `/ws/session` by `src/talking_head/auth.py::RequestAuthResolver`):

1. **Fail-closed startup**: `trusted_proxy` mode refuses an empty `auth.trusted_proxy_ips` list or empty proxy secret (`auth.proxy_secret`, `auth.proxy_secret_file`, `TALKING_HEAD_PROXY_SECRET`, or `TALKING_HEAD_PROXY_SECRET_FILE`).
2. **Per-request verification**: every HTTP request and `/ws/session` upgrade must originate from an allowed proxy IP, pass constant-time verification on `X-Proxy-Secret`, and include a non-empty `Remote-User` header (otherwise `401` / WS `4401`, never falling back to a default admin). `Remote-User`, `Remote-Email`, `Remote-Name`, and `Remote-Groups` map to SQLite profiles (`role="admin"` when `admin_group` matches).
3. **Caddy proxy hardening**: strip any client-supplied `Remote-*` and `X-Proxy-Secret` headers before `forward_auth` (e.g. Authelia `v4.39+` with passkeys), inject `X-Proxy-Secret` upstream, and strip the Authelia session cookie before proxying to `talking-head`. Browser clients (`web/js/api.js`, `web/js/ws.js`) detect `401` / WS `4401` and trigger a debounced reload back into login.
4. **WebRTC media plane**: DTLS-SRTP encrypted WebRTC UDP media (`32768–60999`) travels directly between browser and GPU host rather than through Caddy; if UDP is blocked on a subnet, the UI automatically falls back to `/ws/session` over HTTPS.

---

## CLI Commands, Tests & Docs

| CLI Entrypoint | Purpose |
|---|---|
| `talking-head` | Run orchestrator + Call/Workshop/X-Ray UI (`--config`, `--mock`, `--in-process-renderer`, `--host`, `--port`, `--log-level`, `--log-file`) |
| `talking-head-renderer` | Run standalone CUDA/mock renderer microservice (`--config`, `--backend`, `--host`, `--port`, `--log-level`, `--log-file`) |
| `talking-head-tune` | Empirical auto-tuner writing `talking-head.tuned.toml` (`--config`, `--model`, `--no-probe-vision`, `--dry-run`, `--json`) |
| `talking-head-check` | Live stack doctor verifying LLM, STT, TTS (`--probe-tts`), local/ANE vision, renderer, and tune sync |
| `talking-head-bench` | Live end-to-end latency & barge-in replay harness writing `bench/results/*.json` |
| `talking-head-characters` | Export and import versioned `character.toml` bundles |
| `talking-head-cleanup` | Inspect and prune unreferenced stored media (`--delete`) |

```bash
# Python test suite
.venv/bin/python -m pytest -q -p no:cacheprovider

# Browser JS unit tests
bun test tests/js/
```

Documentation:
- [`docs/SYSTEM_MAP.md`](docs/SYSTEM_MAP.md) — Current-state architecture: topology, features, turn pipeline, and caching.
- [`docs/FOUNDATION_PLAN.md`](docs/FOUNDATION_PLAN.md) — Open engineering backlog, latency invariants, and owner decisions.
- [`docs/DATABASE_MODEL.md`](docs/DATABASE_MODEL.md) — SQLite v2 schema, auto-generated ERD/DDL/diffs (`scripts/build_db_model_doc.py`), join paths, and fresh-wipe seeding.
- [`docs/PROMPT_TRACEABILITY.md`](docs/PROMPT_TRACEABILITY.md) — Prompt & Heylook API traceability ([interactive viewer](docs/prompt_traceability.html)).
- [`AGENTS.md`](AGENTS.md) — Working map and practical TODOs for coding sessions.
