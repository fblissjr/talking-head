# talking-head

An inspectable, low-latency, two-machine talking-head avatar pipeline designed to demystify interactive AI video avatars by putting the entire **VAD → STT → LLM (+ optional Vision) → Streaming TTS → GPU Face Renderer** loop behind a live **"Behind the Curtain" X-Ray HUD**.

Built to pair an **Apple Silicon Mac** running [`heylookitsanllm`](https://github.com/fblissjr/heylookitsanllm) (`mlx-vlm` + `llama.cpp` + `mlx-audio`) with a dedicated **RTX 4090 CUDA box** for real-time face synthesis (**MuseTalk 1.5** or **SoulX-FlashHead-1.3B Lite**).

## Quickstart (Zero-GPU Mock Mode)

Verify the full streaming pipeline, WebSocket framing, barge-in abort, portrait upload, and X-Ray latency waterfall immediately with zero models downloaded:

```bash
uv sync
uv run talking-head --mock
```

Open `http://127.0.0.1:8765`:
- Type a message or click **Start Mic (VAD)**
- Click **Upload Portrait** to drop in any 9:16 photo
- Toggle **Expose `<think>`** to watch hidden reasoning tokens stall the avatar in real time
- Toggle **Attach Webcam Frame (VLM)** to pass live frames to your vision model
- Edit the **System Prompt** live mid-call or click **Interrupt** to trigger a full pipeline barge-in abort

## Two-Machine Setup (Mac + RTX 4090)

1. Copy [`talking-head.example.toml`](talking-head.example.toml) to `talking-head.toml` and point:
   - `[heylook].base_url` at your Mac `heylookitsanllm` server (native `/v1/messages` SSE + `DELETE /v1/requests/{id}` abort)
   - `[stt]` / `[tts]` at `heylookitsanllm` (see [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md)) or a local `mlx-audio` server
   - `[renderer].ws_url` at your RTX 4090 box (`ws://<4090-ip>:8766/ws/render`)
2. Start the renderer on the CUDA box:
   ```bash
   uv run talking-head-renderer --config talking-head.toml
   ```
3. Auto-tune defaults for your active `heylook` model & GPU (writes gitignored `talking-head.tuned.toml`; explicit keys in `talking-head.toml` always win):
   ```bash
   uv run talking-head-tune --config talking-head.toml
   ```
4. Start the orchestrator + X-Ray UI:
   ```bash
   uv run talking-head --config talking-head.toml
   ```

## Current Status & Next Steps

- **Working today:** End-to-end `--mock` pipeline, hardened `heylookitsanllm` (`2.0.304+`) `/v1/messages` SSE + explicit `/models/{id}/load?warm=true` + `/image-plan` + `/reasoning-end` + capability gating + KV-cache telemetry + `X-Request-ID` abort client, built-in two-layer auto-tuner (`talking-head-tune` + runtime capability drift detection), PTS-locked A/V sync + `AudioWorklet` mic capture + X-Ray "Bad SaaS" HUD, serialized FIFO renderer server, unified Python 3.14 + latest CUDA PyTorch (`scripts/setup_4090.sh`, zero `flash-attn`/`xformers`/`xfuser`/`mmcv`), hardware-verified **SoulX-FlashHead-1.3B Lite** (~102 FPS E2E, ~4.9 GB VRAM), **MuseTalk 1.5** + `talking-head-prep-avatar`, and `talking-head-check` stack doctor CLI.
- **Remaining to go live on Mac + 4090:** Run `mlx_audio.server` (or share [`docs/HEYLOOK_SESSION_HANDOFF.md`](docs/HEYLOOK_SESSION_HANDOFF.md) with a `heylookitsanllm` session), launch `.venv/bin/talking-head-renderer --config talking-head.toml` on your 4090 box, and verify with `uv run talking-head-check --config talking-head.toml --probe-tts`.

See **[`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md)** for the full status matrix and Phase 1 → Phase 4 bring-up checklist.

## Tests

```bash
uv run pytest
```

## Docs

- [`docs/HEYLOOK_SESSION_HANDOFF.md`](docs/HEYLOOK_SESSION_HANDOFF.md) — Ready-to-share handoff brief & copy-paste prompt for your `heylookitsanllm` session (standalone `mlx-audio` Path A vs. isolated `heylook` audio routes Path B).
- [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) — Honest status matrix and phased bring-up checklist.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Two-machine design, wire protocol, latency budget, and 4090 backend setup (`MuseTalk 1.5`, `SoulX-FlashHead-1.3B Lite`).
- [`docs/WEBRTC_DESIGN.md`](docs/WEBRTC_DESIGN.md) — Phase 4B WebRTC (`aiortc` + NVENC H.264/Opus) design for open-speaker browser Echo Cancellation.
- [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md) — Wire contract & isolation guardrails for `mlx-audio` STT/TTS inside `heylookitsanllm`.
