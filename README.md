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
3. Start the orchestrator + X-Ray UI on the Mac:
   ```bash
   uv run talking-head --config talking-head.toml
   ```

## Tests

```bash
uv run pytest
```

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Two-machine design, wire protocol, latency budget, and 4090 backend setup (`MuseTalk 1.5`, `SoulX-FlashHead-1.3B Lite`).
- [`docs/HEYLOOK_AUDIO_SPEC.md`](docs/HEYLOOK_AUDIO_SPEC.md) — Spec for adding `mlx-audio` STT/TTS endpoints directly into `~/workspace/heylookitsanllm`.
