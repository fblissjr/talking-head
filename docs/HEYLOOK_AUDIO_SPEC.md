# Adding First-Class Audio (STT + Streaming TTS) to `heylookitsanllm`

> **See also [`docs/HEYLOOK_SESSION_HANDOFF.md`](HEYLOOK_SESSION_HANDOFF.md)** for the complete `heylookitsanllm 2.0.304+` handoff brief, copy-paste prompt, and why standalone `Neywa-Labs/mlx-audio` (`v0.6.9+`) is the fastest zero-change Path A before integrating audio directly into `heylookitsanllm`.

This spec defines the minimal, `VISION.md`-aligned addition to `heylookitsanllm` so your Mac acts as the unified **STT + LLM/VLM + Streaming TTS** hub while your RTX 4090 stays 100% dedicated to real-time video synthesis.

> **Critical Concurrency, Isolation & Wire Rules (`v2.0.304+`):**
> 1. **Run the audio engine in an isolated child worker subprocess** (same isolation pattern `heylook` uses for `gguf` `llama-server` subprocesses) rather than running `mlx-audio` in-process on a parallel thread. `heylook` serializes in-process MLX generation through ONE process-wide queue because concurrent Metal graphs in a single Python/MLX process contend on command streams and allocators. A supervised child subprocess gives a separate Metal context so `/v1/audio/speech` truly overlaps with streaming `/v1/messages` clauses without stalling behind the LLM FIFO gate.
> 2. **Keep audio models in a dedicated non-evicting pool** separate from the single-resident-model LLM LRU cache (otherwise STT/TTS evicts the active LLM on every turn).
> 3. **Never accept local server filesystem paths over the wire for `ref_audio`.** Match `heylook`'s `AudioBlock` media policy: accept either a server-registered `voice` preset ID or an inline base64 audio block (`{"type": "base64", "media_type": "audio/wav", "data": "..."}`).
> 4. **Stream raw containerless PCM16 ONLY** when `response_format="pcm"` and `stream=true` (no per-chunk RIFF/WAV headers; `mlx-audio` Issue `#898`).
> 5. **Support cooperative cancellation** on `/v1/audio/speech` via both client `X-Request-ID` (`DELETE /v1/requests/{id}`) and `request.is_disconnected()` checks between chunks.

## Guiding Principles (from `heylookitsanllm/VISION.md`)

1. **Build on upstream; own what you specialize:** Depend on `mlx-audio` (optional extra `[audio]`) for model weights and Metal kernels. Do not re-implement Parakeet / Qwen3-TTS / Fish S2 Pro architectures.
2. **Nothing happens where it cannot be seen:** Every audio request reports model ID, sample rate, audio duration, RTF (real-time factor), TTFA (time to first audio byte), and unified RAM footprint via `perf_collector.py` / `telemetry_api.py`.
3. **Refuse unsupported controls loudly:** Use strict request validation (`extra_forbidden`, matching `/v1/embeddings`). If a selected TTS model does not support `ref_audio` voice cloning or streaming, return `422` rather than silently ignoring the parameter.
4. **First-class runtime discovery:** Advertise audio routes in `GET /v1/capabilities` and expose audio models in `GET /v1/models` with an `engine.audio` metadata block (mirroring `engine.embedding`) and **without** `"chat"` in `capabilities`.

---

## 1. Dependency Addition (`pyproject.toml`)

Add a darwin-only optional extra so non-audio installs stay lean:

```toml
[project.optional-dependencies]
audio = [
    "mlx-audio>=0.6.9; sys_platform == 'darwin'",
    "soundfile>=0.13.0",
]
```

Recommended SOTA MLX checkpoints (Dec 2026):
- **STT (fast post-VAD):** `mlx-community/parakeet-tdt-0.6b-v3` (6.9% WER, <100 ms per short turn on M-series, ~1.2 GB RAM) or `mlx-community/Qwen3-ASR-1.7B` (6.14% WER).
- **STT (true streaming):** `mlx-community/Voxtral-Mini-4B-Realtime` via `mlx-audio`.
- **TTS (streaming + 3s voice cloning):** `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` (Apache 2.0, ~3.5 GB RAM) or `Fish Audio S2 Pro` / `Voxtral TTS` in `mlx-audio`.

---

## 2. New Files in `src/heylook_llm/`

| File | Responsibility |
| :--- | :--- |
| `providers/mlx_audio_worker.py` | Isolated child worker process hosting non-evicting MLX STT + TTS models over loopback IPC/HTTP, giving an independent MLX/Metal context that never blocks behind or evicts the resident LLM. |
| `providers/mlx_audio_provider.py` | Process supervisor + client adapter wired into `model_registry.py`, `ram_fit.py`, `providers/abort.py`, and `perf_collector.py`. |
| `audio_api.py` | FastAPI `APIRouter` mounted in `api.py` alongside `messages_router` and `embeddings_router`, inheriting `AccessGateMiddleware`, `HostCheckMiddleware`, and `X-Request-ID` cancellation. |

---

## 3. Discovery Contract (`GET /v1/capabilities` + `GET /v1/models`)

So clients like `talking-head` (and `talking-head-tune`) auto-discover native audio the instant it is enabled:

### A. `GET /v1/capabilities`

Add audio entries under `endpoints`:

```json
{
  "endpoints": {
    "messages": { "endpoint": "/v1/messages", "..." : "..." },
    "audio_transcriptions": {
      "endpoint": "/v1/audio/transcriptions",
      "description": "Multipart WAV/PCM speech-to-text on an isolated audio worker."
    },
    "audio_speech": {
      "endpoint": "/v1/audio/speech",
      "description": "Streaming raw PCM16 text-to-speech on an isolated audio worker.",
      "supports_streaming_pcm": true
    }
  }
}
```

### B. `GET /v1/models`

Include audio models with capability gating (`"stt"` / `"tts"`, **never** `"chat"`) and an `engine.audio` block mirroring `engine.embedding`:

```json
{
  "id": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
  "object": "model",
  "provider": "mlx-audio",
  "modalities": ["text", "audio"],
  "capabilities": ["tts", "tts_streaming", "voice_cloning"],
  "engine": {
    "audio": {
      "kind": "tts",
      "sample_rate": 24000,
      "channels": 1,
      "supported_formats": ["pcm", "wav"],
      "supports_streaming_pcm": true,
      "supports_ref_audio": true,
      "voices": ["default"],
      "limits": {
        "max_input_chars": 4096,
        "max_ref_audio_bytes": 10485760
      }
    }
  }
}
```

---

## 4. Exact Wire Contract (matches `talking-head`'s `clients/stt.py` and `clients/tts.py`)

### A. `POST /v1/audio/transcriptions` (STT)

Multipart form upload (standard OpenAI shape so existing tools work too):
- `file`: WAV / PCM audio upload (`audio/wav`)
- `model`: configured MLX STT model ID (from `/v1/models` with `"stt"` capability)
- `language`: optional ISO code (default `"en"`)

Response (`200 OK`, `application/json`):
```json
{
  "text": "Hey Babushka, did you make soup?",
  "language": "en",
  "duration_s": 2.14,
  "performance": {
    "latency_ms": 84.2,
    "rtf": 0.039,
    "model": "mlx-community/parakeet-tdt-0.6b-v3"
  }
}
```

### B. `POST /v1/audio/speech` (Streaming TTS)

Request (`application/json`, strict `extra_forbidden`):
```json
{
  "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
  "input": "Look at you, sitting by that bright screen like a pale turnip.",
  "voice": "default",
  "ref_audio": {
    "type": "base64",
    "media_type": "audio/wav",
    "data": "<base64-encoded 3-10s reference clip>"
  },
  "ref_text": "Exact transcript of reference clip.",
  "response_format": "pcm",
  "stream": true
}
```

- `ref_audio` is optional; when provided, it must be an inline `base64` (or `url`) media object matching `heylook`'s `AudioBlock` policy — **never** a raw server filesystem path (reject local paths with `422`). Named server-side voices use `voice`.
- Refuse unsupported `ref_audio` or `stream=true` on non-supporting models with `422`.

Response (`200 OK`, `StreamingResponse`):
- `Content-Type: audio/pcm` (signed 16-bit little-endian mono PCM)
- Headers:
  - `X-Audio-Sample-Rate: 24000`
  - `X-Audio-Channels: 1`
  - `X-Request-ID: <req_id>` (echoed client request ID; registered in `heylook`'s abort table so `DELETE /v1/requests/{id}` stops synthesis immediately)
- Body: yields raw containerless PCM16 byte chunks as `mlx-audio` generates audio frames (~80–160 ms per chunk), checking both the cooperative abort flag and `await request.is_disconnected()` between chunks so `talking-head` can barge in cleanly.

---

## 5. `talking-head.toml` Wiring

Once `audio_api.py` is live on `heylookitsanllm`, `talking-head`'s built-in runtime auto-tuner (`talking-head-tune` / startup capability probe) will detect `endpoints.audio_transcriptions` + `endpoints.audio_speech` in `/v1/capabilities` automatically. You can also configure it explicitly:

```toml
[heylook]
backend = "heylook_messages"
base_url = "http://127.0.0.1:8000"
thinking_enabled = false

[stt]
backend = "heylook_audio"
base_url = "http://127.0.0.1:8000"
model = "mlx-community/parakeet-tdt-0.6b-v3"

[tts]
backend = "heylook_audio"
base_url = "http://127.0.0.1:8000"
model = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
```

Note: Until `audio_api.py` is live on `heylookitsanllm`, you can point `[stt].base_url` and `[tts].base_url` directly at a standalone `mlx_audio.server` instance on another port (e.g. `http://127.0.0.1:8081`) with `backend = "openai_compat"` — zero code changes required in `talking-head`.
