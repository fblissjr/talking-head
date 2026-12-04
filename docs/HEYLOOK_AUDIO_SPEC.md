# Adding First-Class Audio (STT + Streaming TTS) to `heylookitsanllm`

> **See also [`docs/HEYLOOK_SESSION_HANDOFF.md`](HEYLOOK_SESSION_HANDOFF.md)** for the complete `heylookitsanllm 2.0.272+` handoff brief, copy-paste prompt, and why standalone `Neywa-Labs/mlx-audio` (`v0.6.9+`) is the fastest zero-change Path A before integrating audio directly into `heylookitsanllm`.

This spec defines the minimal, `VISION.md`-aligned addition to `heylookitsanllm` so your Mac acts as the unified **STT + LLM/VLM + Streaming TTS** hub while your RTX 4090 stays 100% dedicated to video synthesis.

> **Critical Concurrency & LRU Rules (v2.0.272+):**
> 1. Audio models **must not** share `heylook`'s single-resident-model LLM LRU cache (otherwise STT/TTS evicts the active LLM on every turn).
> 2. `/v1/audio/speech` **must not** block behind the LLM generation FIFO gate (otherwise TTS cannot overlap with streaming LLM clauses).
> 3. Streaming `/v1/audio/speech` with `response_format="pcm"` **must** yield raw containerless PCM16 chunks without per-chunk RIFF/WAV headers (`mlx-audio` Issue `#898`).

## Guiding Principles (from `heylookitsanllm/VISION.md`)

1. **Build on upstream; own what you specialize:** Depend on `mlx-audio` (optional extra `[audio]`) for model weights and Metal kernels. Do not re-implement Parakeet / Qwen3-TTS / Fish S2 Pro architectures.
2. **Nothing happens where it cannot be seen:** Every audio request reports model ID, sample rate, audio duration, RTF (real-time factor), TTFA (time to first audio byte), and unified RAM footprint via `perf_collector.py` / `telemetry_api.py`.
3. **Refuse unsupported controls loudly:** If a selected TTS model does not support `ref_audio` voice cloning or streaming, return `422` rather than silently ignoring the parameter.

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
- **STT (fast post-VAD):** `mlx-community/parakeet-tdt-0.6b-v3` (6.9% WER, <100 ms per short turn on M-series) or `mlx-community/Qwen3-ASR-1.7B` (6.14% WER).
- **STT (true streaming):** `mlx-community/Voxtral-Mini-4B-Realtime` via `mlx-audio`.
- **TTS (streaming + 3s voice cloning):** `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` (Apache 2.0) or `Fish Audio S2 Pro` / `Voxtral TTS` in `mlx-audio`.

---

## 2. New Files in `src/heylook_llm/`

| File | Responsibility |
| :--- | :--- |
| `providers/mlx_audio_provider.py` | Lazy-loaded MLX STT + TTS model holder integrated with `model_registry.py`, `ram_fit.py`, and `providers/abort.py`. |
| `audio_api.py` | FastAPI `APIRouter` mounted in `api.py` alongside `messages_router` and `embeddings_router`. |

---

## 3. Exact Wire Contract (matches `talking-head`'s `clients/stt.py` and `clients/tts.py`)

### A. `POST /v1/audio/transcriptions` (STT)

Multipart form upload (standard OpenAI shape so existing tools work too):
- `file`: WAV / PCM audio upload (`audio/wav`)
- `model`: configured MLX STT model ID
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

Request (`application/json`):
```json
{
  "model": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
  "input": "Look at you, sitting by that bright screen like a pale turnip.",
  "voice": "default",
  "ref_audio": "/path/to/3sec_reference.wav",
  "ref_text": "Exact transcript of reference clip.",
  "response_format": "pcm",
  "stream": true
}
```

Response (`200 OK`, `StreamingResponse`):
- `Content-Type: audio/pcm` (signed 16-bit little-endian mono PCM)
- Headers:
  - `X-Audio-Sample-Rate: 24000`
  - `X-Audio-Channels: 1`
  - `X-Request-ID: <req_id>` (echoed client request ID; cancellable via existing `DELETE /v1/requests/{id}`)
- Body: yields raw PCM16 byte chunks as `mlx-audio` generates audio frames (~80–160 ms per chunk), so `talking-head` can forward audio directly to the RTX 4090 renderer before the sentence finishes synthesizing.

---

## 4. `talking-head.toml` Wiring

Once `audio_api.py` is live on `heylookitsanllm` (default `http://127.0.0.1:8000`), set:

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

Note: Until you add `audio_api.py` to `heylookitsanllm`, you can point `[stt].base_url` and `[tts].base_url` directly at a standalone `mlx_audio.server` instance on another port (e.g. `http://127.0.0.1:8081`) with `backend = "openai_compat"` — zero code changes required in `talking-head`.
