# `heylookitsanllm` Session Handoff (for `talking-head`)

Share this document (or the copy-paste prompt at the bottom) with a coding session inside **`heylookitsanllm`** when wiring up the live Mac Studio M2 Ultra + RTX 4090 `talking-head` stack.

---

## TL;DR — Two Paths

| Path | Changes Needed in `heylookitsanllm`? | Best For |
| :--- | :--- | :--- |
| **Path A (Recommended first):** Keep `heylookitsanllm` strictly on `/v1/messages` (LLM/VLM), run standalone `Neywa-Labs/mlx-audio` (`v0.6.9+`) on port `8081` for STT + TTS | **Zero code changes** — just verify your running config & model roster | Fastest live bring-up; zero risk of colliding with `heylook`'s single-resident-model LRU or generation FIFO lock |
| **Path B (Unified server):** Add isolated `/v1/audio/transcriptions` + `/v1/audio/speech` routes directly to `heylookitsanllm` | Add `audio_api.py` + isolated `mlx_audio_provider.py` following the guardrails below | Single port, single auth gate, unified `perf_collector` telemetry |

---

## 1. What `talking-head` Already Expects on `/v1/messages` (Path A + B)

`talking-head`'s `HeylookMessagesClient` (`src/talking_head/clients/heylook.py`) is already aligned to **`heylookitsanllm 2.0.272+`**:

- **Base URL:** defaults to `http://127.0.0.1:8000`.
- **Auth:** sends `x-api-key` when `[heylook].api_key`, `HEYLOOK_API_KEY`, or `$HEYLOOK_API_KEY_FILE` is present (passes cleanly when the access gate is off).
- **Discovery:** calls `GET /v1/models`, filters on `"chat" in capabilities`, and gates `vision`, `thinking`, and `thinking.budget_tokens` on `capabilities` (`vision`, `thinking`, `thinking_budget`).
- **Sampler cascade:** omits `temperature` by default so `heylook`'s 4-layer cascade (`GLOBAL_SAMPLER_FLOOR` -> vendor metadata -> model `heylook.toml`) controls sampling; sends `max_tokens = 180` to keep voice turns punchy.
- **Per-request cancellation:** sends a fresh UUID `X-Request-ID` on every `POST /v1/messages` request and issues `DELETE /v1/requests/{request_id}` immediately on VAD barge-in or clicking **Interrupt** (cancellable even during prefill).
- **Streaming SSE events consumed:**
  - `heylook_progress` (`prefill.processed` / `prefill.total`) -> X-Ray event log
  - `ping` -> ignored cleanly
  - `content_block_delta` (`thinking_delta` + `text_delta`) -> live X-Ray `<think>` stall display + eager clause chunking
  - `message_delta` (`usage.input_tokens`, `usage.cache_read_input_tokens`, `usage.output_tokens`) -> KV cache reuse chip
  - `message_stop` (`performance.generation_tps`, `performance.cache.{outcome,cause,cached_tokens}`) -> latency waterfall & cache diagnostics
- **Vision (optional toggle):** sends a 384×384 base64 JPEG (`source: {type: "base64", media_type: "image/jpeg", data}`) on the latest `user` turn only. Expects `performance.cache.cause == "new_image_set"` on vision turns and displays it in the X-Ray HUD.

### Quick Recommended Model Choice on M2 Ultra (192 GB)
For snappy <200 ms TTFT and >80 tok/s voice turns, pick a fast **sparse MoE** or **compact VLM** already in your `heylook` roster (e.g., `Qwen3-30B-A3B` or a fast `Qwen3-VL` / `Gemma 4` MLX checkpoint), and keep `thinking_enabled = false` by default (flip ON in the X-Ray HUD to demonstrate `<think>` dead-air stalls).

Verify from the `talking-head` repo before opening the browser:
```bash
uv run talking-head-check --config talking-head.toml
```

---

## 2. Standalone `mlx-audio` Command (Path A — Zero `heylook` Edits)

In a separate Python venv on the Mac Studio:
```bash
uv pip install "mlx-audio>=0.6.9" soundfile
mlx_audio.server --host 127.0.0.1 --port 8081
```
Then set in `talking-head.toml`:
```toml
[stt]
backend = "openai_compat"
base_url = "http://127.0.0.1:8081"
model = "mlx-community/parakeet-tdt-0.6b-v3"

[tts]
backend = "openai_compat"
base_url = "http://127.0.0.1:8081"
model = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
sample_rate = 24000
```
Verify raw PCM16 streaming + TTFA directly:
```bash
uv run talking-head-check --config talking-head.toml --probe-tts
```

---

## 3. Non-Negotiable Guardrails If Building Audio Into `heylookitsanllm` (Path B)

If you decide to implement `/v1/audio/transcriptions` and `/v1/audio/speech` inside `heylookitsanllm` (via `Neywa-Labs/mlx-audio>=0.6.9`), **five architectural constraints are mandatory** for real-time voice/avatar streaming:

1. **Do NOT share the single-resident-model LLM LRU cache.**
   - `heylook` evicts the resident LLM when another model loads. Audio models (`parakeet-tdt-0.6b-v3` ~1.2 GB, `Qwen3-TTS-12Hz-1.7B` ~3.5 GB) must live in a dedicated **non-evicting audio pool** so STT/TTS never evicts the resident LLM/VLM (and vice versa).
2. **Do NOT put `/v1/audio/speech` behind the LLM generation FIFO lock.**
   - `talking-head` overlaps LLM clause #2+ streaming with TTS synthesis of clause #1. If TTS waits on the LLM generation gate, overlapped streaming stalls until the entire reply finishes.
3. **Stream raw containerless PCM16 ONLY when `response_format="pcm"` (`stream=true`).**
   - `mlx-audio` Issue `#898` showed that containerized streaming (`wav`/`mp3`/`opus`/`ogg`) emits a full file header per chunk, producing audible click/silence seams. Return raw signed 16-bit little-endian mono PCM (`Content-Type: audio/pcm`, headers `X-Audio-Sample-Rate: 24000`, `X-Audio-Channels: 1`). Refuse unsupported `ref_audio` / streaming flags with `422` rather than silently ignoring them.
4. **Honor `X-Request-ID` + `DELETE /v1/requests/{id}` on `/v1/audio/speech`.**
   - `talking-head` sends a unique `X-Request-ID` (`th-tts-<uuid>`) on TTS calls so barge-in can stop mid-sentence synthesis immediately.
5. **Preserve `AccessGateMiddleware` + `perf_collector` telemetry.**
   - Audio routes should inherit `x-api-key` / Bearer auth automatically and report latency, RTF, TTFA, and model ID to `perf_collector`.

### Exact Wire Shapes Expected by `talking-head`

- **`POST /v1/audio/transcriptions`** (multipart form: `file` WAV, `model`, `language`)
  -> `200 JSON`: `{"text": "...", "language": "en", "duration_s": 2.1, "performance": {"latency_ms": 84.0, "rtf": 0.04, "model": "..."}}`
- **`POST /v1/audio/speech`** (JSON: `model`, `input`, `voice`, `response_format: "pcm"`, `stream: true`, optional `ref_audio`, `ref_text`)
  -> `200 StreamingResponse` (`Content-Type: audio/pcm`, `X-Audio-Sample-Rate: 24000`, `X-Audio-Channels: 1`, `X-Request-ID` echoed), yielding raw little-endian int16 PCM chunks (~80–160 ms each).

---

## 4. Copy-Paste Prompt for Your `heylookitsanllm` Session

> **Prompt (Path B — if adding audio endpoints to `heylookitsanllm`):**
>
> We are pairing `heylookitsanllm` on a Mac Studio M2 Ultra (192 GB RAM) with our `talking-head` real-time avatar orchestrator (which streams LLM tokens on `/v1/messages` while concurrently synthesizing speech on `/v1/audio/speech` and transcribing mic turns on `/v1/audio/transcriptions`).
>
> Please inspect our current `heylookitsanllm` server architecture and:
> 1. Confirm `/v1/messages` is ready for low-latency voice turns (fast chat/vision model in `/v1/models` with `capabilities`, `X-Request-ID` cancellation via `DELETE /v1/requests/{id}`, `cache_read_input_tokens`, and `performance.cache`).
> 2. Design and implement an optional `[audio]` extra (`mlx-audio>=0.6.9; sys_platform == 'darwin'`, `soundfile`) exposing `POST /v1/audio/transcriptions` (e.g. `mlx-community/parakeet-tdt-0.6b-v3`) and streaming `POST /v1/audio/speech` (e.g. `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`), with these hard requirements:
>    - Keep audio models in a dedicated non-evicting pool **separate** from the LLM single-model LRU cache.
>    - Do **not** block `/v1/audio/speech` behind the LLM generation gate so TTS runs concurrently while `/v1/messages` is still streaming.
>    - When `response_format="pcm"` and `stream=true`, yield **raw containerless signed 16-bit LE mono PCM** (`Content-Type: audio/pcm`, `X-Audio-Sample-Rate`, `X-Audio-Channels: 1`) — never repeat RIFF/WAV headers per chunk (`mlx-audio` #898).
>    - Support `X-Request-ID` + `DELETE /v1/requests/{id}` cancellation on active TTS streams, fail loudly with `422` on unsupported options (`ref_audio` on models without cloning), inherit `AccessGateMiddleware`, and log audio latency/TTFA/RTF telemetry.
>    - Expose loaded audio models in `/v1/capabilities` or `/v1/models` (without advertising `"chat"` capability on audio models so chat selectors don't pick them).
