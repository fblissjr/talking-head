# `heylookitsanllm` Session Handoff (for `talking-head`)

Share this document (or the copy-paste prompt at the bottom) with a coding session inside **`heylookitsanllm`** when wiring up the live Mac Studio M2 Ultra + RTX 4090 `talking-head` stack.

---

## TL;DR — Two Paths

| Path | Changes Needed in `heylookitsanllm`? | Best For |
| :--- | :--- | :--- |
| **Path A (Recommended first):** Keep `heylookitsanllm` strictly on `/v1/messages` (LLM/VLM), run standalone `Neywa-Labs/mlx-audio` (`v0.6.9+`) on port `8081` for STT + TTS | **Zero code changes** — just verify your running config & model roster | Fastest live bring-up; separate process guarantees zero MLX Metal contention and zero LLM LRU eviction |
| **Path B (Unified server):** Add isolated `/v1/audio/transcriptions` + `/v1/audio/speech` routes directly to `heylookitsanllm` backed by a supervised child audio subprocess | Add `audio_api.py` + `mlx_audio_worker.py` / `mlx_audio_provider.py` following the guardrails below | Single port, single auth gate, unified `perf_collector` telemetry, automatic discovery via `/v1/capabilities` + `/v1/models` |

---

## 1. What `talking-head` Already Uses on `heylookitsanllm` (`v2.0.304+`)

`talking-head`'s `HeylookMessagesClient` (`src/talking_head/clients/heylook.py`) and built-in auto-tuner (`src/talking_head/tuner.py`) align directly to **`heylookitsanllm 2.0.304+`** `/openapi.json`:

- **Auth:** sends `x-api-key` resolved from `[heylook].api_key`, `HEYLOOK_API_KEY`, `HEYLOOK_API_KEY_FILE`, `~/.heylook/api_key`, or `/etc/heylook/api_key` (passes cleanly when the access gate is off).
- **Discovery (`GET /v1/capabilities` + `GET /v1/models`):** reads `capabilities`, `sampler_defaults`, and the full `engine` object (`decoding.mode`, `thinking.depth`, `speculative.drafter`, `cache`, `template.prefix_stable`, `audio`), gating `vision`, `thinking`, `thinking_budget`, and valid per-model `reasoning_effort` values dynamically.
- **Explicit warm loading (`GET /v1/system/metrics` + `POST /v1/models/{id}/load?warm=true`):** separates silent multi-GB cold loads from per-turn streaming timeouts, keeping `/v1/messages` read timeouts tight.
- **Vision sizing (`POST /v1/models/{id}/image-plan`):** queries exact per-model token cost and engine resize targets once a vision model is resident instead of hardcoding webcam pixel dimensions.
- **Graceful thinking cutoff (`POST /v1/requests/{id}/reasoning-end`):** optional dead-air ceiling closes open `thinking` blocks cleanly at the next token boundary so voice replies start speaking without aborting.
- **Per-request cancellation (`DELETE /v1/requests/{id}`):** sends a fresh UUID `X-Request-ID` on every `POST /v1/messages` and `POST /v1/audio/speech` request and cancels both immediately on VAD barge-in or **Interrupt**.
- **Streaming SSE events consumed:** `heylook_progress`, `ping`, `content_block_delta` (`thinking_delta` + `text_delta`), `message_delta` (`usage.cache_read_input_tokens`), and `message_stop` (`performance.generation_tps`, `performance.cache.{outcome,cause,cached_tokens}`).

Verify & auto-tune from the `talking-head` repo before opening the browser:
```bash
uv run talking-head-check --config talking-head.toml
uv run talking-head-tune --config talking-head.toml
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

If you implement `/v1/audio/transcriptions` and `/v1/audio/speech` inside `heylookitsanllm` (via `Neywa-Labs/mlx-audio>=0.6.9`), **six architectural constraints are mandatory** for real-time voice/avatar streaming:

1. **Run `mlx-audio` in a supervised child worker subprocess — NOT in-process on a parallel thread.**
   - `heylook` serializes in-process MLX generation through ONE process-wide queue because two threads running concurrent MLX Metal graphs in the same process contend on Metal command buffers and allocators. Running audio in a dedicated child subprocess (matching how `heylook` already isolates `gguf` `llama-server` subprocesses) lets `/v1/audio/speech` overlap with streaming `/v1/messages` clauses safely with zero Metal thread collision and zero FIFO blocking.
2. **Do NOT share the single-resident-model LLM LRU cache.**
   - Audio models (`parakeet-tdt-0.6b-v3` ~1.2 GB, `Qwen3-TTS-12Hz-1.7B` ~3.5 GB) must live in a dedicated **non-evicting audio pool** so STT/TTS never evicts the resident 60+ GB LLM/VLM (and vice versa).
3. **Never accept raw server filesystem paths for `ref_audio`.**
   - Match `heylook`'s `AudioBlock` media policy (and cross-machine Linux->Mac safety): accept either a named server-registered `voice` preset ID or inline base64 audio (`{"type": "base64", "media_type": "audio/wav", "data": "..."}`), rejecting unknown fields and local paths with `422` (`extra_forbidden`, matching `/v1/embeddings`).
4. **Stream raw containerless PCM16 ONLY when `response_format="pcm"` (`stream=true`).**
   - `mlx-audio` Issue `#898` showed that containerized streaming (`wav`/`mp3`/`opus`/`ogg`) emits a full file header per chunk, producing audible click/silence seams. Return raw signed 16-bit little-endian mono PCM (`Content-Type: audio/pcm`, headers `X-Audio-Sample-Rate: 24000`, `X-Audio-Channels: 1`). Refuse unsupported `ref_audio` / streaming flags with `422`.
5. **Honor `X-Request-ID` + `DELETE /v1/requests/{id}` AND client disconnects on `/v1/audio/speech`.**
   - Register the client-supplied `X-Request-ID` (`th-tts-<uuid>`) in `heylook`'s abort registry *and* check `await request.is_disconnected()` between audio chunks so barge-in stops synthesis immediately.
6. **Follow `heylook`'s discovery & telemetry conventions.**
   - Inherit `AccessGateMiddleware` / `HostCheckMiddleware`, log latency/TTFA/RTF to `perf_collector`, advertise `endpoints.audio_transcriptions` and `endpoints.audio_speech` in `GET /v1/capabilities`, and expose audio models in `GET /v1/models` with `capabilities: ["stt"]` or `["tts", "tts_streaming", ...]` (**never** `"chat"`) plus an `engine.audio` block mirroring `engine.embedding`.

### Exact Wire Shapes Expected by `talking-head`

- **`POST /v1/audio/transcriptions`** (multipart form: `file` WAV, `model`, `language`)
  -> `200 JSON`: `{"text": "...", "language": "en", "duration_s": 2.1, "performance": {"latency_ms": 84.0, "rtf": 0.04, "model": "..."}}`
- **`POST /v1/audio/speech`** (JSON, strict `extra_forbidden`: `model`, `input`, `voice`, `response_format: "pcm"`, `stream: true`, optional `ref_audio: {"type": "base64", "media_type": "audio/wav", "data": "..."}`, optional `ref_text`)
  -> `200 StreamingResponse` (`Content-Type: audio/pcm`, `X-Audio-Sample-Rate: 24000`, `X-Audio-Channels: 1`, `X-Request-ID` echoed), yielding raw little-endian int16 PCM chunks (~80–160 ms each).

---

## 4. Copy-Paste Prompt for Your `heylookitsanllm` Session

> **Prompt (Path B — adding isolated audio endpoints to `heylookitsanllm`):**
>
> We are pairing `heylookitsanllm` (`v2.0.304+`) on a Mac Studio M2 Ultra (192 GB RAM) with our `talking-head` real-time avatar orchestrator, which streams LLM tokens on `/v1/messages` while concurrently synthesizing speech clauses on `/v1/audio/speech` and transcribing mic turns on `/v1/audio/transcriptions`.
>
> Please design and implement an optional `[audio]` extra (`mlx-audio>=0.6.9; sys_platform == 'darwin'`, `soundfile`) exposing `POST /v1/audio/transcriptions` (e.g. `mlx-community/parakeet-tdt-0.6b-v3`) and streaming `POST /v1/audio/speech` (e.g. `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16`), following these hard architectural requirements:
> 1. **Subprocess isolation:** Host the `mlx-audio` models inside a dedicated supervised child worker process (just like `gguf` `llama-server` subprocesses) rather than running concurrent MLX graphs on a second thread in the main process. Keep it in a separate non-evicting audio pool so STT/TTS never evicts the resident LLM LRU cache and never blocks behind the main LLM generation FIFO gate.
> 2. **Strict wire contract (matching `heylook` conventions):** Use strict `extra_forbidden` Pydantic validation (like `/v1/embeddings`). Accept `ref_audio` only as an inline `base64` (or `url`) media block matching `AudioBlock` — never a local filesystem path — and fail loudly with `422` on unsupported options (`ref_audio` on models without cloning, or `stream=true` when unsupported).
> 3. **Raw containerless PCM16 streaming:** When `response_format="pcm"` and `stream=true`, stream raw signed 16-bit little-endian mono PCM (`Content-Type: audio/pcm`, `X-Audio-Sample-Rate`, `X-Audio-Channels: 1`, `X-Request-ID` echoed) — never emit per-chunk RIFF/WAV headers (`mlx-audio` #898).
> 4. **Cooperative cancellation:** Register client-supplied `X-Request-ID` in `heylook`'s abort table for `DELETE /v1/requests/{id}` AND check `await request.is_disconnected()` between audio chunks to stop synthesis immediately on barge-in.
> 5. **First-class discovery & observability:** Inherit `AccessGateMiddleware` / `HostCheckMiddleware`, record latency/TTFA/RTF in `perf_collector`, advertise `endpoints.audio_transcriptions` and `endpoints.audio_speech` in `GET /v1/capabilities`, and list audio models in `GET /v1/models` with `capabilities` (`"stt"` / `"tts"` / `"tts_streaming"` / `"voice_cloning"`, **never** `"chat"`) and an `engine.audio` metadata block mirroring `engine.embedding`.
