# Next Steps & Bring-Up Checklist

This document tracks **what works end-to-end today** vs. **what still needs to be implemented** to move from zero-GPU `--mock` mode to a full real-time **Mac (`heylookitsanllm` MLX) + RTX 4090 (MuseTalk 1.5 / SoulX-FlashHead Lite)** rig.

---

## Honest Current Status

| Component | File(s) | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Orchestrator + X-Ray UI** | `src/talking_head/orchestrator/app.py`, `web/` | **Working** | Full-duplex WS, PTS-locked A/V playback clock, instant `.stop()` barge-in, `AudioWorklet` mic capture (AEC/NS/AGC), live latency waterfall, KV-cache chip, **AI Teacher** persona, live "Eager Chunking" & "Show Inpaint Box" toggles. |
| **Streaming Clause Chunker** | `src/talking_head/chunking.py` | **Working** | Eagerly splits LLM `text_delta` into speakable clauses (toggleable OFF in HUD to demonstrate commercial SaaS pauses). |
| **`heylookitsanllm` LLM/VLM Client** | `src/talking_head/clients/heylook.py` | **Working (v2.0.272 aligned)** | Native `POST /v1/messages` SSE (`heylook_progress`, `ping`, `thinking_delta`, `text_delta`, `cache_read_input_tokens`, `performance.cache`), `x-api-key` resolution, `capabilities` filtering, 4-layer sampler cascade omission, and fresh per-request `X-Request-ID` + `DELETE /v1/requests/{id}`. |
| **HTTP STT & Streaming TTS Clients** | `src/talking_head/clients/stt.py`, `clients/tts.py` | **Working** | `POST /v1/audio/transcriptions` + raw PCM16 streaming `POST /v1/audio/speech` with `X-Request-ID` and optional `x-api-key`. Ready for standalone `Neywa-Labs/mlx-audio` (`v0.6.9+`) or `heylook` audio routes (see [`docs/HEYLOOK_SESSION_HANDOFF.md`](HEYLOOK_SESSION_HANDOFF.md)). |
| **4090 Renderer Transport + Mock** | `src/talking_head/renderer/server.py`, `mock_backend.py` | **Working** | Standalone WS server (`talking-head-renderer`) with strict per-session FIFO GPU queue, monotonic `pts_ms`, explicit `is_final` turn-end flush, idle heartbeat, and live inpaint-box debug overlay. |
| **MuseTalk 1.5 Backend + Prep CLI** | `src/talking_head/renderer/musetalk_backend.py`, `prep_avatar.py`, `scripts/setup_4090_musetalk.sh` | **Implemented (needs 4090 hardware test)** | Resamples PCM16 -> 16 kHz with sliding 2-frame left context, runs FP16 Whisper + MuseTalk 1.5 U-Net + SD-VAE + blending, supports multi-persona hot-swap and live X-Ray inpaint bounding box. Includes isolated Py 3.10 4090 setup script and `talking-head-prep-avatar` CLI. |
| **Live Stack Doctor CLI** | `src/talking_head/doctor.py` | **Working** | `uv run talking-head-check --config talking-head.toml --probe-tts` checks `heylook`, STT/TTS (including raw PCM16 streaming check), and 4090 renderer `/health`. |
| **SoulX-FlashHead Lite Backend** | `src/talking_head/renderer/flashhead_backend.py` | **Stubbed (`NotImplementedError`)** | Phase 3B second backend (single-photo 512×512 full-head diffusion; ~1.3–2.5 s chunk latency on 4090). |
| **VAD / Smart Turn v3.2** | `src/talking_head/orchestrator/vad.py` | **Partial** | Energy VAD + 250 ms circular pre-roll ring buffer works; `silero_smart_turn` loads ONNX session, still needs Silero + Smart Turn v3.2 feature call wired in `push_pcm16()`. |

---

## Bring-Up Order (Each Phase Independently Testable)

### Phase 1 — Wire Live `heylookitsanllm` (Mac Only, Works Right Now)
Test real MLX LLM + Vision + `<think>` stalling + `DELETE /v1/requests/{id}` barge-in **before** touching audio or CUDA.

1. Start `heylookitsanllm` on your Mac (`http://127.0.0.1:8080`) with a fast local model (or VLM like `Qwen3-VL`).
2. Create `talking-head.toml` on your Mac:
   ```toml
   [heylook]
   backend = "heylook_messages"
   base_url = "http://127.0.0.1:8080"
   model = "" # or exact model id from /v1/models
   thinking_enabled = false

   [stt]
   backend = "mock"

   [tts]
   backend = "mock"

   [renderer]
   backend = "mock"
   ```
3. Run:
   ```bash
   uv run talking-head --config talking-head.toml --in-process-renderer
   ```
4. **Verify:**
   - Typed turns stream real tokens from `heylookitsanllm` and populate `tok/s` + `LLM TTFT` in the X-Ray waterfall.
   - Toggling **Expose `<think>`** shows real `thinking_delta` tokens in amber and visibly delays first speech.
   - Toggling **Attach Webcam Frame (VLM)** sends a real webcam JPEG to `heylook` and the persona reacts to what's on camera.
   - Clicking **Interrupt** mid-generation triggers `DELETE /v1/requests/{id}` on `heylook`.

---

### Phase 2 — Real MLX STT + Streaming TTS (Mac)
You have two paths (Option A is fastest to test today; Option B integrates cleanly into your server):

* **Option A (Fastest Test — Standalone `mlx-audio` Server):**
  1. Install `mlx-audio` in a separate venv on your Mac and launch its OpenAI-compatible server on port `8081`.
  2. Point `[stt]` and `[tts]` in `talking-head.toml` at `http://127.0.0.1:8081` with `backend = "openai_compat"`:
     - STT: `mlx-community/parakeet-tdt-0.6b-v3` (or `Qwen3-ASR-1.7B` / `Voxtral-Mini-4B-Realtime`)
     - TTS: `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16` (or `Fish Audio S2 Pro` / `Voxtral TTS`)
  3. **Verify:** Speak into the mic with **Start Mic (VAD)** → real transcript in X-Ray HUD → real voice audio playing back in the browser.

* **Option B (Permanent Home — Build Into `heylookitsanllm`):**
  1. Follow [`docs/HEYLOOK_AUDIO_SPEC.md`](HEYLOOK_AUDIO_SPEC.md) to add `providers/mlx_audio_provider.py` and `audio_api.py` (`/v1/audio/transcriptions` + streaming PCM16 `/v1/audio/speech`) integrated with `ram_fit.py`, `perf_collector.py`, and `DELETE /v1/requests/{id}`.
  2. Point `[stt]` and `[tts]` at `http://127.0.0.1:8080` with `backend = "heylook_audio"`.

---

### Phase 3 — Wire the RTX 4090 Neural Avatar Backend
Pick **one** backend to complete first on your CUDA box (both share the exact same `AvatarBackend.render_audio_chunk()` contract):

* **Path A — MuseTalk 1.5 (Recommended first for crisp 9:16 upper-body/hand gestures like Babushka):**
  1. On the 4090 box: clone `TMElyralab/MuseTalk` (v1.5 weights), install CUDA PyTorch + `uv sync --extra renderer-cuda`, and generate or record a 5–15s 9:16 idle video loop MP4.
  2. Implement `MuseTalkBackend.render_audio_chunk()` in `src/talking_head/renderer/musetalk_backend.py`:
     - Resample incoming `pcm16` from `sample_rate` (24 kHz) → 16 kHz float32.
     - Extract Whisper-tiny audio chunks aligned to `target_fps` (25 FPS).
     - Run MuseTalk 1.5 U-Net + VAE decoder over the next `N` pre-prepared idle-loop latent frames (`self._cursor`), blend face crops back into the RGB frames, JPEG-encode, and yield `RenderedFrameEvent` with matching `pcm16` slices + `query_cuda_vram_mb()`.
  3. Launch `uv run talking-head-renderer --config talking-head.toml` on the 4090 box.
  4. On the Mac, remove `--in-process-renderer` and set `[renderer].ws_url = "ws://<4090-lan-ip>:8766/ws/render"`.

* **Path B — SoulX-FlashHead-1.3B Lite (Single-photo infinite streaming diffusion, ~6–9 GB VRAM, 25–96 FPS):**
  1. On the 4090 box: clone `Soul-AILab/SoulX-FlashHead`, download `Soul-AILab/SoulX-FlashHead-1_3B` (`Model_Lite` + LTX VAE + `wav2vec2-base-960h`), install CUDA 12.8 PyTorch + `flash_attn` (and optional `sageattention`).
  2. Implement `FlashHeadLiteBackend.render_audio_chunk()` in `src/talking_head/renderer/flashhead_backend.py`:
     - Resample incoming `pcm16` → 16 kHz float32 and push into FlashHead's streaming audio context cache.
     - Generate the next video latent chunk conditioned on `self._portrait`, decode via LTX VAE, JPEG-encode frames, and yield `RenderedFrameEvent` with synced PCM slices + `query_cuda_vram_mb()`.
  3. Launch `uv run talking-head-renderer --config talking-head.toml` on the 4090 box.

---

### Phase 4 — Conversational Feel & Production Polish
Once Phases 1–3 are running end-to-end on real hardware:

1. **Smart Turn v3.2 + Silero VAD (`src/talking_head/orchestrator/vad.py`):**
   - Download `smart-turn-v3.0.onnx` (8 MB INT8) from `huggingface.co/pipecat-ai/smart-turn-v3` and install `uv sync --extra vad`.
   - Wire Silero VAD for speech framing + run `self._smart_turn_session.run(...)` on pause boundaries so the avatar waits naturally when you pause mid-thought ("umm...") instead of cutting you off after 650 ms.
2. **Echo Cancellation & AudioWorklet (`web/app.js`):**
   - Replace `ScriptProcessorNode` with an `AudioWorkletNode` and pass `{ echoCancellation: true, noiseSuppression: true, autoGainControl: true }` to `getUserMedia` so speaker audio doesn't falsely trigger `vad_barge_in` when not wearing headphones.
3. **Optional Transport Upgrade (if LAN JPEG+PCM shows A/V drift):**
   - Swap the browser frame/audio WebSocket stream to WebRTC (`aiortc` or Pipecat `SmallWebRTCTransport`) for hardware H.264/VP8 encoding and native jitter-buffer A/V sync.
4. **Optional CUDA Streaming STT Experiment:**
   - Benchmark **NVIDIA Nemotron Speech Streaming 0.6B** (~1.5 GB VRAM on the 4090) against Mac MLX `Parakeet TDT v3` / `Voxtral Mini 4B Realtime` using the X-Ray latency waterfall.
