# Architecture: Two-Machine Real-Time Talking Head

`talking-head` splits the pipeline cleanly across an **Apple Silicon Mac** (running `heylookitsanllm` + orchestrator + X-Ray UI) and a **CUDA / RTX 4090 box** (running only the neural face renderer).

```
Browser (Mic PCM16 + Optional Webcam JPEG + 9:16 Video Call + X-Ray HUD)
   │  WS /ws/session
   ▼
Mac Orchestrator (talking-head)
   ├── VAD / Smart Turn v3.2 (detects speech_start -> barge-in abort, utterance_ready)
   ├── STT  ──▶ heylookitsanllm / mlx-audio (Parakeet TDT v3 / Qwen3-ASR / Voxtral Realtime)
   ├── LLM  ──▶ heylookitsanllm POST /v1/messages (SSE thinking_delta + text_delta, DELETE /v1/requests/{id})
   │              └── SpeechChunker splits first clause (~6-12 words) eagerly while LLM keeps streaming
   ├── TTS  ──▶ heylookitsanllm / mlx-audio POST /v1/audio/speech (streaming 24 kHz PCM16)
   │
   │  LAN WebSocket (ws://<4090-ip>:8766/ws/render)
   │  Sends: RenderChunkRequest { turn_id, chunk_index, pcm16_b64, sample_rate }
   │  Sends: RenderAbortRequest { turn_id } on barge-in
   ▼
RTX 4090 Renderer (talking-head-renderer, 24 GB VRAM dedicated to video)
   ├── mock           (zero GPU, animated portrait or uploaded photo at 25 FPS)
   ├── musetalk       (MuseTalk 1.5: 1080p idle video loop + real-time lower-face lip-sync, ~72 FPS)
   └── flashhead_lite (SoulX-FlashHead-1.3B Lite: single photo, 512x512, ~6-9 GB VRAM, 25-96 FPS)
   │
   │  Returns: RenderedFrameEvent { jpeg_b64, pcm16_b64, render_ms, fps, vram_mb }
   ▼
Browser plays synchronized audio + JPEG frame stream and updates the X-Ray latency waterfall.
```

## Why This Split Works

1. **Zero VRAM contention on the 4090:** Keeping STT, LLM/VLM, and TTS in Apple Silicon unified memory gives the avatar model the entire 24 GB of RTX 4090 VRAM.
2. **True overlapped streaming:** Because `SpeechChunker` dispatches clause #1 to TTS as soon as the first sentence/comma lands, the 4090 begins rendering frames while the LLM is still generating the rest of the reply.
3. **Clean barge-in across both machines:** Speaking over the avatar (or clicking **Interrupt**) simultaneously:
   - Cancels the orchestrator task,
   - Sends `DELETE /v1/requests/{id}` to `heylookitsanllm` (preserving prompt KV cache),
   - Sends `{"type": "abort", "turn_id": ...}` to the 4090 renderer, and
   - Resets the browser Web Audio playback queue.

## Target Latency Budget (Mac + RTX 4090 LAN)

| Stage | Target |
| :--- | :--- |
| VAD + Smart Turn v3.2 | ~50–150 ms |
| STT (Parakeet TDT v3 on MLX or Nemotron Streaming on CUDA) | ~80–220 ms |
| LLM TTFT (`heylookitsanllm` MLX, `thinking_enabled = false`) | ~100–180 ms |
| First clause chunking + TTS first PCM chunk (`Qwen3-TTS` / `Fish S2 Pro`) | ~150–350 ms |
| 4090 Renderer first frame (`MuseTalk 1.5` or `FlashHead Lite`) | ~100–300 ms |
| **Total E2E (end of user speech → first moving lip + audio)** | **~0.6s – 1.2s** |

## Wiring Your RTX 4090 Backends

> **Implementation status:** The WebSocket renderer server (`talking-head-renderer`, with strict per-session FIFO queueing), **MuseTalk 1.5** streaming inference (`musetalk_backend.py`) + offline loop preprocessor (`talking-head-prep-avatar`), and `mock` backend are implemented. `FlashHeadLiteBackend.render_audio_chunk()` remains an explicit Phase 3B stub — see [`docs/NEXT_STEPS.md`](NEXT_STEPS.md) for the exact bring-up checklist.

### MuseTalk 1.5 Setup (Recommended First — Lowest Latency, 1080p)
1. On your Ubuntu RTX 4090 box, run the isolated Python 3.10 setup script (isolates upstream `mmcv`/`mmpose` from Python 3.12+):
   ```bash
   bash scripts/setup_4090_musetalk.sh
   ```
2. Generate a 5–12 s idle/listening 9:16 portrait loop MP4 (e.g., via MiniMax H3 6-step or Google Gemini Omni 1.2 Flash) and preprocess it into a ready-to-stream avatar kit:
   ```bash
   ./vendor/musetalk-stack/.venv-py310/bin/talking-head-prep-avatar \
     --video /path/to/ms_sterling_idle.mp4 \
     --out-dir ./vendor/musetalk-stack/avatars/teacher \
     --musetalk-repo ./vendor/musetalk-stack/MuseTalk
   ```
   Inspect `avatars/teacher/preview_inpaint.jpg` to verify the lower-face crop box. (Prep additional personas like `avatars/babushka/` to enable live persona hot-swapping from the UI.)
3. Set `[renderer]` in `talking-head.toml`:
   ```toml
   backend = "musetalk"
   musetalk_repo_dir = "/path/to/MuseTalk"
   musetalk_avatar_dir = "/path/to/avatars"
   musetalk_version = "v15"
   ```
4. Launch on the 4090 box:
   ```bash
   ./vendor/musetalk-stack/.venv-py310/bin/talking-head-renderer --config talking-head.toml
   ```
5. Verify Mac + 4090 connectivity from the Mac before opening the browser:
   ```bash
   uv run talking-head-check --config talking-head.toml --probe-tts
   ```

### SoulX-FlashHead-1.3B Lite Setup
1. Clone `https://github.com/Soul-AILab/SoulX-FlashHead` and download `Soul-AILab/SoulX-FlashHead-1_3B` (`Model_Lite` + `wav2vec2-base-960h` + LTX VAE).
2. Install CUDA 12.8 PyTorch + `flash_attn` (and optionally `sageattention`).
3. Implement `FlashHeadLiteBackend.render_audio_chunk()` in `src/talking_head/renderer/flashhead_backend.py`.
4. Set `[renderer]` in `talking-head.toml`:
   ```toml
   backend = "flashhead_lite"
   flashhead_repo_dir = "/path/to/SoulX-FlashHead"
   flashhead_ckpt_dir = "/path/to/SoulX-FlashHead-1_3B"
   flashhead_portrait = "/path/to/babushka.png"
   ```
5. Launch `uv run talking-head-renderer --config talking-head.toml` on the 4090 box and point `[renderer].ws_url` on the Mac at `ws://<4090-lan-ip>:8766/ws/render`.
