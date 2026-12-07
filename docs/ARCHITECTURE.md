# Architecture: Two-Machine Real-Time Talking Head

> **Current Wave 1+ Spec:** See [`docs/MASTER_ARCHITECTURE.md`](MASTER_ARCHITECTURE.md) for the current Ubuntu-hosted architecture (where the Ubuntu RTX 4090 box runs the orchestrator, SQLite3 WAL + blob store, and GPU renderer while the Mac runs `heylookitsanllm`), along with the 4 plugin interfaces and Homelab SSO guide. This document covers the original two-machine pipeline split, latency budget, and 4090 renderer backend wiring.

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

> **Implementation status:** The WebSocket renderer server (`talking-head-renderer`, with strict per-session FIFO queueing), **MuseTalk 1.5** (`musetalk_backend.py` + `talking-head-prep-avatar`), **SoulX-FlashHead-1.3B Lite** (`flashhead_backend.py`), and `mock` backends are all implemented; see [`docs/WEBRTC_DESIGN.md`](WEBRTC_DESIGN.md) for the optional Phase 4B WebRTC media-plane upgrade.

### Unified RTX 4090 Setup (Single `.venv` for Both Backends)
Both **SoulX-FlashHead-1.3B Lite** and **MuseTalk 1.5** run in the single repo-root `.venv` on **Python 3.14 + latest CUDA PyTorch** (auto-detected from `nvcc`, e.g. `cu135` / `cu134`) using PyTorch's built-in FlashAttention-2 / cuDNN SDPA — zero `flash-attn`, `xformers`, `xfuser`, `mediapipe`, or `mmcv`/`mmpose` installs:

```bash
bash scripts/setup_4090.sh            # installs .venv + both FlashHead Lite & MuseTalk 1.5
# Or select one:
bash scripts/setup_4090.sh flashhead
bash scripts/setup_4090.sh musetalk
```

### SoulX-FlashHead-1.3B Lite (Single-Photo Full-Head Diffusion)
1. Set `[renderer]` in `talking-head.toml`:
   ```toml
   backend = "flashhead_lite"
   flashhead_repo_dir = "vendor/flashhead-stack/SoulX-FlashHead"
   flashhead_ckpt_dir = "vendor/flashhead-stack/checkpoints/SoulX-FlashHead-1_3B"
   flashhead_wav2vec_dir = "vendor/flashhead-stack/checkpoints/wav2vec2-base-960h"
   flashhead_portrait = "assets/uploads/portrait.jpg"
   ```
2. Launch `.venv/bin/talking-head-renderer --config talking-head.toml` on the 4090 box and point `[renderer].ws_url` on the Mac at `ws://<4090-lan-ip>:8766/ws/render`.

### MuseTalk 1.5 (1080p Idle Loop + Lower-Face Lip-Sync)
1. Generate a 5–12 s idle/listening 9:16 portrait loop MP4 (e.g., via MiniMax H3 6-step or Google Gemini Omni 1.2 Flash) and preprocess it into a ready-to-stream avatar kit:
   ```bash
   .venv/bin/talking-head-prep-avatar \
     --video /path/to/ms_sterling_idle.mp4 \
     --out-dir vendor/musetalk-stack/avatars/teacher \
     --musetalk-repo vendor/musetalk-stack/MuseTalk
   ```
   Inspect `avatars/teacher/preview_inpaint.jpg` to verify the lower-face crop box. (Prep additional personas like `avatars/babushka/` to enable live persona hot-swapping from the UI.)
2. Set `[renderer]` in `talking-head.toml`:
   ```toml
   backend = "musetalk"
   musetalk_repo_dir = "vendor/musetalk-stack/MuseTalk"
   musetalk_avatar_dir = "vendor/musetalk-stack/avatars"
   musetalk_version = "v15"
   ```
3. Launch on the 4090 box:
   ```bash
   .venv/bin/talking-head-renderer --config talking-head.toml
   ```
4. Verify Mac + 4090 connectivity from the Mac before opening the browser:
   ```bash
   uv run talking-head-check --config talking-head.toml --probe-tts
   ```
