# Session Handoff

last updated: 2026-12-13

Onboarding brief for the next session working on `talking-head`. For system architecture and code
locations see [`SYSTEM_MAP.md`](SYSTEM_MAP.md); for invariants and deferred items see
[`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md); for guardrails and open hands-on todos see
[`AGENTS.md`](../AGENTS.md).

---

## 1. Current Verified State (`main`)

All planned structural foundation work (Steps 1–6), EmbeddingGemma 2 Phases 2A/2B, Speed Wave 1,
voice-cloning / Base ICL routing, Dumb AI voice-layer rework, audio awareness Phase 1a, bandlimited
resampling, and Workshop/X-Ray transparency receipts are **complete, tested, and pushed on `main`**
(`a37282e`).

### Recent Commit Arc (Oldest → Newest)
- `882da5e`, `1467294`: Reverted Grounding DINO portrait detector and Wespeaker second-voice
  speaker check (kept YuNet + manual **Adjust framing** `490e505`, plus Silero speech-trimmed
  voice clips and video display-rotation handling `f74689b`).
- `ffd1f96`: EmbeddingGemma 2 Phase 2B semantic visual & motion deixis probes
  (`orchestrator/decisions_vision.py`, `orchestrator/probes/default.json`, `turn_manager.py`).
- `0f48aa1`, `79e273e`: EmbeddingGemma 2 Phase 2A live audio vocal probes overlapped with STT
  (`orchestrator/decisions_audio.py`, `clients/embeddings.py`), enabled on RTX 4090 local CUDA
  by default with Mac CoreAI ANE failover.
- `f2f6786`, `f6ba9df`, `25112f9`: Speed Wave 1 & reliability — `P9` (`warm_cache` marks model
  warm), `P2` (warm/live thinking parity), `P1` (mid-call re-warm on prompt toggles), `P7`
  (WS-PTS barge-in emits `turn_aborted` + `renderer.abort()` before heylook HTTP cancels),
  `B11` (`client_playback_end_ms` playback-end gate snap), `P12` (turn-level `AudioDSPProcessor`),
  `P4` (FlashHead JPEG encoding & portrait crop outside `_gpu_lock`).
- `77e0acf`: Step 4 — extracted `CallRegistry` (`call_registry.py`), `Conversation`
  (`conversation.py`), and `CallSession` (`call_session.py`) out of `app.py` (2,407 → 637 lines;
  632 after Step 5/6 cleanup); added `Repository.memories_revision` per-turn memory cache (`P12`).
- `1671e61`, `20f04cc`: Tuner, config overlay & `doctor.py` audit fixes (multi-turn retained-image
  vision APC probe, 16:9 `/image-plan`, pooled HTTP/2 TTS TTFA probe + cancel, empty `model = ""`
  unset handling, tier-scoped `config.tts.model` matching, Layer 1 legacy default override,
  cold-model `talking-head-check` sync).
- `14b2167`: Paired `heylook 2.0.417` live benchmarks committed under `bench/results/`.
- `f8b61f0`: Pruned 6 stale historical docs, folded Caddy/Authelia SSO into `README.md`,
  refreshed living docs.
- `a251701`: Step 6 (`D` list) — removed dead symbols, unused endpoints/handlers (`ptt_audio`,
  `/api/workshop/mirror`, `GET /api/workshop/guided/{id}`, `POST /api/characters/{id}/export`),
  collapsed 6 duplications, fixed stale docstrings.
- `1aa3db1`: Step 5A (`S6`) — added 5 capability flags + `cached_model_infos()` to `LLMClient`
  protocol; removed all 41 `isinstance(llm, HeylookMessagesClient)` checks across `orchestrator/`.
- `c4a84ca`: Step 5B (`S7`) — unified character identifier to DB `id` across backend and browser
  (preserving one-time `localStorage` slug lookup via `Repository.get_character`).
- `33d02ff`: Step 5C (`F4`) — `WebSocketRendererClient` auto-reconnect with face-config replay on
  both abrupt drops and graceful `1000/1001` closes, plus brief `send_audio_chunk` reconnect wait.
- `022554f`: Step 5D (`T3`) — `auto_dream_on_close` as the sole dream gate (`with_mock_mode()`
  defaults it to `False`).
- `a574395`, `87c6147`, `70d5ee0`, `c7307e6`: Test suite speedup, hygiene, pruning & coverage —
  added `fast_mocks` fixture in `tests/conftest.py` (preserving real-time defaults for `--mock`
  CLI and `@pytest.mark.realtime_mocks` on `test_bench.py:70`), fixed silent-pass WS loops,
  global logger/codec leaks, 18 unclosed `RenderConnection` task groups, and dead assertions,
  pruned theater/strict-subset duplicate tests and replaced all 34 `.__closure__` hacks with
  `app.state.services`, and added coverage for non-mock `doctor.py` checks, fail-closed HTTP
  `401` / WS `4401` + IPv4-mapped IPv6 + cross-profile Guided Creator `403`, `safe_extract_zip`
  bomb/Finder guards, `WebRTCManager` offer/tracks/mic/callbacks, and `tests/js/audio.test.js`.
- `de37a07`, `2300461`: Independent release-verifier cleanup (removed 10 unused
  `HeylookMessagesClient` imports, hardened `WebSocketRendererClient` cancel-safety, fixed doc
  pointers) + stripped endpoint URLs from `bench.py` output (`_sanitize_backends`) and scrubbed
  all 7 tracked `bench/results/*.json` files.
- `75052ef`, `fb481c1`: Local CUDA `LocalCudaEmbeddingGemma2` & `heylook v2.0.419–v2.0.422` parity —
  ported `trim_visual_padding` to PyTorch CUDA, wired `embedding_vision_tokens`, fixed silent
  `truncation=True` no-op with `max_length=8192`, added CUDA OOM cache recovery, EXIF orientation
  transpose, ST v6 `"pooling_mode"` string support, fixed cooperative HTTP `409` barge-in
  cancellations tripping 30 s cooldowns/failover, and aligned `thinking_budget_tokens: 0` uncap sentinel.
- `87d6397`, `23bf706`, `aced4eb`: Decoupled Qwen3-TTS Talker/Code-Predictor sampling + `seed`
  controls, post-cut active-speech voice-clip normalization, per-character `tts_overrides` API +
  direct WAV upload normalization, and tracked `run.example.sh` with `--host`/`--port` overrides.
- `e919596`, `76a431c`, `cb759fa`, `2e90746`, `c0deda6`, `d371621`: Widened audio-only ingest cap
  (`6–15 s`, target `12 s`, single-pass float32 resample), added opt-in `[tts] prefer_base_for_clones`
  (Base ICL full cloning alongside CustomVoice built-ins), Workshop clone delivery guardrails &
  Base ICL prosody/mood gating + Rewrite clone neutrality, Dumb AI voice-preserving cadence layer
  (decoupled `T=1.0, top_k=50, subtalker_temperature=0.50` gated on heylook `>= 2.0.425`, `0.94x`
  pure `atempo` floored at `0.92x`, light `amused` without blanking `tts_instruct`), bundle
  `tts_overrides` round-trip, Guided Rebuild session completion on `PATCH`, and ignored local
  `bench/results/`.
- `7195b84`, `6404225`, `023c87c`: Expanded `audio_probes` to 8 probes (`sigh_yawn`, `cough_sneeze`,
  `applause`, `music_background` alongside the 4 affect probes), empty-STT non-speech reaction turns
  (`[Caller laughed]`, `[Caller sighed]`, `[Caller clapped]`) with 100 ms peak active-RMS floor
  (`0.018`) and `12 s` per-session cooldown, `60 s` cooldown + `low_priority` on `music_background`,
  X-Ray audio probe margin & `skipped_reason` tooltip, Workshop **TTS Sampling Overrides** UI
  (`subtalker_temperature`, `temperature`, `top_k`, `seed`, `Clear` with live unsaved audition
  preview, explicit `{}` prosody clear), `dynamic_emotion_instruct` inherit semantics, Studio audit
  cleanups, and `docs/SYSTEM_MAP.md` sync.
- `95edf0b`, `6aa809e`, `a37282e`: Bandlimited polyphase resampling in `audio_utils.py`
  (`scipy.signal.resample_poly` with `padtype="line"`, `soxr` / linear fallback), Pillow EXIF +
  neutral-gray alpha compositing in both `ingest.py` and `vision_geometry.py`, face-box sharpness
  scoring in `ingest.py`, skipping redundant audio/video demux by `src_kind`, accurate combined
  `pre_gain` + post-cut `gain_db` reporting (capped at `+20 dB` total), persisted voice ingest
  receipts across Workshop (new uploads + reopened `"In use"` clones) and Guided Creator
  (`web/js/voice_receipt.js`), `music_background` cooldown stamped only on non-`heard_nothing` LLM
  turns, and X-Ray wire-vision receipt (`W×H · N tok · passthrough/resized`).

### Verified Test Suite (at `a37282e`)
- **Python (`pytest`)**: `540/540` core sandbox tests (~30 s) + `33/33` CUDA/NVENC/Silero/YuNet/bench
  tests (**`573/573`** total, `0` failed, `0` skipped).
- **Browser JS (`bun test tests/js/`)**: **`50/50`** passing across 8 files (`179 expect()` calls,
  ~69 ms).
- **Total**: **`623/623`** passing.

### Verified Paired Live Benchmark (`heylook 2.0.417`, 3 repeats + barge-in, `dirk`)
Comparing `bench/results/2026-12-12-cb093cf-bench-before-app-split.json` (pre-split `app.py`)
against `bench/results/2026-12-12-77e0acf-bench-after-split-2ab-perf.json` (post-split +
EmbeddingGemma 2A/2B + Speed Wave 1):

| Metric | Before (`cb093cf`) | After (`77e0acf`) | Delta |
|---|---:|---:|---|
| `speech_end_to_first_frame_ms` (mean / p50 / p90) | 2435.3 / 2227.4 / 3420.6 ms | 2403.4 / 2219.7 / 3343.5 ms | -31.9 / -7.7 / -77.1 ms |
| `barge_in_to_last_old_frame_ms` (mean / p50 / p90) | 866.0 / 334.1 / 1929.2 ms | 485.6 / 296.3 / 1151.1 ms | **-44% mean** / -40% p90 |
| `barge_in_to_abort_ms` (mean / p50 / p90) | 771.0 / 423.1 / 1924.8 ms | 698.4 / 410.7 / 1400.5 ms | -72.6 / -12.4 / -524.3 ms |
| `e2e_turn_ms` (mean / p50) | 5792.0 / 5563.3 ms | 5492.8 / 4649.4 ms | -299.2 / -913.9 ms |

*(Note: Repeat 3 in the `77e0acf` run logged 2 barge-in `timeout` trials caused by an external LAN
client saturating `heylook` with another model (`503 model_overloaded`), not a `talking-head`
regression.)*

---

## 2. Live Rig & Empirical Overlay Summary

- **GPU box (Linux, RTX 4090 24 GiB)**: runs `talking-head-renderer` (FlashHead Lite, ~4.1 GiB
  VRAM) + `talking-head` orchestrator (local CUDA `embeddinggemma-2` vision + audio tower with
  ample VRAM headroom, ~16 GiB free when ComfyUI is unloaded). Local daemons are currently
  **stopped** (4090 idle, `23.7 GiB` free).
- **Mac box (`heylook v2.0.428`, Apple M2 Ultra)**: serves LLM (`Qwen4-35B-A3B-MLX-8bit-e4bit` +
  fused-MoE MTP drafter), ANE STT (`cohere-transcribe-2.0-nano_q8_ane`), Qwen3-TTS (`CustomVoice` +
  `Base` ICL with `v2.0.428` conditioned speaker embeddings held resident simultaneously without
  LLM eviction + `VoiceDesign`), and non-evicting Vision/Audio ANE failover (`embeddinggemma-2-ane`).
- **Latest `talking-head.tuned.toml` (gitignored, generated on `heylook v2.0.428`, `fp=05a293c82bc68296`)**:
  - LLM: `Qwen4-35B-A3B-MLX-8bit-e4bit` with `Qwen4-35B-A3B-MLX-8bit-mtp` (`warm_ttft_ms = 96.9 ms`,
    `69.5 tok/s`, `vision_ttft_ms = 463.5 ms`, `vision_followup_ttft_ms = 511.0 ms` with `1/2`
    cached images, `text_after_vision_ttft_ms = 123.2 ms` with `2/2` cached images,
    `thinking_penalty_ms = 200.6 ms`).
  - STT: `cohere-transcribe-2.0-nano_q8_ane`.
  - TTS: `Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16` (`tts_ttfa_ms = 140.5 ms`, `prefix_hit`, 8 prosody axes);
    local `talking-head.toml` sets `prefer_base_for_clones = true` and `subtalker_temperature = 0.75`.
  - Measured overrides: `[orchestrator] first_chunk_min_chars = 40`, `vision_max_edge = 672`.
  - Explicit keys in local `talking-head.toml` always take precedence over `talking-head.tuned.toml`
    and are never overwritten by `talking-head-tune`.

---

## 3. Guardrails & Reverted / Shelved Experiments

1. **No new local side-models** in Workshop uploads or `scripts/setup_4090.sh all` without
   explicit owner sign-off and a reproduced failure motivating them.
   - Grounding DINO (`portrait_detector.py`), Wespeaker (`speaker_check.py`), SAM 3.1, and local
     voice-isolator experiments were reverted/shelved by owner decision.
2. **Keep `system_prompt` byte-identical across turns** while settings are unchanged
   (`tests/test_prompt_prefix_stability.py`). Per-turn visual/vocal cues belong on the user turn.
3. **Path privacy**: keep all paths in tracked files, tests, bench JSONs, and commit messages
   repo-relative; never commit absolute home-directory paths, tilde shortcuts, env-var home paths,
   or personal full names.
4. **Do not modify local `talking-head.toml`** without explicit owner approval.

---

## 4. Next Priorities (Agreed 1–2–3 Roadmap + Hands-On Calibration)

1. **Step 1 — Ear-test live first (zero code):**
   - Start `heylookllm` (`v2.0.428`) on the Mac and `./run.sh start` on `vojo` (`a37282e`; `talking-head.tuned.toml` is already in sync at `fp=05a293c82bc68296`).
   - Record a **lively, naturally spoken 10–12 s clip** for `Clone` on `Base` ICL (vs. the earlier quiet mic-check clip), try existing **Dynamic Mood** (`dynamic_emotion_instruct`) on a built-in (`dirk`/`teacher`), test **Dumb AI**, and check the 8 audio probe margins (`sigh_yawn = 0.095`, `cough_sneeze = 0.08`, `music_background = 0.085`) and VLM `passthrough`/`resized` receipt in X-Ray.
2. **Step 2 — First small universal delivery win (~15 lines):**
   - **Chunk-1-fast / Chunk-2+-coherent** in `src/talking_head/chunking.py`: keep chunk 1 snappy (`first_chunk_min_chars = 40`) to mask LLM generation, then let chunks 2+ run cleanly to sentence end / ~180–220 chars so Qwen3-TTS holds natural pitch/cadence across the rest of the reply on every voice mode (`Base` ICL, `CustomVoice`, accented presets).
3. **Step 3 — Big acting leap for clones when ready (deferred per-clause `CustomVoice` `prosody_end`):**
   - **Optional turn-level Multi-clip Reference Acting on `Base` ICL:** allow 2–3 optional mood clips (`neutral`, `lively`, `quiet`) of the same speaker — ideally auto-sliced from a single 30–60 s recording/video via `embed_audio_windows` so both speaker identity and room acoustics match — kept hot in `heylook`'s 32-slot `PreparedVoiceCache` (`< 1 ms` switch) and selected turn-by-turn via Qwen4's `[mood]` tag (preserving character personality rather than hardcoding caller mirroring, never switching mid-sentence).
4. **Multimodal & Workshop hands-on calibrations** (see [`AGENTS.md`](../AGENTS.md) and
   [`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md)):
   - Collect labeled webcam photos and run `talking_head.orchestrator.probe_calibration` to
     calibrate the EmbeddingGemma 2 camera probe cutoffs in
     `src/talking_head/orchestrator/probes/default.json`.
   - Calibrate Workshop semantic portrait/voice ingest on real uploads before enabling
     `[vision] workshop_semantic_ingest`.
   - Verify phone video display-rotation handling on a real iPhone video upload.
5. **Optional later / deferred items:**
   - Timestamp-seeking for long 4K video portrait extraction in `ingest.py` and optional `.heic` support (`pillow-heif`).
   - Optional `app_presets.py` simplification using `heylook v2.0.419+` `POST /v1/presets/sync` + `external_key`.
   - Deferred perf candidates (`P5`, `P6`, `P8`, `P10`, `P11`): leave untouched unless live calls
     or traces show an actual bottleneck (see `FOUNDATION_PLAN.md`).

---

## 5. Quick Verification Commands

```bash
# Live stack health + TTS raw-PCM probe + tune overlay sync
.venv/bin/talking-head-check --config talking-head.toml --probe-tts

# Re-measure heylook + GPU and refresh talking-head.tuned.toml (when heylook is idle)
./run.sh tune

# Full browser JS test suite (~20 ms)
bun test tests/js/

# Full Python test suite
.venv/bin/python -m pytest -q -p no:cacheprovider

# Live end-to-end latency & barge-in benchmark (when heylook is idle)
.venv/bin/talking-head-bench --config talking-head.toml --character dirk --repeat 3 --barge-in --label <tag>
```
