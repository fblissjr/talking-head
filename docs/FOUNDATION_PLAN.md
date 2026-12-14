# Open issues and the plan for a durable core

last updated: 2026-12-14

This doc tracks the remaining open engineering items, architectural invariants, and deferred
performance candidates for `talking-head`. For how the system works today, see
[`SYSTEM_MAP.md`](SYSTEM_MAP.md).

Pointers use `path::symbol`, relative to `src/talking_head/` unless noted.

## Goals and non-negotiables

1. **A turn is never slower than today, and quality is never traded for speed.**
   - Every refactor or speed change is checked against a recorded `talking-head-bench`
     baseline on the same `heylook` version before landing.
   - Speed wins come from overlapping work, hoisting work out of the turn, or avoiding repeated
     work — never from smaller models, fewer vision tokens, looser end-of-turn detection, or
     lower video quality.
2. **One owner per concept:** settings (`call_settings.py`), voice, face (`RenderConnection`),
   conversation boundary (`Conversation`), and character identity.
3. **Failures are visible:** background tasks use `background.py::spawn` or `ThrottledWarning`
   so nothing dies silently.
4. **The call is testable without a browser or GPU** via `app.state.calls` / `app.state.services`
   and explicit constructors, not by digging through closures.

---

## Completed Foundation Work

| Area | Summary | Commits / Benchmarks |
|---|---|---|
| Core call & character switching | Fresh history per character switch, one conversation/memory pass per character, renderer face isolation, live-tweak survival, `storage.js` allowlist | `9315d77`, `0bfe350`, `e6871e2`, `b3665ca`, `24549db`, `76fc083`, `76dd642` |
| Step 1 — Safety net | `pytest-timeout` (T1), byte-stable system-prompt test, telemetry export script | `7bc0cad` (`bench/results/2026-12-11-7bc0cad-baseline.json`) |
| Step 2 — Settings layers | `orchestrator/call_settings.py`, dumb mode LLM + voice layer (B1–B3, B5, S2, S3); B6–B8, F1–F6 (`background.py::spawn` + `ThrottledWarning`); browser JS tests (`bun test tests/js/`, T4) | `tests/test_call_settings.py`, `tests/test_background_failures.py`, `tests/js/` |
| Step 2b — Measurement & B9/B10 | Delivery & browser timings (`006_delivery_metrics.sql`, `web/js/turn_timing.js`, P13), `talking-head-bench`, adaptive barge-in lookback (B9/B10); P3 & P14 investigated and closed as no-change | `fe48098`, `112d6fc`, `72672c2` (`bench/results/2026-12-12-72672c2-bench-after-b9b10.json`) |
| Step 3 — Renderer | `renderer/connection.py::RenderConnection` shared by server & in-process client, per-call required face keys (S4, S5); MuseTalk 1.5 retired | `tests/test_render_connection.py` |
| Step 4 — `CallSession` & Route Split | HTTP routes in `orchestrator/routes/`, shared helpers in `orchestrator/services/`, typed `CallRegistry`, `Conversation`, and `CallSession` (S1, S8, T2); `app.py` shrunk from 2,407 to 637 lines (632 after Step 5/6 cleanup) | `904a5ae`, `77e0acf` (`tests/test_call_registry_and_conversation.py`) |
| EmbeddingGemma 2 Phase 2A & 2B | Semantic visual/motion deixis probes (`decisions_vision.py`); live audio vocal cues (`decisions_audio.py`) running on RTX 4090 CUDA audio tower (~70 ms, hidden inside STT) with Mac CoreAI ANE failover | `ffd1f96`, `0f48aa1`, `79e273e` |
| Speed Wave 1 & B11 | P9 (`warm_cache` marks model warm), P2 (warm/live thinking parity), P1 (mid-call re-warm), P7 (WS-PTS barge-in emit/abort before HTTP cancels — cut `barge_in_to_last_old_frame_ms` mean 44%: `866.0 -> 485.6 ms`, p90 `1929 -> 1151 ms`), B11 (`client_playback_end_ms` gate snap), P12 (turn-level DSP + `Repository.memories_revision` cache), P4 (FlashHead JPEG/crop outside `_gpu_lock`) | `f2f6786`, `f6ba9df`, `25112f9`, `77e0acf`; paired `heylook 2.0.417` bench: `bench/results/2026-12-12-cb093cf-bench-before-app-split.json` vs `2026-12-12-77e0acf-bench-after-split-2ab-perf.json` |
| Tuner & Config Overlay Audit | Fixed multi-turn retained-image vision APC probe, 16:9 `/image-plan` (`vision_max_edge=672`), pooled HTTP/2 TTS TTFA probe, `model = ""` handling, tier-scoped `config.tts.model` matching, Layer 1 legacy default override, cold-model `talking-head-check` sync | `1671e61`, `20f04cc` (`tests/test_tuner_audit_fixes.py`) |
| Step 6 — Dead Code & Duplication (`D`) | Removed dead symbols (`observe_frame`, `DEFAULT_PROSODY_AXES`, `estimate_vision_tokens`, `doctor.py` `"auto"`), unused endpoints/handlers (`ptt_audio`, `/api/workshop/mirror`, `GET /api/workshop/guided/{id}`, `POST /api/characters/{id}/export`), collapsed 6 duplications, fixed stale docstrings; pruned 6 obsolete docs | `f8b61f0`, `a251701` |
| Step 5 — Contracts & Reliability | Expanded `LLMClient` protocol with 5 capability flags + `cached_model_infos()` removing all 41 `isinstance(HeylookMessagesClient)` checks (S6); unified character IDs to DB `id` with one-time `localStorage` slug fallback (S7); added `WebSocketRendererClient` auto-reconnect with face-config replay on both abrupt drops and graceful `1000/1001` closes (F4); used `auto_dream_on_close` as the sole dream gate (`with_mock_mode()` defaults it to `False`, T3) | `1aa3db1`, `c4a84ca`, `33d02ff`, `022554f` |
| Round 2 & Hardening (`200`/`201`) | Clean-slate v2 SQLite schema (`200_v2_schema.sql`, `201_index_cleanup.sql`) + `POST /v1/presets/sync`, unified expressive `CustomVoice` delivery (`tts_delivery.py`), uncapped history + single SQLite ephemeral lifecycle, version cap/pruning, Studio fixes, Admin SQL console (`db/admin_sql.py`), security/lifecycle hardening (`9c1b920`), and dead-code/duplication cleanup (`4355449`) | `b9add32`..`4355449` (`tests/test_round2_hardening.py`) |

---

## Remaining Open Backlog

All planned structural foundation steps (Steps 1–6), EmbeddingGemma 2 Phases 2A/2B, Speed Wave 1, and the tuner/overlay audit are complete. Only measured-need performance candidates and hands-on product calibrations remain.

### Deferred Performance Candidates (Only If Measured Traces Warrant)

| # | Finding | When to act | Pointer |
|---|---|---|---|
| P5 | WebRTC loopback JPEG encode -> decode -> YUV round trip | Only if traces show WebRTC encode/decode CPU or loop stalls | `transport/webrtc.py::MediaSyncBridge`, `renderer/` |
| P6 | Silero / Smart Turn inference & WebRTC frame work on event loop | Only if event-loop stalls show up in live telemetry | `orchestrator/vad.py`, `transport/webrtc.py` |
| P8 | All WS emits share one send lock (`llm_text` + WS-PTS frames) | Only if slow LAN browsers back-pressure TTS/LLM | `orchestrator/call_session.py::CallSession.emit` |
| P10 | HTTPS keep-alive expiry during long pauses pays a fresh TCP/TLS handshake | Low priority; add keepalive ping if first-turn-after-idle matters | `clients/heylook.py::build_http_async_client` |
| P11 | History & retained media re-serialised over LAN every turn | Needs upstream `heylook` content-addressed media ref support | `clients/heylook.py::build_messages_payload` |

---

## Latency Invariants (Never Break)

1. **The system prompt is byte-identical across turns** while settings are unchanged (`tests/test_prompt_prefix_stability.py`). Warm and live paths share `TurnManager._build_prompt_bundle()`.
2. **Conversation history stays uncapped in Python** (leaving context-window management to `heylook`) while camera frames remain bounded by `[vision].max_retained_media_turns = 2`. Cue lines stay on the user message, never the system prompt.
3. **One pooled HTTP/2 client per process** (`clients/heylook.py::build_http_async_client`); STT and TTS share it when endpoint/headers match.
4. **VAD ONNX sessions and the decoded idle-clip cache stay process-wide.**
5. **Fire-and-forget stays fire-and-forget:** prewarm, speculative warm, idle-clip decode, vision worker, memory pass, and caption clock never block the turn path.
6. **`bridge.abort()`, `turn_aborted`, and `renderer.abort()` run before heylook HTTP cancels.**
7. **`_turn_t0` and `llm_t0` semantics stay stable** so `bench/results/*.json` stays comparable across commits.
8. **NVENC stays the WebRTC H.264 encoder**, and FlashHead `torch.compile` warmup keeps chunk shapes warm with JPEG encoding outside `_gpu_lock`.
9. **TTS style text is either the character's own or blank** — per-turn mood and mode changes go through prosody to keep `heylook`'s TTS prefix cache hot.

---

## Remaining Owner / Product Decisions

1. **B4 (which turns feed memories)**: recommendation stands — keep banter and proactive turns excluded (only normal caller turns extract durable caller facts).
2. **Camera probe calibration**: collect labeled webcam photos and run `probe_calibration` (instructions in `AGENTS.md`).
