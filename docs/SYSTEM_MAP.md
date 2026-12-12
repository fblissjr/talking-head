# How talking-head works today

last updated: 2026-12-12

This is the current-state reference: where each process runs, what each feature does and where
its code is, and how one conversational turn travels through the system. The open issues and
the plan for a durable core live in [`FOUNDATION_PLAN.md`](FOUNDATION_PLAN.md).

Pointers use `path::symbol` because symbols survive edits that move line numbers. Paths are
relative to `src/talking_head/` unless they start with `web/`, `tests/` or a top-level file.
Statements marked *(inferred)* come from reading code that no test or comment confirms.

## Topology

Three processes run on two machines. `./run.sh start` launches the first two together.

| Process | Runs on | Reached by | Config |
|---|---|---|---|
| Orchestrator (`talking-head`, FastAPI): browser UI, call logic, SQLite and blob store, WebRTC | GPU box | browser over the LAN | `talking-head.toml` `[orchestrator]`, `[storage]`; `config.py::AuthConfig` |
| Renderer (`talking-head-renderer`): FlashHead Lite face synthesis on the GPU | GPU box | orchestrator over a loopback WebSocket | `[renderer]` (`ws_url`, `backend`) |
| heylook: LLM, STT, TTS and the embeddings used by vision failover | Mac on the LAN | orchestrator over HTTPS | `[heylook]` `base_url`; `[stt]` and `[tts]` inherit it |

So every turn crosses three hops: browser and orchestrator (LAN), orchestrator and heylook (LAN,
HTTPS), and orchestrator and renderer (loopback). The latency work in the foundation plan is
organised by these hops.

`--mock` or `--in-process-renderer` replaces the renderer process with
`clients/renderer_client.py::InProcessRendererClient`, which wraps a backend directly. Tests
use that mode.

## Features

| Feature | What the user gets | Backend | Browser |
|---|---|---|---|
| Live call | Talk to a character that answers with a lip-synced face and voice | `orchestrator/call_session.py::CallSession`, `orchestrator/conversation.py::Conversation`, `orchestrator/call_registry.py::CallRegistry`, `orchestrator/turn_manager.py::TurnManager` | `web/js/call.js`, `web/js/main.js` |
| Turn endpointing and barge-in | The app hears when you have finished, lets you pause mid-thought, and lets you interrupt | `orchestrator/vad.py::TurnEndpointDetector` (Silero plus Smart Turn), `TurnManager.abort_active_turn` | `web/js/pcm-worklet.js` (WS mic only) |
| Room calibration and audio environments | Tune speech detection to the room, or pick headphones, speakers, noisy or hold-to-talk | `vad.py::calibrate_noise_floor`, `orchestrator/call_session.py::_AUDIO_ENV_PRESETS` | `call.js` |
| Media transport | WebRTC (H.264 over NVENC, Opus, browser echo cancellation), with a WebSocket fallback that schedules JPEG frames against an audio clock ("WS-PTS") | `transport/webrtc.py::MediaSyncBridge`, `WebRTCManager` | `web/js/webrtc.js`, `web/js/audio.js`, `web/pcm-player-worklet.js` |
| Characters (Workshop) | Create, edit, version, roll back, archive, import and export characters, with a portrait and a voice | `orchestrator/routes/characters.py`, `db/repository.py` | `web/js/workshop.js` |
| Guided creator | Answer multiple-choice questions written by the LLM and get a finished character | `orchestrator/guided_creator.py`, `/api/workshop/guided/*` in `orchestrator/routes/workshop.py` | `web/js/guided_creator.js` |
| Co-Creator draft | Describe a character idea and get a draft | `/api/workshop/draft` in `orchestrator/routes/workshop.py`, `ingest.py::parse_cocreator_tags` | `workshop.js` |
| Media ingest | Upload a video, image or audio file and get portrait candidates and a clean clip for voice cloning | `ingest.py` (YuNet finds the face; Hand framing below covers what it misses), `/api/ingest/media` in `orchestrator/routes/workshop.py` | `workshop.js`, `guided_creator.js` |
| Hand framing | Drag and zoom the portrait square yourself, over the uncut picture | the browser cuts the picture; `orchestrator/routes/characters.py` saves it with its crop record | `crop_dialog.js`, `crop_geometry.js` |
| Voice | Clone, design, audition, and per-character speed, pitch and effects | `orchestrator/routes/voices.py` (`/voice`, `/voice-design`, `/audition`), `audio_dsp.py::AudioDSPProcessor` | `workshop.js` |
| Expressive voice | Each reply opens with a mood tag, which changes the voice's prosody or style text | `prompts.py::MoodPrefixParser`, `compose_tts_prosody`, `TurnManager.effective_tts_instruct` | `xray.js` (the `dynamic_emotion_instruct` toggle) |
| Paralinguistic & audio vocal cues | The character notices whispering, speed, animation, laughter, frustration, sadness or excitement in the caller's voice | `orchestrator/paralinguistic_voice.py::ParalinguisticVoiceObserver`, `orchestrator/decisions_audio.py::DecisionsAudioObserver` (EmbeddingGemma 2 audio tower on local CUDA with Mac CoreAI ANE failover, overlapped with STT) | `main.js` (`voice_cues`) |
| Webcam vision | The character sees the caller cheaply, mentions what changes, and routes visual/motion deixis semantically for sharper stills or short clips | `orchestrator/decisions_vision.py::DecisionsVisionObserver` (probes + semantic deixis), `vision_observer.py::SmartVisionObserver` (fallback), `vision_geometry.py` | `call.js` (`webcam_frame`, vision modes), `xray.js` |
| Show & Tell | Send one high-detail still on demand | `show_and_tell` handler in `orchestrator/call_session.py::CallSession` | `call.js` |
| Proactive turns | The character speaks unprompted when the scene changes; the model may answer with a pass token to stay silent | `TurnManager.start_proactive_vision_turn`, `prompts.py::build_proactive_cue` | none |
| Avatar awareness | The character knows what its own portrait looks like ("mirror") | `/mirror` in `orchestrator/routes/workshop.py`, `prompts.py::AVATAR_APPEARANCE_HEADER` | `workshop.js` |
| Memories ("dreams") | After a conversation (even unsaved), or on request, the character keeps durable facts about this caller; clicking Forget permanently deletes them | `orchestrator/dreamer.py::MemoryDreamer`; `/api/characters/{id}/dream` and `DELETE /api/memories/{id}` in `orchestrator/routes/history.py` | `workshop.js` |
| Conversation privacy | Conversations stay ephemeral in RAM by default (opt in via **Save chat** or `[storage] save_conversations`); saved conversations can be deleted per-session or in bulk with `PRAGMA secure_delete = ON`; webcam images, audio, and video are never saved | `orchestrator/conversation.py::Conversation`, `orchestrator/call_session.py::CallSession`; `GET/DELETE /api/sessions` and `DELETE /api/sessions/{id}` in `orchestrator/routes/history.py`; `db/database.py` | `call.js`, `workshop.js`, `xray.js` |
| Dumb AI mode | A call-wide comedy preset that makes any character clueless and gullible, in what it says and how it sounds | `prompts.py::DUMB_AI_MODE_RULES` and `DUMB_VOICE_PROSODY` / `DUMB_VOICE_INSTRUCT`; sampler changes in `TurnManager._run_turn`; voice layer in `TurnManager.effective_tts_prosody` and `effective_tts_instruct` | `call.js`, `xray.js`, `workshop.js` |
| Banter | Two characters talk to each other for a few rounds while the caller watches | `banter_turn` handler and `_run_banter_relay` in `orchestrator/call_session.py::CallSession` | `call.js` |
| Soundboard | Play a sound effect; the character can react to it | `soundboard_sfx` handler, `prompts.py::build_sfx_cue` | `web/js/soundboard.js` |
| Clip recorder | Save a highlight clip of the call, entirely in the browser | none | `web/js/recorder.js` |
| X-Ray lab | Latency waterfall, live model, sampler and prosody controls, telemetry history | `set_config` handler, `/api/telemetry/turns`, `/api/tune` | `web/js/xray.js` |
| Runtime tuning | Measure the live stack and write a tuned config overlay | `tuner.py` (`talking-head-tune`), `POST /api/tune` in `orchestrator/routes/system.py` | `xray.js` |
| heylook preset sync | The app's internal prompts can be edited in heylook's preset UI | `orchestrator/app_presets.py::AppPresetRegistry` | `xray.js` |
| Profiles and SSO | Family profiles with no login, or identity from a trusted SSO proxy | `auth.py::RequestAuthResolver` | `main.js`, `api.js` |
| Diagnostics | `talking-head-check` checks every dependency; `talking-head-characters` exports and imports | `doctor.py`, `characters_cli.py` | none |

The database schema is in `db/migrations/*.sql`, applied in order by `db/database.py`.

## Where the orchestrator's HTTP side lives

`orchestrator/app.py::create_orchestrator_app` builds every shared object, puts them on
`orchestrator/services/__init__.py::AppServices`, and keeps the lifespan, the auth middleware,
the index routes and `ws_session`.

- `orchestrator/routes/`: the HTTP routes, one module per area, each with
  `register(app, services)`. Request bodies are in `routes/schemas.py`.
- `orchestrator/services/`: helpers shared by routes and the live call (access, live
  sessions, model support, voices, character loading, preset links). Each module's
  `build(services)` returns its functions.
- `orchestrator/uploads.py`: decoding and size limits for media a browser sends.

## Anatomy of one call

`orchestrator/app.py::ws_session` authenticates the WebSocket and delegates to
`orchestrator/call_session.py::CallSession` (exposed for tests and routes via
`app.state.calls` and `app.state.services`). Inside it:

- **Character:** `_load_character` (`orchestrator/services/characters.py`) resolves a database character or a built-in
  into a `LoadedCharacter`. `CallSession._apply_character` puts it on the call: persona, voice, portrait
  and settings.
- **Conversation:** `orchestrator/conversation.py::Conversation` owns the SQLite session row,
  RAM ephemeral buffer, mid-call opt-in flush, turn numbering reset, and end-of-call memory pass.
  A different character, "New conversation", or disconnect closes the conversation row, runs the
  memory pass for the character being left, and starts a fresh history and row.
- **In-call changes:** `orchestrator/call_settings.py::resolve_call_settings` combines the
  character as loaded (`_base_load`), the call-wide modes (`CallModes`, dumb mode) and the
  caller's tweaks (`CallOverrides`). Every change re-resolves from that base
  (`_refresh_settings`). A switch clears the tweaks; a reload of the same character and "New
  conversation" keep them; modes survive all three.
- **Shared registry:** `orchestrator/call_registry.py::CallRegistry` replaces the old untyped
  `active_sessions` dict with explicit methods (`any_busy`, `broadcast`, `sync_character`,
  `rotate_deleted`, `apply_tuned_knobs`, `collect_ephemeral_turns`, `active_db_session_ids`,
  `on_memories_changed`).

## One turn, end to end

The stages below run from "the caller stops speaking" to "the first frame reaches the browser".
"Overlapped" means the stage runs while others proceed.

| Stage | Code | Order | Hop | Measured by (`protocol.py::TurnMetrics`) |
|---|---|---|---|---|
| Mic in (WebRTC Opus, or WS `audio_pcm`) | `transport/webrtc.py` (`_consume_mic`), `call_session.py` (`process_mic_pcm16`) | continuous | LAN | nothing |
| End-of-turn detection (Silero, then Smart Turn after the silence window) | `vad.py::TurnEndpointDetector.push_pcm16` | sequential gate | in process (on the event loop) | `vad_endpoint_ms` (the trailing silence it waited, in audio time; before `_turn_t0`) |
| Turn start: abort any dream, abort a busy turn, start `_run_turn` | `TurnManager.start_audio_turn` | sequential | LAN for aborts | nothing (before `_turn_t0`) |
| Vision choice for this turn (camera on) | `DecisionsVisionObserver.inspect_turn` + `classify_deixis` | sequential, before STT | in process, or LAN with the heylook embedder | `vision_media_tier`, `vision_attached` |
| System prompt and memories | `prompts.py::build_system_prompt`, `call_session.py::_memories_for_turn` (cached per `Repository.memories_revision`) | sequential | in process (cached; SQLite only on revision bump) | nothing |
| Cache prewarm at call start & mid-call prompt changes | `TurnManager.schedule_system_prewarm`, `HeylookMessagesClient.warm_cache` | background | LAN | nothing |
| Speculative warm & audio vocal probes | `TurnManager._run_turn` (warm task + `DecisionsAudioObserver.observe_utterance` on 4090 CUDA / ANE failover) | overlapped with STT | LAN (warm) + local GPU (audio probes) | `notes["speculative_warm"]`, `vocal_cues` |
| Speech to text (whole utterance, not streamed) | `clients/stt.py::HTTPSTTClient.transcribe` | sequential | LAN | `stt_ms` |
| LLM first token | `HeylookMessagesClient.stream_turn`, `build_messages_payload` | sequential until the first token | LAN | `llm_ttft_ms` (from `llm_t0`, not `_turn_t0`) |
| Mood tag, clause chunking | `prompts.py::MoodPrefixParser`, `chunking.py::SpeechChunker` | overlapped | in process | `chunking_enabled` |
| Text to speech, one clause at a time | `turn_manager.py` (`tts_and_render_worker`, `_tts_target`), `clients/tts.py::HTTPTTSClient.synthesize_stream` | pipelined with the LLM, serial across clauses | LAN | `tts_first_audio_ms`, `tts_voice_cache` |
| Speed, pitch and effects | `audio_dsp.py::AudioDSPProcessor` (one graph per turn) | inline | in process | inside `tts_first_audio_ms` |
| Audio to renderer, frames back | `clients/renderer_client.py`, `renderer/server.py::_handle_request`, `renderer/flashhead_backend.py::FlashHeadLiteBackend.render_audio_chunk` (JPEG encoding outside `_gpu_lock`) | overlapped; the first frame waits for one full FlashHead audio slice | loopback | `renderer_first_frame_ms`, `renderer_avg_frame_ms` |
| Delivery (WebRTC encode, or WS-PTS) | `MediaSyncBridge.push_frame`, `AvatarVideoTrack.recv` | overlapped | LAN | `delivery_first_frame_ms` (WebRTC: pulled by the video track; WS-PTS: sent), `delivery_playback_end_ms` (WebRTC: last speech audio sent) |
| Display and playback in the browser | `web/js/audio.js` (`pumpVideoQueue`), `web/js/turn_timing.js` | overlapped | LAN back (`client_turn_timing`) | WS-PTS: `client_first_frame_ms`, `client_playback_end_ms`; WebRTC: `client_rtc_audio_jitter_ms`, `client_rtc_video_jitter_ms` |
| Barge-in | `TurnManager.abort_active_turn` (`bridge.abort()` + `turn_aborted` + `renderer.abort()` before heylook HTTP cancels) | sequential chain | all three | `aborted` |

What the metrics do and do not cover:

- The `e2e_*`, `tts_first_audio_ms` and `renderer_first_frame_ms` fields are timed from
  `_turn_t0`, set at the start of `TurnManager._run_turn`. `llm_ttft_ms` is timed from
  `llm_t0`, which comes after STT and the warm wait.
- `e2e_first_frame_ms` is stamped when the *orchestrator* receives the first spoken frame, not
  when the browser shows it. `e2e_turn_ms` ends when all audio is handed to the renderer, not
  when playback ends.
- The delivery and `client_*` fields can arrive after the turn is saved; they are written
  to the stored row then (`TurnManager._set_turn_metric`, `Repository.update_turn_delivery`),
  first value wins. Browser times are sent as offsets from its receipt of `turn_start` and
  stored from `_turn_t0`; the one-way LAN delay between the two clocks is not included.
- Nothing measures mic transport. On WebRTC the browser can't tell which video frame starts
  a reply, so it reports jitter-buffer delay instead of display time.
- `/api/telemetry/turns` (`db/repository.py::summarize_turns`), the export script and the
  bench share `telemetry.py::latency_summary`: mean, p50 and p90 per field.
- `talking-head-bench` (`bench.py`) replays recorded utterances into a live call over the
  WS-PTS path and times the caller's wait from the end of their speech, plus barge-in. It
  writes `bench/results/<date>-<commit>-bench-<label>.json`.

## What stays warm, and for how long

- **Per process:**
  - one pooled HTTP/2 client to heylook (`clients/heylook.py::build_http_async_client`);
    STT and TTS share it only when their base URL and headers match exactly
    (`shared_client_for`);
  - the VAD ONNX sessions (`vad.py::load_shared_vad_sessions`);
  - the decoded idle-clip cache (`turn_manager.py::_DECODED_IDLE_CLIP_CACHE`);
  - model metadata;
  - the NVENC probe.
- **Per call:** the renderer WebSocket, `TurnManager`, the end-of-turn detector,
  `MediaSyncBridge`, the vision observer, the cached memory facts (`Repository.memories_revision`),
  and the WebRTC peer connection.
- **Per turn** (candidates still open in the foundation plan, section P):
  - full re-serialisation of history and retained media into every request (P11).

## Status of the other docs

| Doc | Status | Main drift from the code |
|---|---|---|
| `README.md` | current, with gaps | Doesn't mention `./run.sh`. "Browser AudioWorklet streams PCM16" is only the fallback; with WebRTC the mic goes over Opus. The route list is incomplete. |
| `docs/MASTER_ARCHITECTURE.md` | mixed | Names plugin interfaces that don't exist (`ConversationEngine`, `CascadeEngine`, `TurnDetector`). The real ones are `interfaces.py::VisionObserver` and `renderer/base.py::AvatarBackend`. Omits the `app_preset_seeds` and `guided_sessions` tables. |
| `docs/ARCHITECTURE.md` | historical | Describes the orchestrator on the Mac and the renderer over the LAN. Both now run on the GPU box. |
| `docs/NEXT_STEPS.md` | historical | Assumes a local heylook and the `openai_compat` audio path. Cites `talking-head-tune --probe-tts`, which is a `talking-head-check` flag. |
| `docs/WEBRTC_DESIGN.md` | historical | Cites `web/app.js`, which no longer exists. Puts the peer connection on the renderer; it terminates in the orchestrator. |
| `docs/HEYLOOK_AUDIO_SPEC.md`, `docs/HEYLOOK_SESSION_HANDOFF.md` | historical | Plans for heylook audio, which has since landed upstream. |
