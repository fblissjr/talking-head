// Server-to-browser WebSocket message dispatch extracted from `main.js` so message ordering
// and state transitions can be tested directly under `bun test` without a browser DOM.

export function formatVisionMediaMeta(meta) {
  if (!meta || typeof meta !== "object") return "";
  const w = Number(meta.width);
  const h = Number(meta.height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return "";
  const frames = Number(meta.frames);
  const dim = Number.isFinite(frames) && frames > 1 ? `${w}×${h} ×${frames}` : `${w}×${h}`;
  const parts = [dim];
  const tok = Number(meta.est_tokens);
  if (Number.isFinite(tok) && tok > 0) parts.push(`${tok} tok`);
  if (meta.passthrough === true) {
    parts.push("passthrough");
  } else if (meta.passthrough === false) {
    parts.push(meta.resized === false ? "re-encoded" : "resized");
  }
  return parts.join(" · ");
}

export function createMessageRouter({
  state,
  els,
  audioCtrl,
  getTurnTiming,
  getCallCtrl,
  getXrayCtrl,
  getWebrtcCtrl,
  sendJson,
  setStored,
  setCaption,
  showCallNotice,
  renderBackendPills,
  noteMissingPortrait,
  createElement = (tag) => document.createElement(tag),
}) {
  return function handleMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    const turnTiming = getTurnTiming?.() || null;
    const callCtrl = getCallCtrl();
    const xrayCtrl = getXrayCtrl();
    const webrtcCtrl = getWebrtcCtrl();

    switch (msg.type) {
      case "session_ready": {
        state.sessionId = msg.session_id || null;
        state.conversationId = msg.conversation_id || msg.session_id || null;
        state.activeCharacterId = msg.character_id || msg.persona?.id || "";
        state.banterActive = false;
        if (state.activeCharacterId) setStored("active_character", state.activeCharacterId);
        state.activePersona = msg.persona || null;
        const resumed = !!msg.resumed;
        const resumedTurns = Number(msg.resumed_turns || 0);
        state.conversationHasTurns = resumed && resumedTurns > 0;
        state.webrtcVideoEncoder = msg.webrtc_video_encoder || "";
        renderBackendPills(msg.backends);
        xrayCtrl.applyConfigToControls(msg, { forceInputs: true });
        callCtrl.renderCastStrip(state.latestCharacters, state.activeCharacterId);
        callCtrl.renderPersonaWelcome(state.activePersona, { hasHistory: state.conversationHasTurns });
        noteMissingPortrait();
        els.controlsStatus.textContent = msg.loading_model
          ? `loading ${msg.loading_model}...`
          : "changes apply next turn";
        xrayCtrl.logEvent(
          `${resumed ? "Session resumed" : "Session ready"} (${msg.persona.name}${msg.model ? ` · ${msg.model}` : ""}${resumed ? ` · ${resumedTurns} turns` : ""})`
        );
        state.webrtcSupportedOnServer = !!msg.webrtc_available;
        const activeMic = !callCtrl.hasMicNode() ? (callCtrl.getActiveMicMedia?.() || {}) : {};
        if (state.webrtcSupportedOnServer && state.sessionId) {
          const rtcOpts = {
            userInteracted: state.userInteracted,
            micNodeActive: callCtrl.hasMicNode(),
          };
          if (activeMic.micTrack) {
            rtcOpts.micTrack = activeMic.micTrack;
            rtcOpts.micMediaStream = activeMic.micMediaStream || null;
          }
          Promise.resolve(webrtcCtrl.startWebRTC(state.sessionId, rtcOpts)).then((ok) => {
            if (ok === false && !callCtrl.hasMicNode() && activeMic.micTrack) {
              callCtrl.ensureMicTransportFallback?.();
            }
          });
        } else if (activeMic.micTrack && !callCtrl.hasMicNode()) {
          callCtrl.ensureMicTransportFallback?.();
        }
        // Sync local audio_env preset only when user has explicitly chosen one
        if (callCtrl.hasStoredAudioEnv()) {
          sendJson({ type: "set_config", audio_env: callCtrl.getAudioEnv() });
        } else if (msg.audio_env) {
          callCtrl.applyAudioEnvUi(msg.audio_env);
        }
        if (callCtrl.isWebcamActive()) {
          const vMode = callCtrl.getVisionMode();
          sendJson({ type: "set_config", vision_enabled: vMode !== "off", vision_mode: vMode });
        }
        break;
      }

      case "model_loading":
        els.controlsStatus.textContent = `loading ${msg.model}...`;
        xrayCtrl.logEvent(`Loading ${msg.kind || "model"} ${msg.model} on heylook...`);
        break;

      case "model_ready":
        els.controlsStatus.textContent = "changes apply next turn";
        if (msg.vision_max_edge) xrayCtrl.setVisionMaxEdge(msg.vision_max_edge);
        xrayCtrl.updateVisionGeometry(msg);
        callCtrl.refreshWebcamTimer();
        xrayCtrl.logEvent(
          `${msg.kind === "tts" ? "TTS" : "Model"} ready: ${msg.model} (${msg.loaded_now ? `${msg.elapsed_ms} ms` : "resident"})`
        );
        xrayCtrl.refreshModelsCatalog();
        break;

      case "vision_cues":
        callCtrl.renderVisionCues(msg);
        xrayCtrl.renderVisionDecisions(msg);
        break;

      case "config_updated": {
        const incomingId = msg.character_id || msg.persona?.id || "";
        const nextId = incomingId || state.activeCharacterId;
        const personaChanged = !!(incomingId && incomingId !== state.activeCharacterId);
        state.activeCharacterId = nextId;
        if (msg.conversation_id) state.conversationId = msg.conversation_id;
        if (state.activeCharacterId && !state.banterActive) {
          setStored("active_character", state.activeCharacterId);
        }
        if (msg.persona) state.activePersona = msg.persona;
        if (personaChanged) state.conversationHasTurns = false;
        xrayCtrl.applyConfigToControls(msg);
        if (
          msg.tts_voice &&
          els.ttsVoiceSelect &&
          ![...els.ttsVoiceSelect.options].some((o) => o.value === msg.tts_voice)
        ) {
          xrayCtrl.refreshModelsCatalog();
        }
        if (msg.audio_env) callCtrl.applyAudioEnvUi(msg.audio_env);
        callCtrl.renderCastStrip(state.latestCharacters, state.activeCharacterId);
        callCtrl.renderPersonaWelcome(state.activePersona, {
          hasHistory: state.conversationHasTurns,
        });
        noteMissingPortrait();
        xrayCtrl.logEvent(
          `Config updated: persona=${msg.persona.id}, voice=${msg.tts_voice || "default"}, env=${msg.audio_env || "speakers"}`
        );
        break;
      }

      case "frame_stats":
        els.videoStats.textContent = msg.is_idle
          ? `idle · ${msg.backend} (WebRTC)`
          : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps · WebRTC)`;
        break;

      case "frame":
        audioCtrl.handleWsFrame(msg, state.activeTurnId);
        break;

      case "vad_rms": {
        const pct = Math.min(100, (msg.rms / 0.08) * 100);
        els.rmsFill.style.width = `${pct.toFixed(1)}%`;
        callCtrl.onMicLevel(msg.rms);
        break;
      }

      case "vad_speech_start":
        audioCtrl.setDuckGain(1.0);
        callCtrl.pushWebcamFrame({ force: true });
        xrayCtrl.logEvent(`VAD speech_start (rms=${msg.rms})`);
        break;

      case "soft_duck":
        audioCtrl.setDuckGain(msg.gain ?? 0.22);
        xrayCtrl.logEvent(`Soft-duck active (rms=${msg.rms})`);
        break;

      case "soft_duck_release":
        audioCtrl.setDuckGain(1.0);
        xrayCtrl.logEvent(`Soft-duck released (rms=${msg.rms})`);
        break;

      case "room_calibrated":
        xrayCtrl.logEvent(
          `Room calibrated: ${msg.ambient_db} dB · rms_thresh=${msg.rms_threshold} · barge_mult=${msg.barge_in_rms_multiplier}`
        );
        callCtrl.onRoomCalibrated(msg);
        break;

      case "vad_turn_incomplete":
        xrayCtrl.logEvent(`Smart Turn held pause (p=${msg.smart_turn_prob ?? "--"})`);
        break;

      case "vad_utterance_ready":
        callCtrl.pushWebcamFrame({ force: true });
        xrayCtrl.logEvent(`VAD utterance_ready (${msg.duration_ms} ms)`);
        break;

      case "turn_start": {
        const isProactive = msg.trigger_kind === "proactive_vision";
        state.proactivePendingText = isProactive;
        state.activeTurnId = msg.turn_id;
        turnTiming?.onTurnStart(msg.turn_id);
        els.turnIdLabel.textContent = `turn: ${msg.turn_id}`;
        els.wireStt.textContent = isProactive ? "[Proactive visual check...]" : "Transcribing...";
        if (!isProactive) {
          state.conversationHasTurns = true;
          callCtrl.renderPersonaWelcome(null, { hasHistory: true });
          audioCtrl.resetAudioQueue();
          audioCtrl.setTurnInFlight(true);
          state.clauseCount = 0;
          els.wireThinking.textContent = msg.thinking_enabled ? "" : "(disabled)";
          els.wireSpoken.textContent = "";
          els.clauseList.innerHTML = "";
          els.chipClauses.textContent = "0";
          if (els.chipMood) els.chipMood.textContent = "--";
        }
        const renderVisionPreview = (previewB64, mediaMeta) => {
          if (previewB64) {
            els.wireVisionImg.src = `data:image/jpeg;base64,${previewB64}`;
            els.wireVisionImg.classList.remove("hidden");
            if (els.wireVisionMeta) {
              const label = formatVisionMediaMeta(mediaMeta);
              els.wireVisionMeta.textContent = label;
              if (label) els.wireVisionMeta.classList.remove("hidden");
              else els.wireVisionMeta.classList.add("hidden");
            }
          } else {
            els.wireVisionImg.classList.add("hidden");
            if (els.wireVisionMeta) {
              els.wireVisionMeta.textContent = "";
              els.wireVisionMeta.classList.add("hidden");
            }
          }
        };
        renderVisionPreview(msg.vision_preview_b64, msg.vision_media_meta);
        xrayCtrl.updateMetrics({ vision_media_tier: msg.vision_media_tier });
        xrayCtrl.logEvent(
          `turn_start ${msg.turn_id} (${msg.trigger_kind || "turn"}${msg.vision_media_tier && msg.vision_media_tier !== "none" ? ", " + msg.vision_media_tier : ""}${msg.vision_reason ? ", " + msg.vision_reason : ""})`
        );
        break;
      }

      case "vision_passed":
        state.proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        if (state.activeTurnId === msg.turn_id) state.activeTurnId = null;
        els.turnIdLabel.textContent = `pass: ${msg.turn_id}`;
        els.wireStt.textContent = `[PASS] (${msg.reason || "silent"})`;
        xrayCtrl.updateMetrics(msg.metrics);
        xrayCtrl.logEvent(`Proactive check [PASS] (${msg.reason || "silent"})`);
        break;

      case "stt_result": {
        const vCues =
          Array.isArray(msg.voice_cues) && msg.voice_cues.length
            ? ` · voice: ${msg.voice_cues.join(", ")}`
            : "";
        els.wireStt.textContent = `${msg.text}  [${msg.backend}/${msg.model} · ${msg.latency_ms} ms${vCues}]`;
        if (msg.vision_preview_b64) {
          els.wireVisionImg.src = `data:image/jpeg;base64,${msg.vision_preview_b64}`;
          els.wireVisionImg.classList.remove("hidden");
          if (els.wireVisionMeta) {
            const label = formatVisionMediaMeta(msg.vision_media_meta);
            els.wireVisionMeta.textContent = label;
            if (label) els.wireVisionMeta.classList.remove("hidden");
            else els.wireVisionMeta.classList.add("hidden");
          }
          if (msg.vision_media_tier) {
            xrayCtrl.updateMetrics({ vision_media_tier: msg.vision_media_tier });
          }
        }
        xrayCtrl.updateCallerAcoustics(msg);
        xrayCtrl.logEvent(`STT (${msg.latency_ms} ms): "${msg.text}"${vCues}`);
        break;
      }

      case "llm_thinking":
        els.wireThinking.textContent += msg.delta;
        break;

      case "llm_text":
        if (state.proactivePendingText) {
          state.proactivePendingText = false;
          state.conversationHasTurns = true;
          callCtrl.renderPersonaWelcome(null, { hasHistory: true });
          audioCtrl.resetAudioQueue();
          audioCtrl.setTurnInFlight(true);
          state.clauseCount = 0;
          els.wireSpoken.textContent = "";
          els.clauseList.innerHTML = "";
          els.chipClauses.textContent = "0";
          if (els.chipMood) els.chipMood.textContent = "--";
        }
        // The X-Ray pane shows text as the model writes it. The caption over the portrait is
        // driven by playback instead (caption_cue / caption_show below), so it never runs
        // ahead of the voice.
        els.wireSpoken.textContent += msg.delta;
        break;

      case "caption_cue":
        if (msg.turn_id === state.activeTurnId) {
          audioCtrl.addCaptionCue(msg.turn_id, msg.start_ms, msg.text);
        }
        break;

      case "caption_end":
        if (msg.turn_id === state.activeTurnId) audioCtrl.setCaptionEnd(msg.turn_id, msg.end_ms);
        break;

      case "caption_show":
        if (msg.turn_id === state.activeTurnId) setCaption(msg.text);
        break;

      case "caption_hide":
        if (msg.turn_id === state.activeTurnId) setCaption(null);
        break;

      case "tts_fallback":
        showCallNotice(
          `This character's voice (${msg.failed_voice}) could not be used, so the default voice is speaking. Pick a working voice in Workshop.`
        );
        xrayCtrl.logEvent(
          `TTS fallback: ${msg.failed_voice} -> ${msg.fallback_voice} (${msg.message})`
        );
        break;

      case "reply_truncated":
        xrayCtrl.logEvent(`Reply stopped at the spoken-length cap (${msg.spoken_chars} chars)`);
        break;

      case "vad_speech_discarded":
        xrayCtrl.logEvent(
          `VAD ignored a ${Math.round(msg.duration_ms)} ms sound (too short to be speech)`
        );
        break;

      case "tts_clause": {
        state.clauseCount += 1;
        els.chipClauses.textContent = `${state.clauseCount}`;
        const pill = createElement("span");
        pill.className = "clause-pill";
        pill.textContent = `#${msg.clause_index + 1}: ${msg.text}`;
        els.clauseList.appendChild(pill);
        break;
      }

      case "vocal_cue": {
        const mood = msg.mood || "neutral";
        const prosodyEntries =
          msg.prosody && typeof msg.prosody === "object"
            ? Object.entries(msg.prosody).map(([k, v]) => `${k}=${Number(v).toFixed(2)}`)
            : [];
        if (els.chipMood) {
          els.chipMood.textContent = prosodyEntries.length
            ? `${mood} · ${prosodyEntries.slice(0, 2).join(", ")}`
            : mood;
          els.chipMood.title = prosodyEntries.length
            ? `prosody: ${prosodyEntries.join(", ")}`
            : msg.instruct || mood;
        }
        xrayCtrl.logEvent(
          `Vocal mood: ${mood}${msg.steered ? ` (${msg.steering_mode || "steered"})` : ""}${prosodyEntries.length ? ` {${prosodyEntries.join(", ")}}` : ""}${msg.raw_tag && msg.raw_tag !== mood ? ` [tag=${msg.raw_tag}]` : ""}`
        );
        break;
      }

      case "turn_complete":
        turnTiming?.onTurnComplete(msg.turn_id);
        state.proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        xrayCtrl.updateMetrics(msg.metrics);
        xrayCtrl.refreshTelemetryHistory();
        xrayCtrl.logEvent(
          `turn_complete ${msg.turn_id} (e2e=${msg.metrics?.e2e_first_frame_ms ?? "--"} ms)`
        );
        break;

      case "turn_aborted":
        turnTiming?.onTurnAborted(msg.turn_id);
        state.proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        audioCtrl.resetAudioQueue();
        setCaption(null);
        xrayCtrl.refreshTelemetryHistory();
        xrayCtrl.logEvent(`ABORTED ${msg.turn_id} (${msg.reason})`);
        break;

      case "history_cleared":
        if (msg.conversation_id) state.conversationId = msg.conversation_id;
        state.conversationHasTurns = false;
        audioCtrl.setTurnInFlight(false);
        setCaption(null);
        xrayCtrl.logEvent(
          msg.reason === "character_switch"
            ? "New character: conversation started fresh (saved memories are kept)"
            : msg.reason === "conversation_deleted"
              ? "Saved conversation deleted: starting fresh"
              : "Conversation cleared (saved memories are kept)"
        );
        callCtrl.onHistoryCleared(msg.reason);
        // A character switch is followed by config_updated with the new persona, which draws
        // the welcome; drawing it here would flash the old character first (B6).
        if (msg.reason !== "character_switch") {
          callCtrl.renderPersonaWelcome(state.activePersona, { hasHistory: false });
        }
        break;

      case "banter_speaker":
        state.banterActive = true;
        state.activeCharacterId = msg.character_id || msg.slug || state.activeCharacterId;
        callCtrl.renderCastStrip(state.latestCharacters, state.activeCharacterId);
        els.frameBadge.textContent = `${msg.name} · BANTER ${msg.round}/${msg.rounds}`;
        xrayCtrl.logEvent(`Banter speaker ${msg.round}/${msg.rounds}: ${msg.name} (${msg.role})`);
        break;

      case "banter_complete":
        state.banterActive = false;
        state.activeCharacterId = msg.restored_character_id || msg.restored_persona || state.activeCharacterId;
        callCtrl.renderCastStrip(state.latestCharacters, state.activeCharacterId);
        xrayCtrl.logEvent("2-character banter complete; host restored");
        break;

      case "soundboard_played":
        xrayCtrl.logEvent(`Stage SFX broadcast: ${msg.sfx}`);
        break;

      case "error":
        state.proactivePendingText = false;
        audioCtrl.setTurnInFlight(false);
        setCaption(null);
        // A failed turn used to be silent in the call view: the avatar just never answered.
        showCallNotice(`That reply failed: ${msg.message}`);
        xrayCtrl.logEvent(`ERROR: ${msg.message}`);
        break;
    }
  };
}
