(() => {
  const $ = (id) => document.getElementById(id);

  const els = {
    connDot: $("conn-dot"),
    backendPills: $("backend-pills"),
    toggleXrayBtn: $("toggle-xray-btn"),
    workspace: $("workspace"),
    avatarImg: $("avatar-img"),
    avatarVideo: $("avatar-video"),
    frameBadge: $("frame-badge"),
    videoStats: $("video-stats"),
    caption: $("caption-overlay"),
    webcamVideo: $("webcam-video"),
    micBtn: $("mic-btn"),
    interruptBtn: $("interrupt-btn"),
    portraitInput: $("portrait-input"),
    muteBtn: $("mute-btn"),
    clearBtn: $("clear-btn"),
    textForm: $("text-form"),
    textInput: $("text-input"),
    turnIdLabel: $("turn-id-label"),
    barStt: $("bar-stt"),
    barTtft: $("bar-ttft"),
    barTts: $("bar-tts"),
    barE2e: $("bar-e2e"),
    valStt: $("val-stt"),
    valTtft: $("val-ttft"),
    valTts: $("val-tts"),
    valE2e: $("val-e2e"),
    chipTps: $("chip-tps"),
    chipCache: $("chip-cache"),
    chipRenderMs: $("chip-render-ms"),
    chipVram: $("chip-vram"),
    chipClauses: $("chip-clauses"),
    personaSelect: $("persona-select"),
    llmModelSelect: $("llm-model-select"),
    llmModelHint: $("llm-model-hint"),
    ttsVoiceSelect: $("tts-voice-select"),
    ttsVoiceHint: $("tts-voice-hint"),
    ttsModelSelect: $("tts-model-select"),
    ttsModelHint: $("tts-model-hint"),
    ttsInstructField: $("tts-instruct-field"),
    ttsInstructInput: $("tts-instruct"),
    ttsInstructHint: $("tts-instruct-hint"),
    controlsStatus: $("controls-status"),
    samplerSummary: $("sampler-summary"),
    ttsChunkSummary: $("tts-chunk-summary"),
    layerContrastField: $("layer-contrast-field"),
    thinkingParamsRow: $("thinking-params-row"),
    samplerTemperature: $("sampler-temperature"),
    samplerTopP: $("sampler-top-p"),
    samplerTopK: $("sampler-top-k"),
    samplerMinP: $("sampler-min-p"),
    samplerPresencePenalty: $("sampler-presence-penalty"),
    samplerLayerContrast: $("sampler-layer-contrast"),
    samplerMaxTokens: $("sampler-max-tokens"),
    reasoningEffortSelect: $("reasoning-effort-select"),
    thinkingBudget: $("thinking-budget"),
    thinkingMaxWait: $("thinking-max-wait"),
    chunkFirstMin: $("chunk-first-min"),
    chunkMin: $("chunk-min"),
    chunkMax: $("chunk-max"),
    visionMaxEdgeInput: $("vision-max-edge"),
    resetHeylookBtn: $("reset-heylook-btn"),
    resetConfigBtn: $("reset-config-btn"),
    retuneBtn: $("retune-btn"),
    chunkingToggle: $("chunking-toggle"),
    thinkingToggle: $("thinking-toggle"),
    visionToggle: $("vision-toggle"),
    inpaintBoxToggle: $("inpaint-box-toggle"),
    systemPrompt: $("system-prompt"),
    rmsFill: $("rms-fill"),
    wireStt: $("wire-stt"),
    wireVisionImg: $("wire-vision-img"),
    wireThinking: $("wire-thinking"),
    wireSpoken: $("wire-spoken"),
    clauseList: $("clause-list"),
    eventLog: $("event-log"),
  };

  let ws = null;
  let sessionId = null;
  let pc = null;
  let webrtcAudioTransceiver = null;
  let webrtcActive = false;
  let webrtcSupportedOnServer = false;
  let webrtcFailedOnce = false;
  let userInteracted = false;
  let micWorkletLoaded = false;
  let wsTurnInFlight = false;
  let wsWorkletPlaying = false;
  let wsPlaybackCooldownUntil = 0;
  let latestBackends = {};
  let audioCtx = null;
  let pcmPlayerNode = null;
  let pcmPlayerLoading = false;
  let pcmPlayerAvailable = true;
  const pcmPlayerPending = [];
  let nextAudioTime = 0;
  let turnClockOrigin = null;
  const activeAudioSources = new Set();
  const pendingFrames = [];
  let audioMuted = false;
  let micActive = false;
  let micStream = null;
  let micNode = null;
  let micSink = null;
  let webcamStream = null;
  let webcamTimer = null;
  let pushWebcamFrameFn = null;
  let activeTurnId = null;
  let clauseCount = 0;
  let xrayOn = true;
  let visionMaxEdge = 512;
  let llmModelsCatalog = [];
  let ttsModelsCatalog = [];
  let currentConfig = {};
  let forceNextConfigSync = false;

  function logEvent(msg) {
    const line = document.createElement("div");
    const ts = new Date().toISOString().slice(11, 23);
    line.textContent = `[${ts}] ${msg}`;
    els.eventLog.prepend(line);
    while (els.eventLog.children.length > 60) {
      els.eventLog.removeChild(els.eventLog.lastChild);
    }
  }

  function mediaClockSec() {
    if (audioCtx) return audioCtx.currentTime;
    return performance.now() / 1000.0;
  }

  function ensurePcmPlayer() {
    if (!audioCtx || !audioCtx.audioWorklet || !pcmPlayerAvailable || pcmPlayerNode || pcmPlayerLoading) {
      return;
    }
    pcmPlayerLoading = true;
    audioCtx.audioWorklet
      .addModule("/static/pcm-player-worklet.js")
      .then(() => {
        if (!audioCtx) return;
        const node = new AudioWorkletNode(audioCtx, "pcm-stream-player", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        node.port.onmessage = (ev) => {
          if (ev.data && ev.data.type === "state") {
            const wasPlaying = wsWorkletPlaying;
            wsWorkletPlaying = !!ev.data.playing;
            if (wasPlaying && !wsWorkletPlaying) {
              // Hold mic echo-gate through CoreAudio speaker buffer + room decay (~700 ms)
              wsPlaybackCooldownUntil = Math.max(wsPlaybackCooldownUntil, performance.now() + 700);
            }
          }
        };
        node.connect(audioCtx.destination);
        pcmPlayerNode = node;
        while (pcmPlayerPending.length > 0) {
          const item = pcmPlayerPending.shift();
          node.port.postMessage(
            { type: "push", samples: item.samples, sampleRate: item.sampleRate },
            [item.samples.buffer]
          );
        }
      })
      .catch(() => {
        pcmPlayerAvailable = false;
        pcmPlayerPending.length = 0;
      })
      .finally(() => {
        pcmPlayerLoading = false;
      });
  }

  function ensureAudioContext() {
    if (!audioCtx) {
      const prevNow = performance.now() / 1000.0;
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const delta = audioCtx.currentTime - prevNow;
      nextAudioTime = audioCtx.currentTime;
      if (turnClockOrigin != null) turnClockOrigin += delta;
      for (const f of pendingFrames) f.playAt += delta;
      ensurePcmPlayer();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
  }

  function resetAudioQueue() {
    // Immediately stop all scheduled audio buffers so barge-in silences speech instantly
    for (const src of activeAudioSources) {
      try {
        src.stop();
        src.disconnect();
      } catch (_) {
        // Already stopped
      }
    }
    activeAudioSources.clear();
    pcmPlayerPending.length = 0;
    wsWorkletPlaying = false;
    wsPlaybackCooldownUntil = 0;
    if (pcmPlayerNode) {
      pcmPlayerNode.port.postMessage({ type: "clear" });
    }
    pendingFrames.length = 0;
    turnClockOrigin = null;
    nextAudioTime = mediaClockSec() - 1.0;
  }

  function isAvatarPlayingWsAudio() {
    if (wsTurnInFlight) return true;
    if (wsWorkletPlaying) return true;
    if (pcmPlayerPending.length > 0) return true;
    if (activeAudioSources.size > 0) return true;
    if (performance.now() < wsPlaybackCooldownUntil) return true;
    if (audioCtx && nextAudioTime > audioCtx.currentTime - 0.5) return true;
    return false;
  }

  function schedulePcm16Base64(b64, sampleRate) {
    const now = mediaClockSec();
    if (!b64) {
      return { playAt: null, duration: 0 };
    }
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const samples = bytes.length / 2;
    if (samples === 0) {
      return { playAt: null, duration: 0 };
    }
    const duration = samples / sampleRate;

    if (audioMuted) {
      if (nextAudioTime < now + 0.015) {
        nextAudioTime = now + 0.03;
      }
      const playAt = nextAudioTime;
      nextAudioTime += duration;
      return { playAt, duration };
    }

    ensureAudioContext();
    const ctxNow = audioCtx.currentTime;
    const view = new DataView(bytes.buffer);
    const pcmFloat = new Float32Array(samples);
    for (let i = 0; i < samples; i++) {
      pcmFloat[i] = view.getInt16(i * 2, true) / 32768.0;
    }

    if (nextAudioTime < ctxNow + 0.015) {
      nextAudioTime = ctxNow + 0.03;
    }
    const playAt = nextAudioTime;

    if (audioCtx.audioWorklet && pcmPlayerAvailable) {
      ensurePcmPlayer();
      if (pcmPlayerNode) {
        pcmPlayerNode.port.postMessage(
          { type: "push", samples: pcmFloat, sampleRate },
          [pcmFloat.buffer]
        );
      } else {
        pcmPlayerPending.push({ samples: pcmFloat, sampleRate });
      }
      nextAudioTime += duration;
      return { playAt, duration };
    }

    const buffer = audioCtx.createBuffer(1, samples, sampleRate);
    buffer.getChannelData(0).set(pcmFloat);
    const src = audioCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(audioCtx.destination);
    activeAudioSources.add(src);
    src.onended = () => {
      activeAudioSources.delete(src);
      src.disconnect();
    };
    src.start(playAt);
    nextAudioTime += buffer.duration;
    return { playAt, duration: buffer.duration };
  }

  function pumpVideoQueue() {
    const now = mediaClockSec();
    let latestDue = null;
    while (pendingFrames.length > 0 && pendingFrames[0].playAt <= now + 0.004) {
      latestDue = pendingFrames.shift();
    }
    if (latestDue) {
      els.avatarImg.src = `data:image/jpeg;base64,${latestDue.jpeg_b64}`;
      els.videoStats.textContent = latestDue.statsText;
    }
    requestAnimationFrame(pumpVideoQueue);
  }
  requestAnimationFrame(pumpVideoQueue);

  function setBar(barEl, valEl, ms, scaleMax = 1500) {
    if (ms == null) {
      barEl.style.width = "0%";
      valEl.textContent = "--";
      return;
    }
    const pct = Math.min(100, Math.max(3, (ms / scaleMax) * 100));
    barEl.style.width = `${pct.toFixed(1)}%`;
    valEl.textContent = `${Math.round(ms)} ms`;
  }

  function updateMetrics(m) {
    if (!m) return;
    const scale = Math.max(1200, m.e2e_first_frame_ms || 0, m.llm_total_ms || 0);
    setBar(els.barStt, els.valStt, m.stt_ms, scale);
    setBar(els.barTtft, els.valTtft, m.llm_ttft_ms, scale);
    setBar(els.barTts, els.valTts, m.tts_first_audio_ms, scale);
    setBar(els.barE2e, els.valE2e, m.e2e_first_frame_ms, scale);
    els.chipTps.textContent = m.llm_tok_per_sec != null ? `${m.llm_tok_per_sec}` : "--";
    if (m.llm_cache_outcome) {
      const tok = m.llm_cache_read_tokens != null ? ` (${m.llm_cache_read_tokens} tok)` : "";
      const cause = m.llm_cache_cause ? ` · ${m.llm_cache_cause}` : "";
      els.chipCache.textContent = `${m.llm_cache_outcome}${tok}${cause}`;
    } else if (m.llm_cache_read_tokens != null) {
      els.chipCache.textContent = `${m.llm_cache_read_tokens} tok`;
    } else {
      els.chipCache.textContent = "--";
    }
    els.chipRenderMs.textContent =
      m.renderer_avg_frame_ms != null ? `${m.renderer_avg_frame_ms} ms` : "--";
    els.chipVram.textContent =
      m.renderer_vram_mb != null ? `${Math.round(m.renderer_vram_mb)} MiB` : "CPU/mock";
  }

  function renderBackendPills(backends) {
    latestBackends = { ...(backends || {}) };
    els.backendPills.innerHTML = "";
    const entries = Object.entries(latestBackends);
    entries.push(["media", webrtcActive ? "WebRTC (AEC)" : "WS-PTS"]);
    entries.forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = "pill";
      span.innerHTML = `${k}: <strong>${v}</strong>`;
      els.backendPills.appendChild(span);
    });
  }

  function unlockMediaPlayback() {
    userInteracted = true;
    if (webrtcActive && els.avatarVideo.srcObject) {
      // Never spin up WebAudio alongside WebRTC on iOS Safari (breaks AVAudioSession routing)
      if (els.avatarVideo.muted !== audioMuted) {
        els.avatarVideo.muted = audioMuted;
      }
      if (els.avatarVideo.paused) {
        els.avatarVideo.play().catch(() => {});
      }
      return;
    }
    if (!webrtcActive) {
      ensureAudioContext();
    }
  }

  async function stopWebRTC({ notifyServer = false } = {}) {
    webrtcActive = false;
    webrtcAudioTransceiver = null;
    if (pc) {
      try {
        pc.onconnectionstatechange = null;
        pc.oniceconnectionstatechange = null;
        pc.ontrack = null;
        pc.close();
      } catch (_) {
        // Ignore close errors
      }
      pc = null;
    }
    els.avatarVideo.onloadeddata = null;
    els.avatarVideo.onplaying = null;
    els.avatarVideo.srcObject = null;
    els.avatarVideo.classList.remove("is-live");
    renderBackendPills(latestBackends);
    if (notifyServer && sessionId) {
      fetch(`/api/webrtc/${encodeURIComponent(sessionId)}`, { method: "DELETE" }).catch(() => {});
    }
  }

  function isPeerConnected(peer) {
    return (
      peer.connectionState === "connected" ||
      peer.iceConnectionState === "connected" ||
      peer.iceConnectionState === "completed"
    );
  }

  function isPeerFailed(peer) {
    return (
      peer.connectionState === "failed" ||
      peer.connectionState === "closed" ||
      peer.iceConnectionState === "failed" ||
      peer.iceConnectionState === "closed"
    );
  }

  async function startWebRTC(sid, { micTrack = null, micMediaStream = null } = {}) {
    if (!window.RTCPeerConnection || !sid) return false;
    await stopWebRTC({ notifyServer: false });

    const peer = new RTCPeerConnection();
    pc = peer;
    const remoteStream = new MediaStream();

    // Attach real mic track directly in the SDP offer when available (avoids iOS WebKit
    // null-track replaceTrack bugs and unlocks real LAN ICE candidates after getUserMedia).
    if (micTrack) {
      webrtcAudioTransceiver = peer.addTransceiver(micTrack, {
        direction: "sendrecv",
        streams: micMediaStream ? [micMediaStream] : [],
      });
    } else {
      webrtcAudioTransceiver = peer.addTransceiver("audio", { direction: "recvonly" });
    }
    peer.addTransceiver("video", { direction: "recvonly" });

    peer.ontrack = (ev) => {
      remoteStream.addTrack(ev.track);
      if (els.avatarVideo.srcObject !== remoteStream) {
        els.avatarVideo.srcObject = remoteStream;
      }
    };

    try {
      const offer = await peer.createOffer();
      await peer.setLocalDescription(offer);

      await new Promise((resolve) => {
        if (peer.iceGatheringState === "complete") return resolve();
        const timer = setTimeout(resolve, 800);
        peer.onicegatheringstatechange = () => {
          if (peer.iceGatheringState === "complete") {
            clearTimeout(timer);
            resolve();
          }
        };
      });

      const resp = await fetch("/api/webrtc/offer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          sdp: peer.localDescription.sdp,
          type: peer.localDescription.type,
        }),
      });
      if (!resp.ok) {
        const msg = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${msg.slice(0, 160)}`);
      }
      const answer = await resp.json();
      if (pc !== peer) return false;
      await peer.setRemoteDescription(answer);

      // Do NOT activate WebRTC or hide WS frames until ICE actually reaches connected
      const connected = await new Promise((resolve) => {
        if (isPeerConnected(peer)) return resolve(true);
        if (isPeerFailed(peer)) return resolve(false);
        const timer = setTimeout(() => resolve(false), 2500);
        const onState = () => {
          if (pc !== peer) {
            clearTimeout(timer);
            resolve(false);
            return;
          }
          if (isPeerConnected(peer)) {
            clearTimeout(timer);
            resolve(true);
          } else if (isPeerFailed(peer)) {
            clearTimeout(timer);
            resolve(false);
          }
        };
        peer.onconnectionstatechange = onState;
        peer.oniceconnectionstatechange = onState;
      });

      if (!connected || pc !== peer) {
        throw new Error(
          `ICE did not connect (conn=${peer.connectionState}, ice=${peer.iceConnectionState})`
        );
      }

      webrtcActive = true;
      webrtcFailedOnce = false;
      // Suspend idle WebAudio so it does not compete with iOS AVAudioSession during WebRTC
      if (audioCtx && !micNode && audioCtx.state === "running") {
        audioCtx.suspend().catch(() => {});
      }

      els.avatarVideo.srcObject = remoteStream;
      els.avatarVideo.muted = audioMuted || !userInteracted;
      const revealVideoIfReady = () => {
        if (pc !== peer || !webrtcActive) return;
        if (els.avatarVideo.videoWidth > 0 && els.avatarVideo.videoHeight > 0) {
          els.avatarVideo.classList.add("is-live");
        }
      };
      els.avatarVideo.onloadeddata = revealVideoIfReady;
      els.avatarVideo.onplaying = revealVideoIfReady;
      // Keep #avatar-img visible underneath (not display:none on #avatar-video so iOS Safari
      // decodes frames immediately) and cross-fade to WebRTC video once real pixels arrive.
      await els.avatarVideo.play().catch(async () => {
        els.avatarVideo.muted = true;
        await els.avatarVideo.play().catch(() => {});
        logEvent("Tap anywhere or Start Mic to unmute WebRTC speaker audio");
      });
      revealVideoIfReady();
      // Safety net: if WebRTC connected but no video pixels decode within 3.5s, fall back cleanly
      setTimeout(() => {
        if (pc === peer && webrtcActive && els.avatarVideo.videoWidth === 0) {
          logEvent("WebRTC video decoded 0 frames after 3.5s; falling back to WS-PTS");
          stopWebRTC({ notifyServer: true });
        }
      }, 3500);

      const onDrop = () => {
        if (pc === peer && webrtcActive && isPeerFailed(peer)) {
          logEvent(
            `WebRTC dropped (conn=${peer.connectionState}, ice=${peer.iceConnectionState}); falling back to WS-PTS`
          );
          stopWebRTC({ notifyServer: true });
        }
      };
      peer.onconnectionstatechange = onDrop;
      peer.oniceconnectionstatechange = onDrop;

      renderBackendPills(latestBackends);
      logEvent("WebRTC media connected (browser <video> AEC enabled for open speakers)");
      return true;
    } catch (err) {
      webrtcFailedOnce = true;
      logEvent(`WebRTC unavailable (${err.message}); using continuous AudioWorklet WS-PTS`);
      await stopWebRTC({ notifyServer: true });
      return false;
    }
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  async function loadPersonas() {
    const resp = await fetch("/api/personas");
    const list = await resp.json();
    els.personaSelect.innerHTML = "";
    list.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} — ${p.tagline}`;
      els.personaSelect.appendChild(opt);
    });
  }

  async function loadModelsCatalog() {
    try {
      const resp = await fetch("/api/models");
      if (!resp.ok) return;
      const data = await resp.json();
      llmModelsCatalog = Array.isArray(data.models) ? data.models : [];
      ttsModelsCatalog = Array.isArray(data.tts_models) ? data.tts_models : [];
      renderModelSelectors();
    } catch (_) {
      // Keep UI usable even if catalog fetch fails transiently
    }
  }

  function findActiveLlmInfo() {
    const id = currentConfig.model || els.llmModelSelect.value;
    return llmModelsCatalog.find((m) => m.id === id) || null;
  }

  function findActiveTtsInfo() {
    const id = currentConfig.tts_model || els.ttsModelSelect.value;
    return ttsModelsCatalog.find((m) => m.id === id) || null;
  }

  function renderModelSelectors() {
    const activeLlm = currentConfig.model || "";
    els.llmModelSelect.innerHTML = "";
    const llmSeen = new Set();
    llmModelsCatalog.forEach((m) => {
      llmSeen.add(m.id);
      const opt = document.createElement("option");
      opt.value = m.id;
      const tags = [];
      if (m.supports_vision) tags.push("VLM");
      if (m.supports_layer_contrast) tags.push("DoLa");
      if (m.speculative_drafter) tags.push("MTP");
      const dot = m.resident ? "● " : "○ ";
      opt.textContent = `${dot}${m.id}${tags.length ? ` [${tags.join("·")}]` : ""}`;
      els.llmModelSelect.appendChild(opt);
    });
    if (activeLlm && !llmSeen.has(activeLlm)) {
      const opt = document.createElement("option");
      opt.value = activeLlm;
      opt.textContent = activeLlm;
      els.llmModelSelect.appendChild(opt);
    }
    if (activeLlm) {
      els.llmModelSelect.value = activeLlm;
    }

    const llmInfo = findActiveLlmInfo();
    if (llmInfo) {
      els.llmModelHint.textContent = llmInfo.resident ? "resident" : "cold";
      const dolaSupported = !!llmInfo.supports_layer_contrast;
      els.samplerLayerContrast.disabled = !dolaSupported;
      els.layerContrastField.classList.toggle("is-disabled", !dolaSupported);
      els.layerContrastField.title = dolaSupported
        ? "DoLa layer contrast (0 = off; 0.65 = sharper deadpan adherence on Qwen4)."
        : `${llmInfo.id} does not advertise layer_contrast capability.`;

      const sd = llmInfo.sampler_defaults || {};
      els.samplerTemperature.placeholder = sd.temperature != null ? `auto (${sd.temperature})` : "auto";
      els.samplerTopP.placeholder = sd.top_p != null ? `auto (${sd.top_p})` : "auto";
      els.samplerTopK.placeholder = sd.top_k != null ? `auto (${sd.top_k})` : "auto";
      els.samplerMinP.placeholder = sd.min_p != null ? `auto (${sd.min_p})` : "auto";
      els.samplerPresencePenalty.placeholder =
        sd.presence_penalty != null ? `auto (${sd.presence_penalty})` : "auto";
    } else {
      els.llmModelHint.textContent = "";
      els.samplerLayerContrast.disabled = false;
      els.layerContrastField.classList.remove("is-disabled");
    }

    // Reasoning effort options adapted to active model's thinking.depth.values
    const activeEffort = currentConfig.reasoning_effort || "";
    els.reasoningEffortSelect.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "auto";
    els.reasoningEffortSelect.appendChild(autoOpt);
    const depthVals = llmInfo && Array.isArray(llmInfo.thinking_depth_values)
      ? llmInfo.thinking_depth_values
      : [];
    const effortSeen = new Set([""]);
    depthVals.forEach((v) => {
      effortSeen.add(v);
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      els.reasoningEffortSelect.appendChild(opt);
    });
    if (activeEffort && !effortSeen.has(activeEffort)) {
      const opt = document.createElement("option");
      opt.value = activeEffort;
      opt.textContent = activeEffort;
      els.reasoningEffortSelect.appendChild(opt);
    }
    els.reasoningEffortSelect.value = activeEffort;
    els.reasoningEffortSelect.disabled = !!(llmInfo && !llmInfo.supports_reasoning_effort);

    // TTS models
    const activeTtsModel = currentConfig.tts_model || "";
    els.ttsModelSelect.innerHTML = "";
    const ttsSeen = new Set();
    ttsModelsCatalog.forEach((m) => {
      ttsSeen.add(m.id);
      const opt = document.createElement("option");
      opt.value = m.id;
      const dot = m.resident ? "● " : "○ ";
      const kind = m.tts_model_type ? ` [${m.tts_model_type}]` : "";
      opt.textContent = `${dot}${m.id}${kind}`;
      els.ttsModelSelect.appendChild(opt);
    });
    if (activeTtsModel && !ttsSeen.has(activeTtsModel)) {
      const opt = document.createElement("option");
      opt.value = activeTtsModel;
      opt.textContent = activeTtsModel;
      els.ttsModelSelect.appendChild(opt);
    }
    if (activeTtsModel) {
      els.ttsModelSelect.value = activeTtsModel;
    }

    const ttsInfo = findActiveTtsInfo();
    const voices = ttsInfo && Array.isArray(ttsInfo.voices) ? ttsInfo.voices : [];
    els.ttsModelHint.textContent = ttsInfo
      ? `${ttsInfo.resident ? "resident" : "cold"}${ttsInfo.sample_rate ? ` · ${Math.round(ttsInfo.sample_rate / 1000)}kHz` : ""}`
      : "";
    els.ttsVoiceHint.textContent = voices.length > 0 ? `${voices.length} speakers` : "";

    const instructSupported = ttsInfo ? !!ttsInfo.supports_instruct : true;
    const maxInstruct = (ttsInfo && ttsInfo.max_instruct_chars) || 512;
    els.ttsInstructInput.maxLength = maxInstruct;
    els.ttsInstructInput.disabled = !instructSupported;
    els.ttsInstructField.classList.toggle("is-disabled", !instructSupported);
    if (!instructSupported && ttsInfo) {
      els.ttsInstructField.title = `${ttsInfo.id} does not support TTS instruct (omitted automatically).`;
      els.ttsInstructHint.textContent = `unsupported (${ttsInfo.tts_model_type || "model"})`;
    } else {
      els.ttsInstructField.title =
        "Vocal tone & emotion cue sent to CustomVoice / VoiceDesign TTS (blank = neutral speaker default).";
      const curLen = (els.ttsInstructInput.value || "").trim().length;
      els.ttsInstructHint.textContent = curLen > 0 ? `${curLen}/${maxInstruct}` : "off (blank)";
    }

    const activeVoice = currentConfig.tts_voice || "default";
    els.ttsVoiceSelect.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "default";
    defOpt.textContent = voices.length > 0 ? `default (${voices[0]})` : "default";
    els.ttsVoiceSelect.appendChild(defOpt);
    const voiceSeen = new Set(["default"]);
    voices.forEach((v) => {
      voiceSeen.add(v);
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      els.ttsVoiceSelect.appendChild(opt);
    });
    if (activeVoice && !voiceSeen.has(activeVoice)) {
      const opt = document.createElement("option");
      opt.value = activeVoice;
      opt.textContent = activeVoice;
      els.ttsVoiceSelect.appendChild(opt);
    }
    els.ttsVoiceSelect.value = activeVoice;
  }

  function updateControlSummaries() {
    const parts = [];
    if (currentConfig.temperature != null) parts.push(`T ${currentConfig.temperature}`);
    if (currentConfig.top_p != null) parts.push(`p ${currentConfig.top_p}`);
    if (currentConfig.layer_contrast != null && currentConfig.layer_contrast > 0) {
      parts.push(`DoLa ${currentConfig.layer_contrast}`);
    }
    if (parts.length === 0) parts.push("heylook defaults");
    if (currentConfig.max_tokens != null) parts.push(`max ${currentConfig.max_tokens}`);
    els.samplerSummary.textContent = parts.join(" · ");

    const voice = currentConfig.tts_voice || "default";
    const c1 = currentConfig.first_chunk_min_chars ?? 24;
    const c2 = currentConfig.chunk_min_chars ?? 40;
    const c3 = currentConfig.chunk_max_chars ?? 160;
    els.ttsChunkSummary.textContent = `${voice} · ${c1}/${c2}/${c3} ch`;
  }

  function setInputValueSafe(el, val, force) {
    if (!force && document.activeElement === el) return;
    el.value = val == null ? "" : String(val);
  }

  function applyConfigToControls(msg, { forceInputs = false } = {}) {
    currentConfig = { ...currentConfig, ...msg };
    if (msg.persona) {
      els.personaSelect.value = msg.persona.id;
      setInputValueSafe(els.systemPrompt, msg.persona.system_prompt, forceInputs);
      els.frameBadge.textContent = msg.persona.badge || "WIDE · 1.00x";
    }
    if (msg.tts_instruct !== undefined) {
      setInputValueSafe(els.ttsInstructInput, msg.tts_instruct, forceInputs);
    } else if (msg.persona && msg.persona.tts_instruct !== undefined) {
      setInputValueSafe(els.ttsInstructInput, msg.persona.tts_instruct, forceInputs);
    }
    if (msg.thinking_enabled != null) {
      els.thinkingToggle.checked = !!msg.thinking_enabled;
      els.thinkingParamsRow.style.opacity = msg.thinking_enabled ? "1" : "0.65";
    }
    if (msg.vision_enabled != null) {
      els.visionToggle.checked = !!msg.vision_enabled;
    }
    if (msg.chunking_enabled != null) {
      els.chunkingToggle.checked = !!msg.chunking_enabled;
    }
    if (msg.show_inpaint_box != null) {
      els.inpaintBoxToggle.checked = !!msg.show_inpaint_box;
    }
    if (msg.vision_max_edge != null) {
      visionMaxEdge = Number(msg.vision_max_edge) || 512;
      setInputValueSafe(els.visionMaxEdgeInput, visionMaxEdge, forceInputs);
    }

    setInputValueSafe(els.samplerTemperature, currentConfig.temperature, forceInputs);
    setInputValueSafe(els.samplerTopP, currentConfig.top_p, forceInputs);
    setInputValueSafe(els.samplerTopK, currentConfig.top_k, forceInputs);
    setInputValueSafe(els.samplerMinP, currentConfig.min_p, forceInputs);
    setInputValueSafe(els.samplerPresencePenalty, currentConfig.presence_penalty, forceInputs);
    setInputValueSafe(els.samplerLayerContrast, currentConfig.layer_contrast, forceInputs);
    setInputValueSafe(els.samplerMaxTokens, currentConfig.max_tokens, forceInputs);
    setInputValueSafe(els.thinkingBudget, currentConfig.thinking_budget_tokens, forceInputs);
    setInputValueSafe(els.thinkingMaxWait, currentConfig.thinking_max_wait_seconds, forceInputs);
    setInputValueSafe(els.chunkFirstMin, currentConfig.first_chunk_min_chars, forceInputs);
    setInputValueSafe(els.chunkMin, currentConfig.chunk_min_chars, forceInputs);
    setInputValueSafe(els.chunkMax, currentConfig.chunk_max_chars, forceInputs);

    renderModelSelectors();
    updateControlSummaries();
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/session`);

    ws.onopen = () => {
      els.connDot.classList.add("ok");
      logEvent("Connected to orchestrator /ws/session");
    };

    ws.onclose = () => {
      els.connDot.classList.remove("ok");
      wsTurnInFlight = false;
      stopWebRTC({ notifyServer: false });
      logEvent("WebSocket closed; reconnecting in 1.5s...");
      setTimeout(connect, 1500);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      switch (msg.type) {
        case "session_ready":
          sessionId = msg.session_id || null;
          renderBackendPills(msg.backends);
          applyConfigToControls(msg, { forceInputs: true });
          els.controlsStatus.textContent = msg.loading_model
            ? `loading ${msg.loading_model}...`
            : "changes apply next turn";
          logEvent(
            `Session ready (${msg.persona.name}${msg.model ? ` · ${msg.model}` : ""}${msg.tts_voice ? ` · voice=${msg.tts_voice}` : ""})`
          );
          if (msg.loading_model) {
            logEvent(`Loading model ${msg.loading_model} on heylook...`);
          }
          if (Array.isArray(msg.drift_reasons) && msg.drift_reasons.length > 0) {
            logEvent(
              `Capability drift: ${msg.drift_reasons.join("; ")} (run talking-head-tune)`
            );
          }
          webrtcSupportedOnServer = !!msg.webrtc_available;
          if (webrtcSupportedOnServer && sessionId) {
            startWebRTC(sessionId);
          }
          break;

        case "model_loading":
          els.controlsStatus.textContent = `loading ${msg.model}...`;
          logEvent(`Loading ${msg.kind || "model"} ${msg.model} on heylook...`);
          break;

        case "model_ready":
          els.controlsStatus.textContent = "changes apply next turn";
          if (msg.vision_max_edge) {
            visionMaxEdge = Number(msg.vision_max_edge) || 512;
          }
          logEvent(
            `${msg.kind === "tts" ? "TTS" : "Model"} ready: ${msg.model} (${msg.loaded_now ? `loaded in ${msg.elapsed_ms} ms` : "resident"}${msg.kind === "tts" ? "" : `, vision<=${visionMaxEdge}px`})`
          );
          loadModelsCatalog();
          break;

        case "llm_reasoning_ended":
          logEvent(
            `Closed thinking early after ${msg.after_seconds}s via /reasoning-end (ok=${msg.ok})`
          );
          break;

        case "config_updated": {
          const force = forceNextConfigSync;
          forceNextConfigSync = false;
          applyConfigToControls(msg, { forceInputs: force });
          logEvent(
            `Config updated: persona=${msg.persona.id}, model=${msg.model || "auto"}, voice=${msg.tts_voice || "default"}, T=${msg.temperature ?? "auto"}, DoLa=${msg.layer_contrast ?? "off"}, think=${msg.thinking_enabled}`
          );
          break;
        }

        case "frame_stats":
          els.videoStats.textContent = msg.is_idle
            ? `idle · ${msg.backend} (WebRTC)`
            : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps · WebRTC)`;
          break;

        case "frame": {
          const statsText = msg.is_idle
            ? `idle · ${msg.backend}`
            : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps)`;
          if (msg.is_idle) {
            // Never clobber an active turn's queued playback with an idle heartbeat
            const now = mediaClockSec();
            if (pendingFrames.length === 0 && now >= nextAudioTime - 0.02 && msg.jpeg_b64) {
              els.avatarImg.src = `data:image/jpeg;base64,${msg.jpeg_b64}`;
              els.videoStats.textContent = statsText;
            }
            break;
          }
          if (msg.turn_id !== activeTurnId) {
            break;
          }
          const { playAt } = schedulePcm16Base64(msg.pcm16_b64, msg.sample_rate || 24000);
          let framePlayAt = playAt;
          if (framePlayAt == null) {
            if (turnClockOrigin == null) {
              turnClockOrigin = mediaClockSec() + 0.03;
            }
            framePlayAt = turnClockOrigin + (msg.pts_ms || 0) / 1000.0;
          } else if (turnClockOrigin == null) {
            turnClockOrigin = framePlayAt - (msg.pts_ms || 0) / 1000.0;
          }
          if (msg.jpeg_b64) {
            pendingFrames.push({
              playAt: framePlayAt,
              jpeg_b64: msg.jpeg_b64,
              statsText,
              turnId: msg.turn_id,
            });
          }
          break;
        }

        case "vad_rms": {
          const pct = Math.min(100, (msg.rms / 0.08) * 100);
          els.rmsFill.style.width = `${pct.toFixed(1)}%`;
          break;
        }

        case "vad_speech_start":
          logEvent(`VAD speech_start (rms=${msg.rms})`);
          break;

        case "vad_turn_incomplete":
          logEvent(
            `Smart Turn held mid-thought pause (p=${msg.smart_turn_prob ?? "--"}, speech=${msg.duration_ms} ms)`
          );
          break;

        case "vad_utterance_ready": {
          const st = msg.smart_turn_prob != null ? `, smart_turn=${msg.smart_turn_prob}` : "";
          logEvent(`VAD utterance_ready (${msg.duration_ms} ms${st})`);
          break;
        }

        case "turn_start":
          resetAudioQueue();
          wsTurnInFlight = true;
          activeTurnId = msg.turn_id;
          clauseCount = 0;
          els.turnIdLabel.textContent = `turn: ${msg.turn_id}`;
          els.wireStt.textContent = "Transcribing...";
          els.wireThinking.textContent = msg.thinking_enabled ? "" : "(disabled)";
          els.wireSpoken.textContent = "";
          els.clauseList.innerHTML = "";
          els.chipClauses.textContent = "0";
          els.caption.textContent = "";
          els.caption.classList.remove("visible");
          if (msg.vision_preview_b64) {
            els.wireVisionImg.src = `data:image/jpeg;base64,${msg.vision_preview_b64}`;
            els.wireVisionImg.classList.remove("hidden");
          } else {
            els.wireVisionImg.classList.add("hidden");
          }
          updateMetrics({});
          logEvent(
            `turn_start ${msg.turn_id} (chunk=${msg.chunking_enabled}, vision=${msg.vision_attached}, think=${msg.thinking_enabled})`
          );
          break;

        case "llm_prefill":
          if (msg.prefill) {
            logEvent(`LLM prefill: ${msg.prefill.processed}/${msg.prefill.total} tokens`);
          }
          break;

        case "stt_result":
          els.wireStt.textContent = `${msg.text}  [${msg.backend}/${msg.model} · ${msg.latency_ms} ms]`;
          setBar(els.barStt, els.valStt, msg.latency_ms);
          logEvent(`STT done in ${msg.latency_ms} ms: "${msg.text}"`);
          break;

        case "llm_thinking":
          els.wireThinking.textContent += msg.delta;
          break;

        case "llm_text":
          els.wireSpoken.textContent += msg.delta;
          els.caption.textContent = els.wireSpoken.textContent;
          els.caption.classList.add("visible");
          break;

        case "tts_clause": {
          clauseCount += 1;
          els.chipClauses.textContent = `${clauseCount}`;
          const pill = document.createElement("span");
          pill.className = "clause-pill";
          pill.textContent = `#${msg.clause_index + 1}: ${msg.text}`;
          els.clauseList.appendChild(pill);
          logEvent(`TTS clause #${msg.clause_index + 1} dispatched`);
          break;
        }

        case "turn_complete":
          wsTurnInFlight = false;
          wsPlaybackCooldownUntil = Math.max(wsPlaybackCooldownUntil, performance.now() + 700);
          updateMetrics(msg.metrics);
          logEvent(
            `turn_complete ${msg.turn_id} (e2e_1st_frame=${msg.metrics?.e2e_first_frame_ms ?? "--"} ms)`
          );
          break;

        case "turn_aborted":
          wsTurnInFlight = false;
          resetAudioQueue();
          logEvent(`ABORTED turn ${msg.turn_id} (${msg.reason}) heylook_req=${msg.heylook_request_id || "none"}`);
          break;

        case "history_cleared":
          logEvent("Conversation memory cleared");
          break;

        case "error":
          wsTurnInFlight = false;
          logEvent(`ERROR: ${msg.message}`);
          break;
      }
    };
  }

  function int16BufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  }

  // Fallback downsampler for environments where AudioWorklet is unavailable
  function downsampleTo16kPcm16(float32, inputRate) {
    const ratio = inputRate / 16000;
    const outLen = Math.floor(float32.length / ratio);
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = Math.min(float32.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, float32[idx]));
      pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }
    return int16BufferToBase64(pcm.buffer);
  }

  async function toggleMic() {
    if (micActive) {
      micActive = false;
      els.micBtn.textContent = "Start Mic (VAD)";
      els.micBtn.classList.remove("active");
      const wasWebrtc = webrtcActive;
      if (micNode) micNode.disconnect();
      if (micSink) micSink.disconnect();
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      micNode = null;
      micSink = null;
      micStream = null;
      els.rmsFill.style.width = "0%";
      if (wasWebrtc && sessionId) {
        startWebRTC(sessionId);
      }
      logEvent("Mic stopped");
      return;
    }

    try {
      userInteracted = true;
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });

      // After getUserMedia grants mic permission (unlocking LAN ICE candidates on iOS Safari),
      // start/renegotiate WebRTC with the real audio track directly in the offer.
      // Skip retrying on desktop if LAN UDP already failed on page load (instant mic activation).
      const isIos = /iPhone|iPad|iPod/i.test(navigator.userAgent);
      if (webrtcSupportedOnServer && sessionId && (!webrtcFailedOnce || isIos)) {
        const [audioTrack] = micStream.getAudioTracks();
        const ok = await startWebRTC(sessionId, {
          micTrack: audioTrack,
          micMediaStream: micStream,
        });
        if (ok) {
          // Re-unlock <video> after getUserMedia switches iOS AVAudioSession to PlayAndRecord
          els.avatarVideo.muted = audioMuted;
          await els.avatarVideo.play().catch(() => {});
          micActive = true;
          els.micBtn.textContent = "Mic Live (WebRTC AEC)";
          els.micBtn.classList.add("active");
          logEvent("Mic started over WebRTC Opus (hardware/browser AEC active)");
          return;
        }
      }

      // Fallback: WS AudioWorklet + continuous AudioWorklet playback (works over cellular/Private Relay)
      ensureAudioContext();
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      const src = audioCtx.createMediaStreamSource(micStream);
      // Muted sink keeps graph active without routing mic back to speakers
      const zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0.0;
      zeroGain.connect(audioCtx.destination);
      micSink = zeroGain;

      if (audioCtx.audioWorklet) {
        if (!micWorkletLoaded) {
          await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
          micWorkletLoaded = true;
        }
        const worklet = new AudioWorkletNode(audioCtx, "pcm16-downsampler");
        worklet.port.onmessage = (ev) => {
          if (!micActive) return;
          // Without WebRTC <video> AEC, gate mic forwarding during speaker playback
          // so avatar audio cannot loop back into VAD/STT; Interrupt button stays instant.
          if (!audioMuted && isAvatarPlayingWsAudio()) return;
          sendJson({ type: "audio_pcm", pcm16_b64: int16BufferToBase64(ev.data) });
        };
        src.connect(worklet);
        worklet.connect(zeroGain);
        micNode = worklet;
        logEvent("Mic started via AudioWorklet (WS half-duplex echo guard active; click Interrupt to cut off)");
      } else {
        const proc = audioCtx.createScriptProcessor(4096, 1, 1);
        proc.onaudioprocess = (e) => {
          if (!micActive) return;
          if (!audioMuted && isAvatarPlayingWsAudio()) return;
          const input = e.inputBuffer.getChannelData(0);
          const pcm16_b64 = downsampleTo16kPcm16(input, audioCtx.sampleRate);
          sendJson({ type: "audio_pcm", pcm16_b64 });
        };
        src.connect(proc);
        proc.connect(zeroGain);
        micNode = proc;
        logEvent("Mic started via ScriptProcessor fallback (WS half-duplex echo guard active)");
      }
      micActive = true;
      els.micBtn.textContent = "Mic Live (VAD)";
      els.micBtn.classList.add("active");
    } catch (err) {
      logEvent(`Mic permission failed: ${err.message}`);
    }
  }

  async function toggleWebcam(enabled) {
    if (!enabled) {
      if (webcamTimer) clearInterval(webcamTimer);
      if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
      webcamTimer = null;
      webcamStream = null;
      pushWebcamFrameFn = null;
      els.webcamVideo.classList.add("hidden");
      els.wireVisionImg.classList.add("hidden");
      sendJson({ type: "set_config", vision_enabled: false });
      return;
    }

    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      });
      els.webcamVideo.srcObject = webcamStream;
      els.webcamVideo.classList.remove("hidden");
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");

      const pushFrame = () => {
        if (!webcamStream || els.webcamVideo.readyState < 2) return;
        const vw = els.webcamVideo.videoWidth || 640;
        const vh = els.webcamVideo.videoHeight || 480;
        // Preserve aspect ratio capped at visionMaxEdge (auto-sized via /image-plan)
        const scale = Math.min(1.0, visionMaxEdge / Math.max(vw, vh));
        const cw = Math.max(2, Math.round(vw * scale));
        const ch = Math.max(2, Math.round(vh * scale));
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw;
          canvas.height = ch;
        }
        ctx.drawImage(els.webcamVideo, 0, 0, cw, ch);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.82);
        sendJson({ type: "webcam_frame", jpeg_b64: dataUrl });
      };
      pushWebcamFrameFn = pushFrame;
      pushFrame();
      webcamTimer = setInterval(pushFrame, 1000);
      sendJson({ type: "set_config", vision_enabled: true });
      logEvent("Webcam vision enabled (aspect-preserving <=512px JPEG every 1.0s + on submit)");
    } catch (err) {
      els.visionToggle.checked = false;
      logEvent(`Webcam failed: ${err.message}`);
    }
  }

  // Event bindings
  els.toggleXrayBtn.addEventListener("click", () => {
    xrayOn = !xrayOn;
    els.workspace.classList.toggle("xray-hidden", !xrayOn);
    els.toggleXrayBtn.textContent = `X-Ray HUD: ${xrayOn ? "ON" : "OFF"}`;
  });

  els.micBtn.addEventListener("click", toggleMic);
  els.interruptBtn.addEventListener("click", () => {
    resetAudioQueue();
    sendJson({ type: "abort" });
  });
  els.muteBtn.addEventListener("click", () => {
    audioMuted = !audioMuted;
    els.avatarVideo.muted = audioMuted;
    els.muteBtn.textContent = `Audio: ${audioMuted ? "MUTED" : "ON"}`;
  });
  els.clearBtn.addEventListener("click", () => sendJson({ type: "reset_history" }));

  els.textForm.addEventListener("submit", (e) => {
    e.preventDefault();
    unlockMediaPlayback();
    const text = els.textInput.value.trim();
    if (!text) return;
    if (pushWebcamFrameFn) {
      // Grab a fresh webcam snapshot at the exact instant the user asks a question
      pushWebcamFrameFn();
    }
    els.textInput.value = "";
    sendJson({ type: "text_turn", text });
  });

  els.personaSelect.addEventListener("change", () => {
    forceNextConfigSync = true;
    sendJson({ type: "set_config", persona_id: els.personaSelect.value });
  });

  els.llmModelSelect.addEventListener("change", () => {
    const model = els.llmModelSelect.value;
    if (!model) return;
    currentConfig.model = model;
    renderModelSelectors();
    sendJson({ type: "set_config", model });
  });

  els.ttsModelSelect.addEventListener("change", () => {
    const ttsModel = els.ttsModelSelect.value;
    if (!ttsModel) return;
    currentConfig.tts_model = ttsModel;
    const nextInfo = ttsModelsCatalog.find((m) => m.id === ttsModel);
    const nextVoices = nextInfo && Array.isArray(nextInfo.voices) ? nextInfo.voices : [];
    const payload = { type: "set_config", tts_model: ttsModel };
    if (
      nextInfo &&
      currentConfig.tts_voice &&
      currentConfig.tts_voice !== "default" &&
      !nextVoices.includes(currentConfig.tts_voice)
    ) {
      currentConfig.tts_voice = "default";
      payload.tts_voice = "default";
    }
    renderModelSelectors();
    updateControlSummaries();
    sendJson(payload);
  });

  els.ttsVoiceSelect.addEventListener("change", () => {
    const voice = els.ttsVoiceSelect.value || "default";
    currentConfig.tts_voice = voice;
    updateControlSummaries();
    sendJson({ type: "set_config", tts_voice: voice });
  });

  els.reasoningEffortSelect.addEventListener("change", () => {
    const effort = els.reasoningEffortSelect.value || null;
    sendJson({ type: "set_config", reasoning_effort: effort });
  });

  function bindNumericInput(el, key, { isInt = false, allowNull = true } = {}) {
    let timer = null;
    const push = () => {
      const raw = el.value.trim();
      if (raw === "") {
        if (!allowNull) return;
        sendJson({ type: "set_config", [key]: null });
        return;
      }
      const num = isInt ? parseInt(raw, 10) : parseFloat(raw);
      if (!Number.isFinite(num)) return;
      sendJson({ type: "set_config", [key]: num });
    };
    el.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(push, 260);
    });
    el.addEventListener("change", () => {
      clearTimeout(timer);
      push();
    });
  }

  bindNumericInput(els.samplerTemperature, "temperature");
  bindNumericInput(els.samplerTopP, "top_p");
  bindNumericInput(els.samplerTopK, "top_k", { isInt: true });
  bindNumericInput(els.samplerMinP, "min_p");
  bindNumericInput(els.samplerPresencePenalty, "presence_penalty");
  bindNumericInput(els.samplerLayerContrast, "layer_contrast");
  bindNumericInput(els.samplerMaxTokens, "max_tokens", { isInt: true });
  bindNumericInput(els.thinkingBudget, "thinking_budget_tokens", { isInt: true, allowNull: false });
  bindNumericInput(els.thinkingMaxWait, "thinking_max_wait_seconds");
  bindNumericInput(els.chunkFirstMin, "first_chunk_min_chars", { isInt: true, allowNull: false });
  bindNumericInput(els.chunkMin, "chunk_min_chars", { isInt: true, allowNull: false });
  bindNumericInput(els.chunkMax, "chunk_max_chars", { isInt: true, allowNull: false });
  bindNumericInput(els.visionMaxEdgeInput, "vision_max_edge", { isInt: true, allowNull: false });

  els.resetHeylookBtn.addEventListener("click", () => {
    forceNextConfigSync = true;
    sendJson({ type: "set_config", reset_samplers: "heylook_defaults" });
  });

  els.resetConfigBtn.addEventListener("click", () => {
    forceNextConfigSync = true;
    sendJson({ type: "set_config", reset_samplers: "config" });
  });

  els.retuneBtn.addEventListener("click", async () => {
    els.retuneBtn.disabled = true;
    els.controlsStatus.textContent = "running /api/tune...";
    logEvent("Running empirical /api/tune probe against heylook...");
    try {
      const resp = await fetch("/api/tune", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: currentConfig.model || null,
          probe_vision: false,
          probe_tts: true,
          dry_run: false,
        }),
      });
      if (!resp.ok) {
        const err = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${err.slice(0, 160)}`);
      }
      const report = await resp.json();
      const m = report.metrics || {};
      logEvent(
        `Re-tune complete: warm_ttft=${m.warm_ttft_ms ?? "--"} ms, gen=${m.warm_generation_tps ?? "--"} tok/s, tts_ttfa=${m.tts_ttfa_ms ?? "--"} ms`
      );
      await loadModelsCatalog();
    } catch (err) {
      logEvent(`Re-tune failed: ${err.message}`);
    } finally {
      els.retuneBtn.disabled = false;
      els.controlsStatus.textContent = "changes apply next turn";
    }
  });

  els.thinkingToggle.addEventListener("change", () => {
    sendJson({ type: "set_config", thinking_enabled: els.thinkingToggle.checked });
  });

  els.chunkingToggle.addEventListener("change", () => {
    sendJson({ type: "set_config", chunking_enabled: els.chunkingToggle.checked });
  });

  els.visionToggle.addEventListener("change", () => {
    toggleWebcam(els.visionToggle.checked);
  });

  els.inpaintBoxToggle.addEventListener("change", () => {
    sendJson({ type: "set_config", show_inpaint_box: els.inpaintBoxToggle.checked });
  });

  let promptDebounce = null;
  els.systemPrompt.addEventListener("input", () => {
    clearTimeout(promptDebounce);
    promptDebounce = setTimeout(() => {
      sendJson({ type: "set_config", system_prompt: els.systemPrompt.value });
    }, 350);
  });

  let instructDebounce = null;
  const pushInstruct = () => {
    const val = els.ttsInstructInput.value.trim();
    const ttsInfo = findActiveTtsInfo();
    const maxInstruct = (ttsInfo && ttsInfo.max_instruct_chars) || 512;
    if (!els.ttsInstructInput.disabled) {
      els.ttsInstructHint.textContent = val.length > 0 ? `${val.length}/${maxInstruct}` : "off (blank)";
    }
    sendJson({ type: "set_config", tts_instruct: val });
  };
  els.ttsInstructInput.addEventListener("input", () => {
    const val = els.ttsInstructInput.value.trim();
    const ttsInfo = findActiveTtsInfo();
    const maxInstruct = (ttsInfo && ttsInfo.max_instruct_chars) || 512;
    if (!els.ttsInstructInput.disabled) {
      els.ttsInstructHint.textContent = val.length > 0 ? `${val.length}/${maxInstruct}` : "off (blank)";
    }
    clearTimeout(instructDebounce);
    instructDebounce = setTimeout(pushInstruct, 280);
  });
  els.ttsInstructInput.addEventListener("change", () => {
    clearTimeout(instructDebounce);
    pushInstruct();
  });

  els.portraitInput.addEventListener("change", () => {
    const file = els.portraitInput.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      sendJson({ type: "set_config", portrait_b64: reader.result });
      logEvent(`Uploaded custom portrait (${file.name})`);
    };
    reader.readAsDataURL(file);
  });

  document.addEventListener("pointerdown", unlockMediaPlayback);
  document.addEventListener("touchend", unlockMediaPlayback);
  document.addEventListener("click", unlockMediaPlayback);
  Promise.all([loadPersonas(), loadModelsCatalog()]).then(connect);
})();
