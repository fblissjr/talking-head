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
  let latestBackends = {};
  let audioCtx = null;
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

  function ensureAudioContext() {
    if (!audioCtx) {
      const prevNow = performance.now() / 1000.0;
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const delta = audioCtx.currentTime - prevNow;
      nextAudioTime = audioCtx.currentTime;
      if (turnClockOrigin != null) turnClockOrigin += delta;
      for (const f of pendingFrames) f.playAt += delta;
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
    pendingFrames.length = 0;
    turnClockOrigin = null;
    nextAudioTime = mediaClockSec();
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
    const buffer = audioCtx.createBuffer(1, samples, sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples; i++) {
      channel[i] = view.getInt16(i * 2, true) / 32768.0;
    }

    const src = audioCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(audioCtx.destination);
    if (nextAudioTime < ctxNow + 0.015) {
      nextAudioTime = ctxNow + 0.03;
    }
    const playAt = nextAudioTime;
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
    ensureAudioContext();
    if (webrtcActive && els.avatarVideo.srcObject) {
      els.avatarVideo.muted = audioMuted;
      els.avatarVideo.play().catch(() => {});
    }
  }

  async function stopWebRTC({ notifyServer = false } = {}) {
    webrtcActive = false;
    webrtcAudioTransceiver = null;
    if (pc) {
      try {
        pc.close();
      } catch (_) {
        // Ignore close errors
      }
      pc = null;
    }
    els.avatarVideo.srcObject = null;
    els.avatarVideo.classList.add("hidden");
    els.avatarImg.classList.remove("hidden");
    renderBackendPills(latestBackends);
    if (notifyServer && sessionId) {
      fetch(`/api/webrtc/${encodeURIComponent(sessionId)}`, { method: "DELETE" }).catch(() => {});
    }
  }

  async function startWebRTC(sid) {
    if (!window.RTCPeerConnection || !sid) return false;
    await stopWebRTC({ notifyServer: false });

    const peer = new RTCPeerConnection();
    pc = peer;
    const remoteStream = new MediaStream();

    // Pre-negotiate sendrecv audio so toggling Mic ON/OFF needs zero SDP renegotiation
    webrtcAudioTransceiver = peer.addTransceiver("audio", { direction: "sendrecv" });
    peer.addTransceiver("video", { direction: "recvonly" });

    peer.ontrack = (ev) => {
      remoteStream.addTrack(ev.track);
      els.avatarVideo.srcObject = remoteStream;
      els.avatarVideo.muted = audioMuted;
      els.avatarVideo.classList.remove("hidden");
      els.avatarImg.classList.add("hidden");
      els.avatarVideo.play().catch(() => {
        logEvent("Click anywhere or Start Mic to unlock WebRTC speaker audio");
      });
    };

    peer.onconnectionstatechange = () => {
      if (peer.connectionState === "failed" || peer.connectionState === "closed") {
        if (webrtcActive) {
          logEvent(`WebRTC ${peer.connectionState}; falling back to WebSocket frames`);
          stopWebRTC({ notifyServer: true });
        }
      }
    };

    try {
      const offer = await peer.createOffer();
      await peer.setLocalDescription(offer);

      await new Promise((resolve) => {
        if (peer.iceGatheringState === "complete") return resolve();
        const timer = setTimeout(resolve, 2000);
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
      await peer.setRemoteDescription(answer);
      webrtcActive = true;
      renderBackendPills(latestBackends);
      logEvent("WebRTC media active (browser <video> AEC enabled for open speakers)");
      return true;
    } catch (err) {
      logEvent(`WebRTC negotiation skipped (${err.message}); using PTS WebSocket`);
      await stopWebRTC({ notifyServer: false });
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

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/session`);

    ws.onopen = () => {
      els.connDot.classList.add("ok");
      logEvent("Connected to orchestrator /ws/session");
    };

    ws.onclose = () => {
      els.connDot.classList.remove("ok");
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
          els.personaSelect.value = msg.persona.id;
          els.systemPrompt.value = msg.persona.system_prompt;
          els.frameBadge.textContent = msg.persona.badge || "WIDE · 1.00x";
          els.thinkingToggle.checked = !!msg.thinking_enabled;
          els.visionToggle.checked = !!msg.vision_enabled;
          if (msg.chunking_enabled != null) {
            els.chunkingToggle.checked = !!msg.chunking_enabled;
          }
          if (msg.show_inpaint_box != null) {
            els.inpaintBoxToggle.checked = !!msg.show_inpaint_box;
          }
          if (msg.vision_max_edge) {
            visionMaxEdge = Number(msg.vision_max_edge) || 512;
          }
          logEvent(
            `Session ready (${msg.persona.name}${msg.model ? ` · ${msg.model}` : ""})`
          );
          if (msg.loading_model) {
            logEvent(`Loading model ${msg.loading_model} on heylook...`);
          }
          if (Array.isArray(msg.drift_reasons) && msg.drift_reasons.length > 0) {
            logEvent(
              `Capability drift: ${msg.drift_reasons.join("; ")} (run talking-head-tune)`
            );
          }
          if (msg.webrtc_available && sessionId) {
            startWebRTC(sessionId);
          }
          break;

        case "model_loading":
          logEvent(`Loading model ${msg.model} on heylook...`);
          break;

        case "model_ready":
          if (msg.vision_max_edge) {
            visionMaxEdge = Number(msg.vision_max_edge) || 512;
          }
          logEvent(
            `Model ready: ${msg.model} (${msg.loaded_now ? `loaded in ${msg.elapsed_ms} ms` : "resident"}, vision<=${visionMaxEdge}px)`
          );
          break;

        case "llm_reasoning_ended":
          logEvent(
            `Closed thinking early after ${msg.after_seconds}s via /reasoning-end (ok=${msg.ok})`
          );
          break;

        case "config_updated":
          els.personaSelect.value = msg.persona.id;
          els.systemPrompt.value = msg.persona.system_prompt;
          els.frameBadge.textContent = msg.persona.badge || "WIDE · 1.00x";
          els.thinkingToggle.checked = !!msg.thinking_enabled;
          els.visionToggle.checked = !!msg.vision_enabled;
          if (msg.chunking_enabled != null) {
            els.chunkingToggle.checked = !!msg.chunking_enabled;
          }
          if (msg.show_inpaint_box != null) {
            els.inpaintBoxToggle.checked = !!msg.show_inpaint_box;
          }
          logEvent(
            `Config updated: persona=${msg.persona.id}, chunk=${msg.chunking_enabled}, think=${msg.thinking_enabled}, vision=${msg.vision_enabled}, box=${msg.show_inpaint_box}`
          );
          break;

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
          updateMetrics(msg.metrics);
          logEvent(
            `turn_complete ${msg.turn_id} (e2e_1st_frame=${msg.metrics?.e2e_first_frame_ms ?? "--"} ms)`
          );
          break;

        case "turn_aborted":
          resetAudioQueue();
          logEvent(`ABORTED turn ${msg.turn_id} (${msg.reason}) heylook_req=${msg.heylook_request_id || "none"}`);
          break;

        case "history_cleared":
          logEvent("Conversation memory cleared");
          break;

        case "error":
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
      if (webrtcAudioTransceiver?.sender) {
        await webrtcAudioTransceiver.sender.replaceTrack(null).catch(() => {});
      }
      if (micNode) micNode.disconnect();
      if (micSink) micSink.disconnect();
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      micNode = null;
      micSink = null;
      micStream = null;
      els.rmsFill.style.width = "0%";
      logEvent("Mic stopped");
      return;
    }

    try {
      unlockMediaPlayback();
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });

      if (webrtcActive && webrtcAudioTransceiver?.sender) {
        const [audioTrack] = micStream.getAudioTracks();
        await webrtcAudioTransceiver.sender.replaceTrack(audioTrack);
        micActive = true;
        els.micBtn.textContent = "Mic Live (WebRTC AEC)";
        els.micBtn.classList.add("active");
        logEvent("Mic started over WebRTC Opus (hardware/browser AEC active)");
        return;
      }

      const src = audioCtx.createMediaStreamSource(micStream);
      // Muted sink keeps graph active without routing mic back to speakers
      const zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0.0;
      zeroGain.connect(audioCtx.destination);
      micSink = zeroGain;

      if (audioCtx.audioWorklet) {
        await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
        const worklet = new AudioWorkletNode(audioCtx, "pcm16-downsampler");
        worklet.port.onmessage = (ev) => {
          if (!micActive) return;
          sendJson({ type: "audio_pcm", pcm16_b64: int16BufferToBase64(ev.data) });
        };
        src.connect(worklet);
        worklet.connect(zeroGain);
        micNode = worklet;
        logEvent("Mic started via AudioWorklet (16 kHz PCM16, AEC/NS/AGC on)");
      } else {
        const proc = audioCtx.createScriptProcessor(4096, 1, 1);
        proc.onaudioprocess = (e) => {
          if (!micActive) return;
          const input = e.inputBuffer.getChannelData(0);
          const pcm16_b64 = downsampleTo16kPcm16(input, audioCtx.sampleRate);
          sendJson({ type: "audio_pcm", pcm16_b64 });
        };
        src.connect(proc);
        proc.connect(zeroGain);
        micNode = proc;
        logEvent("Mic started via ScriptProcessor fallback (16 kHz PCM16)");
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
    sendJson({ type: "set_config", persona_id: els.personaSelect.value });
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

  document.addEventListener("pointerdown", unlockMediaPlayback, { once: true });
  loadPersonas().then(connect);
})();
