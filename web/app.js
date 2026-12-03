(() => {
  const $ = (id) => document.getElementById(id);

  const els = {
    connDot: $("conn-dot"),
    backendPills: $("backend-pills"),
    toggleXrayBtn: $("toggle-xray-btn"),
    workspace: $("workspace"),
    avatarImg: $("avatar-img"),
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
    chipRenderMs: $("chip-render-ms"),
    chipVram: $("chip-vram"),
    chipClauses: $("chip-clauses"),
    personaSelect: $("persona-select"),
    thinkingToggle: $("thinking-toggle"),
    visionToggle: $("vision-toggle"),
    systemPrompt: $("system-prompt"),
    rmsFill: $("rms-fill"),
    wireStt: $("wire-stt"),
    wireThinking: $("wire-thinking"),
    wireSpoken: $("wire-spoken"),
    clauseList: $("clause-list"),
    eventLog: $("event-log"),
  };

  let ws = null;
  let audioCtx = null;
  let nextAudioTime = 0;
  let audioMuted = false;
  let micActive = false;
  let micStream = null;
  let micNode = null;
  let webcamStream = null;
  let webcamTimer = null;
  let activeTurnId = null;
  let clauseCount = 0;
  let xrayOn = true;

  function logEvent(msg) {
    const line = document.createElement("div");
    const ts = new Date().toISOString().slice(11, 23);
    line.textContent = `[${ts}] ${msg}`;
    els.eventLog.prepend(line);
    while (els.eventLog.children.length > 60) {
      els.eventLog.removeChild(els.eventLog.lastChild);
    }
  }

  function ensureAudioContext() {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      nextAudioTime = audioCtx.currentTime;
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
  }

  function resetAudioQueue() {
    if (audioCtx) {
      nextAudioTime = audioCtx.currentTime;
    }
  }

  function playPcm16Base64(b64, sampleRate) {
    if (audioMuted || !b64) return;
    ensureAudioContext();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const samples = bytes.length / 2;
    if (samples === 0) return;

    const buffer = audioCtx.createBuffer(1, samples, sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples; i++) {
      channel[i] = view.getInt16(i * 2, true) / 32768.0;
    }

    const src = audioCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    if (nextAudioTime < now + 0.01) {
      nextAudioTime = now + 0.02;
    }
    src.start(nextAudioTime);
    nextAudioTime += buffer.duration;
  }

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
    els.chipRenderMs.textContent =
      m.renderer_avg_frame_ms != null ? `${m.renderer_avg_frame_ms} ms` : "--";
    els.chipVram.textContent =
      m.renderer_vram_mb != null ? `${Math.round(m.renderer_vram_mb)} MiB` : "CPU/mock";
  }

  function renderBackendPills(backends) {
    els.backendPills.innerHTML = "";
    Object.entries(backends || {}).forEach(([k, v]) => {
      const span = document.createElement("span");
      span.className = "pill";
      span.innerHTML = `${k}: <strong>${v}</strong>`;
      els.backendPills.appendChild(span);
    });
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
      logEvent("WebSocket closed; reconnecting in 1.5s...");
      setTimeout(connect, 1500);
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      switch (msg.type) {
        case "session_ready":
          renderBackendPills(msg.backends);
          els.personaSelect.value = msg.persona.id;
          els.systemPrompt.value = msg.persona.system_prompt;
          els.frameBadge.textContent = msg.persona.badge || "WIDE · 1.00x";
          els.thinkingToggle.checked = !!msg.thinking_enabled;
          els.visionToggle.checked = !!msg.vision_enabled;
          logEvent(`Session ready (${msg.persona.name})`);
          break;

        case "config_updated":
          els.personaSelect.value = msg.persona.id;
          els.systemPrompt.value = msg.persona.system_prompt;
          els.thinkingToggle.checked = !!msg.thinking_enabled;
          els.visionToggle.checked = !!msg.vision_enabled;
          logEvent(`Config updated: persona=${msg.persona.id}, think=${msg.thinking_enabled}, vision=${msg.vision_enabled}`);
          break;

        case "frame":
          if (msg.jpeg_b64) {
            els.avatarImg.src = `data:image/jpeg;base64,${msg.jpeg_b64}`;
          }
          if (!msg.is_idle && msg.turn_id === activeTurnId) {
            playPcm16Base64(msg.pcm16_b64, msg.sample_rate || 24000);
          }
          els.videoStats.textContent = msg.is_idle
            ? `idle · ${msg.backend}`
            : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps)`;
          break;

        case "vad_rms": {
          const pct = Math.min(100, (msg.rms / 0.08) * 100);
          els.rmsFill.style.width = `${pct.toFixed(1)}%`;
          break;
        }

        case "vad_speech_start":
          logEvent(`VAD speech_start (rms=${msg.rms})`);
          break;

        case "vad_utterance_ready":
          logEvent(`VAD utterance_ready (${msg.duration_ms} ms)`);
          break;

        case "turn_start":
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
          updateMetrics({});
          logEvent(`turn_start ${msg.turn_id} (vision=${msg.vision_attached}, think=${msg.thinking_enabled})`);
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

  // Downsample Float32 browser mic audio to 16 kHz PCM16 base64
  function downsampleTo16kPcm16(float32, inputRate) {
    const ratio = inputRate / 16000;
    const outLen = Math.floor(float32.length / ratio);
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = Math.min(float32.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, float32[idx]));
      pcm[i] = s < 0 ? s * 32768 : s * 32767;
    }
    const bytes = new Uint8Array(pcm.buffer);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    return btoa(bin);
  }

  async function toggleMic() {
    if (micActive) {
      micActive = false;
      els.micBtn.textContent = "Start Mic (VAD)";
      els.micBtn.classList.remove("active");
      if (micNode) micNode.disconnect();
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      micNode = null;
      micStream = null;
      els.rmsFill.style.width = "0%";
      logEvent("Mic stopped");
      return;
    }

    try {
      ensureAudioContext();
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const src = audioCtx.createMediaStreamSource(micStream);
      const proc = audioCtx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (e) => {
        if (!micActive) return;
        const input = e.inputBuffer.getChannelData(0);
        const pcm16_b64 = downsampleTo16kPcm16(input, audioCtx.sampleRate);
        sendJson({ type: "audio_pcm", pcm16_b64 });
      };
      src.connect(proc);
      proc.connect(audioCtx.destination);
      micNode = proc;
      micActive = true;
      els.micBtn.textContent = "Mic Live (VAD)";
      els.micBtn.classList.add("active");
      logEvent("Mic started (streaming 16 kHz PCM16 to VAD)");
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
      els.webcamVideo.classList.add("hidden");
      sendJson({ type: "set_config", vision_enabled: false });
      return;
    }

    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 384, height: 512 },
      });
      els.webcamVideo.srcObject = webcamStream;
      els.webcamVideo.classList.remove("hidden");
      const canvas = document.createElement("canvas");
      canvas.width = 384;
      canvas.height = 384;
      const ctx = canvas.getContext("2d");

      const pushFrame = () => {
        if (!webcamStream || els.webcamVideo.readyState < 2) return;
        ctx.drawImage(els.webcamVideo, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.72);
        sendJson({ type: "webcam_frame", jpeg_b64: dataUrl });
      };
      pushFrame();
      webcamTimer = setInterval(pushFrame, 1200);
      sendJson({ type: "set_config", vision_enabled: true });
      logEvent("Webcam vision enabled (capturing 384x384 JPEG every 1.2s)");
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
    els.muteBtn.textContent = `Audio: ${audioMuted ? "MUTED" : "ON"}`;
  });
  els.clearBtn.addEventListener("click", () => sendJson({ type: "reset_history" }));

  els.textForm.addEventListener("submit", (e) => {
    e.preventDefault();
    ensureAudioContext();
    const text = els.textInput.value.trim();
    if (!text) return;
    els.textInput.value = "";
    sendJson({ type: "text_turn", text });
  });

  els.personaSelect.addEventListener("change", () => {
    sendJson({ type: "set_config", persona_id: els.personaSelect.value });
  });

  els.thinkingToggle.addEventListener("change", () => {
    sendJson({ type: "set_config", thinking_enabled: els.thinkingToggle.checked });
  });

  els.visionToggle.addEventListener("change", () => {
    toggleWebcam(els.visionToggle.checked);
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

  loadPersonas().then(connect);
})();
