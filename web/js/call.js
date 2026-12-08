import { getStored, setStored } from "./storage.js";
import { SOUNDBOARD_ITEMS, playSfx } from "./soundboard.js";

function int16BufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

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

export function createCallController({
  els,
  audioCtrl,
  webrtcCtrl,
  sendJson,
  logEvent,
  getSessionId,
  getWebrtcSupported,
  getVisionMaxEdge,
  clipRecorder,
  onUserInteracted,
  onOpenWorkshop,
}) {
  let micWorkletLoaded = false;
  let micActive = false;
  let micStream = null;
  let micNode = null;
  let micSink = null;
  let webcamStream = null;
  let webcamTimer = null;
  let pushWebcamFrameFn = null;
  let visionMode = "off";
  let lastMotionGray = null;
  let lastMotionSentAt = 0;
  let pttRecording = false;
  let dumbMode = false;
  let storedAudioEnv = getStored("audio_env", "") || "";
  let audioEnv = storedAudioEnv || "speakers";

  function applyAudioEnvUi(env, { persist = false } = {}) {
    audioEnv = env || "speakers";
    if (persist) {
      storedAudioEnv = audioEnv;
      setStored("audio_env", audioEnv);
    }
    if (els.audioEnvSelect) {
      els.audioEnvSelect.value = audioEnv;
    }
    if (els.pttBtn) {
      els.pttBtn.classList.toggle("hidden", audioEnv !== "ptt");
    }
  }
  applyAudioEnvUi(audioEnv, { persist: false });

  function applyDumbModeUi(on) {
    dumbMode = !!on;
    if (els.dumbModeBtn) {
      els.dumbModeBtn.textContent = dumbMode ? "Dumb AI: ON" : "Dumb AI: OFF";
      els.dumbModeBtn.classList.toggle("btn-primary", dumbMode);
      els.dumbModeBtn.classList.toggle("active", dumbMode);
      els.dumbModeBtn.classList.toggle("btn-ghost", !dumbMode);
    }
  }
  applyDumbModeUi(false);

  async function toggleMic() {
    if (micActive) {
      micActive = false;
      els.micBtn.textContent = "Start Mic (VAD)";
      els.micBtn.classList.remove("active");
      const wasWebrtc = webrtcCtrl.isActive();
      if (micNode) micNode.disconnect();
      if (micSink) micSink.disconnect();
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      micNode = null;
      micSink = null;
      micStream = null;
      els.rmsFill.style.width = "0%";
      const sid = getSessionId();
      if (wasWebrtc && sid) {
        webrtcCtrl.startWebRTC(sid, { userInteracted: true });
      }
      logEvent("Mic stopped");
      return;
    }

    try {
      onUserInteracted();
      const useAgc = audioEnv !== "headphones";
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: useAgc,
          channelCount: 1,
        },
      });

      const isIos = /iPhone|iPad|iPod/i.test(navigator.userAgent);
      const sid = getSessionId();
      if (getWebrtcSupported() && sid && (!webrtcCtrl.hasFailedOnce() || isIos)) {
        const [audioTrack] = micStream.getAudioTracks();
        const ok = await webrtcCtrl.startWebRTC(sid, {
          micTrack: audioTrack,
          micMediaStream: micStream,
          userInteracted: true,
          micNodeActive: false,
        });
        if (ok) {
          els.avatarVideo.muted = audioCtrl.isMuted();
          await els.avatarVideo.play().catch(() => {});
          micActive = true;
          els.micBtn.textContent = "Mic Live (WebRTC AEC)";
          els.micBtn.classList.add("active");
          logEvent("Mic started over WebRTC Opus (browser AEC active)");
          return;
        }
      }

      const audioCtx = audioCtrl.ensureAudioContext();
      if (audioCtx.state === "suspended") await audioCtx.resume();
      const src = audioCtx.createMediaStreamSource(micStream);
      const zeroGain = audioCtx.createGain();
      zeroGain.gain.value = 0.0;
      zeroGain.connect(audioCtx.destination);
      micSink = zeroGain;

      const handlePcmBuffer = (buf) => {
        if (!micActive) return;
        if (!pttRecording && audioEnv === "ptt") return;
        // Fix WS headphone barge-in: only half-duplex gate when NOT wearing headphones
        if (!pttRecording && audioEnv !== "headphones" && !audioCtrl.isMuted() && audioCtrl.isAvatarPlayingWsAudio()) {
          return;
        }
        sendJson({ type: "audio_pcm", pcm16_b64: int16BufferToBase64(buf) });
      };

      if (audioCtx.audioWorklet) {
        if (!micWorkletLoaded) {
          await audioCtx.audioWorklet.addModule("/static/pcm-worklet.js");
          micWorkletLoaded = true;
        }
        const worklet = new AudioWorkletNode(audioCtx, "pcm16-downsampler");
        worklet.port.onmessage = (ev) => handlePcmBuffer(ev.data);
        src.connect(worklet);
        worklet.connect(zeroGain);
        micNode = worklet;
        logEvent(`Mic started via AudioWorklet (env=${audioEnv})`);
      } else {
        const proc = audioCtx.createScriptProcessor(4096, 1, 1);
        proc.onaudioprocess = (e) => {
          if (!micActive) return;
          if (!pttRecording && audioEnv === "ptt") return;
          if (!pttRecording && audioEnv !== "headphones" && !audioCtrl.isMuted() && audioCtrl.isAvatarPlayingWsAudio()) {
            return;
          }
          const input = e.inputBuffer.getChannelData(0);
          const pcm16_b64 = downsampleTo16kPcm16(input, audioCtx.sampleRate);
          sendJson({ type: "audio_pcm", pcm16_b64 });
        };
        src.connect(proc);
        proc.connect(zeroGain);
        micNode = proc;
        logEvent(`Mic started via ScriptProcessor (env=${audioEnv})`);
      }
      micActive = true;
      els.micBtn.textContent = "Mic Live (VAD)";
      els.micBtn.classList.add("active");
    } catch (err) {
      logEvent(`Mic permission failed: ${err.message}`);
    }
  }

  function configureWebcamTimer() {
    if (webcamTimer) {
      clearInterval(webcamTimer);
      webcamTimer = null;
    }
    if (!webcamStream) return;
    if (visionMode === "smart_kv" || visionMode === "proactive") {
      webcamTimer = setInterval(() => {
        if (pushWebcamFrameFn) pushWebcamFrameFn({ force: false });
      }, 1500);
    }
  }

  async function toggleWebcam(enabled, modeOverride = null) {
    if (!enabled) {
      if (webcamTimer) clearInterval(webcamTimer);
      if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
      webcamTimer = null;
      webcamStream = null;
      pushWebcamFrameFn = null;
      lastMotionGray = null;
      lastMotionSentAt = 0;
      visionMode = "off";
      els.webcamVideo.classList.add("hidden");
      els.wireVisionImg.classList.add("hidden");
      if (els.visionToggle) els.visionToggle.checked = false;
      if (els.visionModeSelect) els.visionModeSelect.value = "off";
      sendJson({ type: "set_config", vision_enabled: false, vision_mode: "off" });
      return;
    }

    const nextMode = modeOverride && modeOverride !== "off"
      ? modeOverride
      : (visionMode !== "off" ? visionMode : "smart_kv");
    visionMode = nextMode;
    lastMotionGray = null;
    lastMotionSentAt = 0;
    if (els.visionToggle) els.visionToggle.checked = true;
    if (els.visionModeSelect) els.visionModeSelect.value = visionMode;

    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      });
      els.webcamVideo.srcObject = webcamStream;
      els.webcamVideo.classList.remove("hidden");
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      const motionCanvas = document.createElement("canvas");
      motionCanvas.width = 32;
      motionCanvas.height = 32;
      const motionCtx = motionCanvas.getContext("2d", { willReadFrequently: true });

      const pushFrame = ({ force = true } = {}) => {
        if (!webcamStream || els.webcamVideo.readyState < 2) return;
        const now = performance.now();
        let graySample = null;
        if (motionCtx) {
          motionCtx.drawImage(els.webcamVideo, 0, 0, 32, 32);
          const rgba = motionCtx.getImageData(0, 0, 32, 32).data;
          graySample = new Uint8Array(1024);
          let diffSum = 0;
          for (let i = 0, p = 0; i < 1024; i += 1, p += 4) {
            const luma = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
            graySample[i] = luma;
            if (lastMotionGray) {
              diffSum += Math.abs(luma - lastMotionGray[i]);
            }
          }
          if (
            !force &&
            lastMotionGray &&
            (visionMode === "smart_kv" || visionMode === "proactive")
          ) {
            const meanDiff = diffSum / (1024 * 255);
            const elapsedMs = now - lastMotionSentAt;
            if (meanDiff < 0.035 && elapsedMs < 25000) {
              return;
            }
          }
        }

        const vw = els.webcamVideo.videoWidth || 640;
        const vh = els.webcamVideo.videoHeight || 480;
        const maxEdge = getVisionMaxEdge();
        const scale = Math.min(1.0, maxEdge / Math.max(vw, vh));
        const cw = Math.max(2, Math.round(vw * scale));
        const ch = Math.max(2, Math.round(vh * scale));
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw;
          canvas.height = ch;
        }
        ctx.drawImage(els.webcamVideo, 0, 0, cw, ch);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.82);
        if (graySample) {
          lastMotionGray = graySample;
          lastMotionSentAt = now;
        }
        sendJson({ type: "webcam_frame", jpeg_b64: dataUrl });
      };
      pushWebcamFrameFn = pushFrame;
      pushFrame({ force: true });
      configureWebcamTimer();
      sendJson({ type: "set_config", vision_enabled: true, vision_mode: visionMode });
      logEvent(`Webcam vision enabled (${visionMode})`);
    } catch (err) {
      visionMode = "off";
      els.visionToggle.checked = false;
      if (els.visionModeSelect) els.visionModeSelect.value = "off";
      logEvent(`Webcam failed: ${err.message}`);
    }
  }

  async function setVisionMode(nextMode) {
    const mode = nextMode || "off";
    if (mode === "off") {
      await toggleWebcam(false);
      return;
    }
    visionMode = mode;
    lastMotionGray = null;
    lastMotionSentAt = 0;
    if (!webcamStream) {
      await toggleWebcam(true, mode);
      return;
    }
    if (els.visionToggle) els.visionToggle.checked = true;
    if (els.visionModeSelect) els.visionModeSelect.value = mode;
    if (pushWebcamFrameFn) pushWebcamFrameFn({ force: true });
    configureWebcamTimer();
    sendJson({ type: "set_config", vision_enabled: true, vision_mode: mode });
    logEvent(`Vision mode switched -> ${mode}`);
  }

  function renderCastStrip(characters, activeSlug) {
    if (els.castStrip) {
      els.castStrip.innerHTML = "";
      characters.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cast-pill" + (c.slug === activeSlug || c.id === activeSlug ? " active" : "");
        const v = c.active_version || {};
        btn.textContent = v.name || c.display_name;
        btn.title = v.tagline || "";
        btn.addEventListener("click", () => {
          sendJson({ type: "set_config", character_id: c.id });
        });
        els.castStrip.appendChild(btn);
      });
      if (onOpenWorkshop) {
        const addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "cast-pill cast-pill-add";
        addBtn.textContent = "+ Workshop";
        addBtn.addEventListener("click", onOpenWorkshop);
        els.castStrip.appendChild(addBtn);
      }
    }
    if (els.banterPartnerSelect) {
      const prev = els.banterPartnerSelect.value;
      els.banterPartnerSelect.innerHTML = "";
      const partners = characters.filter((c) => c.slug !== activeSlug && c.id !== activeSlug);
      partners.forEach((c) => {
        const v = c.active_version || {};
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = `Co-host: ${v.name || c.display_name}`;
        els.banterPartnerSelect.appendChild(opt);
      });
      if (prev && partners.some((c) => c.id === prev)) {
        els.banterPartnerSelect.value = prev;
      }
      if (els.banterBtn) {
        els.banterBtn.disabled = partners.length === 0;
      }
    }
  }

  function bindEvents() {
    els.micBtn.addEventListener("click", toggleMic);
    els.interruptBtn.addEventListener("click", () => {
      audioCtrl.resetAudioQueue();
      sendJson({ type: "abort" });
    });
    els.muteBtn.addEventListener("click", () => {
      const muted = audioCtrl.setMuted(!audioCtrl.isMuted());
      els.muteBtn.textContent = `Audio: ${muted ? "MUTED" : "ON"}`;
    });
    if (els.dumbModeBtn) {
      els.dumbModeBtn.addEventListener("click", () => {
        const next = !els.dumbModeBtn.classList.contains("active");
        applyDumbModeUi(next);
        sendJson({ type: "set_config", dumb_mode: next });
        logEvent(`Dumb AI mode -> ${next ? "ON" : "OFF"}`);
      });
    }
    els.clearBtn.addEventListener("click", () => sendJson({ type: "reset_history" }));

    if (els.recordClipBtn && clipRecorder) {
      els.recordClipBtn.addEventListener("click", () => {
        onUserInteracted();
        clipRecorder.toggle();
      });
    }

    if (els.banterBtn && els.banterPartnerSelect) {
      els.banterBtn.addEventListener("click", () => {
        const partnerId = els.banterPartnerSelect.value;
        if (!partnerId) return;
        onUserInteracted();
        const topic = (els.textInput?.value || "").trim();
        if (topic && els.textInput) els.textInput.value = "";
        sendJson({
          type: "banter_turn",
          partner_character_id: partnerId,
          topic,
          rounds: 2,
        });
        logEvent(`Started 2-character banter (partner=${partnerId})`);
      });
    }

    if (els.soundboardBar) {
      els.soundboardBar.innerHTML = "";
      SOUNDBOARD_ITEMS.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sfx-pill";
        btn.textContent = item.label;
        btn.addEventListener("click", () => {
          onUserInteracted();
          playSfx(item.key, audioCtrl);
          sendJson({
            type: "soundboard_sfx",
            sfx: item.key,
            react: !!els.soundboardReactToggle?.checked,
          });
          logEvent(`Soundboard: ${item.label}`);
        });
        els.soundboardBar.appendChild(btn);
      });
    }

    if (els.audioEnvSelect) {
      els.audioEnvSelect.addEventListener("change", () => {
        const nextEnv = els.audioEnvSelect.value;
        applyAudioEnvUi(nextEnv, { persist: true });
        sendJson({ type: "set_config", audio_env: nextEnv });
        logEvent(`Audio environment set to ${nextEnv}`);
      });
    }

    if (els.calibrateBtn) {
      els.calibrateBtn.addEventListener("click", async () => {
        if (els.calibrateBtn.disabled) return;
        const origLabel = els.calibrateBtn.textContent;
        els.calibrateBtn.disabled = true;
        els.calibrateBtn.textContent = "Calibrating (1.5s)...";
        try {
          if (micActive) {
            // Reuses live WebRTC or AudioWorklet mic stream cleanly (safe for iOS AVAudioSession)
            sendJson({ type: "start_calibrate_room", duration_ms: 1500 });
            await new Promise((r) => setTimeout(r, 1700));
            logEvent("Calibrating room noise floor via live mic stream...");
          } else {
            const tempStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, channelCount: 1 } });
            const ctx = audioCtrl.ensureAudioContext();
            if (ctx.state === "suspended") await ctx.resume();
            const src = ctx.createMediaStreamSource(tempStream);
            const zero = ctx.createGain();
            zero.gain.value = 0.0;
            zero.connect(ctx.destination);
            const pcmChunks = [];
            const floatParts = [];
            let node = null;
            if (ctx.audioWorklet) {
              if (!micWorkletLoaded) {
                await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
                micWorkletLoaded = true;
              }
              node = new AudioWorkletNode(ctx, "pcm16-downsampler");
              node.port.onmessage = (ev) => pcmChunks.push(new Int16Array(ev.data.slice(0)));
            } else {
              node = ctx.createScriptProcessor(4096, 1, 1);
              node.onaudioprocess = (e) => {
                floatParts.push(new Float32Array(e.inputBuffer.getChannelData(0)));
              };
            }
            src.connect(node);
            node.connect(zero);
            await new Promise((r) => setTimeout(r, 1500));
            node.disconnect();
            zero.disconnect();
            src.disconnect();
            tempStream.getTracks().forEach((t) => t.stop());
            if (pcmChunks.length > 0) {
              const total = pcmChunks.reduce((acc, a) => acc + a.length, 0);
              const merged = new Int16Array(total);
              let off = 0;
              for (const c of pcmChunks) {
                merged.set(c, off);
                off += c.length;
              }
              sendJson({ type: "calibrate_room", pcm16_b64: int16BufferToBase64(merged.buffer), sample_rate: 16000 });
            } else {
              const totalF = floatParts.reduce((acc, a) => acc + a.length, 0);
              const flat = new Float32Array(totalF);
              let foff = 0;
              for (const p of floatParts) {
                flat.set(p, foff);
                foff += p.length;
              }
              sendJson({ type: "calibrate_room", pcm16_b64: downsampleTo16kPcm16(flat, ctx.sampleRate), sample_rate: 16000 });
            }
            logEvent("Sent 1.5s room silence sample for VAD calibration");
          }
        } catch (err) {
          logEvent(`Room calibration failed: ${err.message}`);
        } finally {
          els.calibrateBtn.disabled = false;
          els.calibrateBtn.textContent = origLabel;
        }
      });
    }

    if (els.pttBtn) {
      let pttHeld = false;
      const startPtt = async (ev) => {
        if (ev && ev.preventDefault) ev.preventDefault();
        if (pttHeld) return;
        pttHeld = true;
        try {
          if (ev?.pointerId != null) els.pttBtn.setPointerCapture?.(ev.pointerId);
        } catch (_) {}
        onUserInteracted();
        if (!micActive) await toggleMic();
        if (!pttHeld || !micActive) return;
        pttRecording = true;
        sendJson({ type: "ptt_start" });
        els.pttBtn.classList.add("active");
        els.pttBtn.textContent = "Listening... Release to Send";
      };
      const stopPtt = (ev) => {
        if (!pttHeld && !pttRecording) return;
        if (ev && ev.preventDefault) ev.preventDefault();
        pttHeld = false;
        try {
          if (ev?.pointerId != null && els.pttBtn.hasPointerCapture?.(ev.pointerId)) {
            els.pttBtn.releasePointerCapture(ev.pointerId);
          }
        } catch (_) {}
        if (!pttRecording) return;
        pttRecording = false;
        els.pttBtn.classList.remove("active");
        els.pttBtn.textContent = "Hold to Talk";
        if (pushWebcamFrameFn) pushWebcamFrameFn({ force: true });
        sendJson({ type: "ptt_end" });
      };
      els.pttBtn.addEventListener("pointerdown", startPtt);
      els.pttBtn.addEventListener("pointerup", stopPtt);
      els.pttBtn.addEventListener("pointercancel", stopPtt);
      window.addEventListener("pointerup", stopPtt);
      window.addEventListener("pointercancel", stopPtt);
    }

    els.textForm.addEventListener("submit", (e) => {
      e.preventDefault();
      onUserInteracted();
      const text = els.textInput.value.trim();
      if (!text) return;
      if (pushWebcamFrameFn) pushWebcamFrameFn();
      els.textInput.value = "";
      sendJson({ type: "text_turn", text });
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
  }

  return {
    bindEvents,
    toggleWebcam,
    setVisionMode,
    pushWebcamFrame: (opts = { force: true }) => {
      if (pushWebcamFrameFn) pushWebcamFrameFn(opts);
    },
    renderCastStrip,
    applyAudioEnvUi,
    applyDumbModeUi,
    hasMicNode: () => !!micNode,
    getAudioEnv: () => audioEnv,
    hasStoredAudioEnv: () => !!storedAudioEnv,
  };
}
