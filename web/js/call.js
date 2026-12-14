import { dreamCharacterMemories } from "./api.js";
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

function snapDimensionsForVision(
  vw,
  vh,
  { maxEdge = 512, maxTokens = 0, alignPx = 32, minPixels = 65536 } = {}
) {
  const align = Math.max(1, Math.round(alignPx) || 32);
  const srcW = Math.max(1, vw || 640);
  const srcH = Math.max(1, vh || 480);
  const aspect = srcW / srcH;
  let gw;
  let gh;
  let maxGrid;
  if (maxTokens && maxTokens > 0) {
    const budget = Math.max(1, Math.round(maxTokens));
    const maxPx = budget * align * align;
    let scale = Math.min(1.0, Math.sqrt(maxPx / (srcW * srcH)));
    if (maxEdge && maxEdge > 0) {
      scale = Math.min(scale, maxEdge / Math.max(srcW, srcH));
    }
    gw = Math.max(1, Math.round((srcW * scale) / align));
    gh = Math.max(1, Math.round((srcH * scale) / align));
    maxGrid = maxEdge && maxEdge > 0 ? Math.max(1, Math.floor(maxEdge / align)) : 1e6;
    gw = Math.min(gw, maxGrid);
    gh = Math.min(gh, maxGrid);
    while (gw * gh > budget && (gw > 1 || gh > 1)) {
      if (gw === 1) gh -= 1;
      else if (gh === 1) gw -= 1;
      else {
        const errW = Math.abs((gw - 1) / gh - aspect);
        const errH = Math.abs(gw / (gh - 1) - aspect);
        if (errW <= errH) gw -= 1;
        else gh -= 1;
      }
    }
  } else {
    const edgeCap = Math.max(align, Math.floor((maxEdge || 512) / align) * align);
    const scale = Math.min(1.0, edgeCap / Math.max(srcW, srcH));
    gw = Math.max(1, Math.round((srcW * scale) / align));
    gh = Math.max(1, Math.round((srcH * scale) / align));
    maxGrid = Math.max(1, Math.floor(edgeCap / align));
    gw = Math.min(gw, maxGrid);
    gh = Math.min(gh, maxGrid);
  }
  const minTokens = Math.ceil(Math.max(align * align, minPixels || 65536) / (align * align));
  const tokenCap = maxTokens && maxTokens > 0 ? Math.max(minTokens, Math.round(maxTokens)) : Infinity;
  while (gw * gh < minTokens) {
    const canW = gw < maxGrid && (gw + 1) * gh <= tokenCap;
    const canH = gh < maxGrid && gw * (gh + 1) <= tokenCap;
    if (!canW && !canH) break;
    if (canW && !canH) gw += 1;
    else if (canH && !canW) gh += 1;
    else {
      const errW = Math.abs((gw + 1) / gh - aspect);
      const errH = Math.abs(gw / (gh + 1) - aspect);
      if (errW <= errH) gw += 1;
      else gh += 1;
    }
  }
  return [gw * align, gh * align];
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
  getVisionGeometry,
  clipRecorder,
  onUserInteracted,
  onOpenWorkshop,
  getProfileId,
  getActiveCharacterId,
  onMemoriesUpdated,
}) {
  let micWorkletLoaded = false;
  let micActive = false;
  let micStream = null;
  let micNode = null;
  let micSink = null;
  let webcamStream = null;
  let webcamTimer = null;
  let pushWebcamFrameFn = null;
  let captureWebcamDataUrlFn = null;
  let cueFadeTimer = null;
  let visionMode = "off";
  let lastMotionGray = null;
  let lastMotionSentAt = 0;
  let lastDetailSentAt = 0;
  let pttRecording = false;
  let storedAudioEnv = getStored("audio_env", "") || "";
  let audioEnv = storedAudioEnv || "speakers";

  // Call bar and settings panel. Mic states: not started (device closed), on, or off with
  // the device still open. "Off" only disables the track, so nothing is renegotiated and the
  // call stays up; that is what makes it a mic switch and not a hang-up.
  const $ = (id) => document.getElementById(id);
  const ui = {
    micLabel: $("mic-btn-label"),
    micMeterFill: $("mic-meter-fill"),
    micLevelFill: $("mic-level-fill"),
    camBtn: $("cam-btn"),
    camLabel: $("cam-btn-label"),
    muteLabel: $("mute-btn-label"),
    settingsBtn: $("call-settings-btn"),
    settings: $("call-settings"),
    hint: $("call-hint"),
    micSelect: $("mic-device-select"),
    speakerSelect: $("speaker-device-select"),
    speakerNote: $("speaker-device-note"),
    speakerVolume: $("speaker-volume"),
    speakerVolumeRow: $("speaker-volume-row"),
    speakerTestBtn: $("speaker-test-btn"),
    camSelect: $("cam-device-select"),
    envHint: $("audio-env-hint"),
    calibrateResult: $("calibrate-result"),
    welcome: $("call-welcome"),
    greeting: $("call-greeting"),
    starterHooksBar: $("starter-hooks-bar"),
  };
  let micMuted = false;
  let micDeviceId = getStored("mic_device_id", "") || "";
  let camDeviceId = getStored("cam_device_id", "") || "";
  let speakerDeviceId = getStored("speaker_device_id", "") || "";
  let hintTimer = null;
  let levelDecayTimer = null;
  let calibrating = false;
  let calibrateResolve = null;

  function renderPersonaWelcome(persona, { hasHistory = false } = {}) {
    if (!ui.welcome || !ui.greeting || !ui.starterHooksBar) return;
    const greetingText = persona && typeof persona.greeting === "string" ? persona.greeting.trim() : "";
    const hooks =
      persona && Array.isArray(persona.starter_hooks)
        ? persona.starter_hooks.map((h) => String(h || "").trim()).filter(Boolean).slice(0, 3)
        : [];
    if (hasHistory || (!greetingText && hooks.length === 0)) {
      ui.welcome.classList.add("hidden");
      ui.greeting.textContent = "";
      ui.starterHooksBar.innerHTML = "";
      ui.starterHooksBar.classList.add("hidden");
      return;
    }
    ui.greeting.textContent = greetingText;
    ui.greeting.classList.toggle("hidden", !greetingText);
    ui.starterHooksBar.innerHTML = "";
    hooks.forEach((hook) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-hook-chip";
      btn.textContent = hook;
      btn.addEventListener("click", () => {
        onUserInteracted();
        ui.welcome.classList.add("hidden");
        if (pushWebcamFrameFn && performance.now() - lastDetailSentAt > 1200) {
          pushWebcamFrameFn({ force: true, detail: true });
        }
        sendJson({ type: "text_turn", text: hook });
      });
      ui.starterHooksBar.appendChild(btn);
    });
    ui.starterHooksBar.classList.toggle("hidden", hooks.length === 0);
    ui.welcome.classList.remove("hidden");
  }

  const ENV_HINTS = {
    speakers:
      "For a laptop, a webcam mic, or a phone without headphones. The character's own voice is filtered out of what the mic picks up.",
    headphones: "The mic cannot hear the character, so cutting in is quicker.",
    noisy: "A sound has to be louder and last longer before it counts as you speaking.",
    ptt: "The mic only listens while you hold the Hold to Talk button.",
  };

  function updateHint(message = null, { holdMs = 0 } = {}) {
    if (!ui.hint) return;
    clearTimeout(hintTimer);
    hintTimer = null;
    if (message != null) {
      ui.hint.textContent = message;
      ui.hint.classList.add("attention");
      if (holdMs > 0) hintTimer = setTimeout(() => updateHint(), holdMs);
      return;
    }
    ui.hint.classList.remove("attention");
    let text;
    if (!micActive) {
      text = "Turn the mic on to talk, or type a message below.";
    } else if (micMuted) {
      text = "Your mic is off, so the character cannot hear you. The call is still open.";
    } else if (audioEnv === "ptt") {
      text = "Hold the Hold to Talk button while you speak.";
    } else if (webrtcCtrl.isActive() || audioEnv === "headphones") {
      text = "Listening. Just talk, and talk over the character to cut in.";
    } else {
      text = "Listening. Just talk. To cut in while the character is speaking, press Stop talking.";
    }
    ui.hint.textContent = text;
  }

  function setMicUi() {
    const on = micActive && !micMuted;
    els.micBtn.classList.toggle("on", on);
    els.micBtn.classList.toggle("warn", micActive && micMuted);
    els.micBtn.setAttribute("aria-pressed", on ? "true" : "false");
    if (ui.micLabel) ui.micLabel.textContent = on ? "Mic on" : "Mic off";
    if (!on) setMicLevel(0);
    updateHint();
  }

  function setCamUi(on) {
    if (ui.camBtn) {
      ui.camBtn.classList.toggle("on", !!on);
      ui.camBtn.setAttribute("aria-pressed", on ? "true" : "false");
    }
    if (ui.camLabel) ui.camLabel.textContent = on ? "Camera on" : "Camera off";
    if (els.showTellBtn) els.showTellBtn.classList.toggle("hidden", !on);
    if (!on && els.webcamCues) {
      els.webcamCues.innerHTML = "";
      els.webcamCues.classList.add("hidden");
    }
  }

  function renderVisionCues(msg) {
    if (!els.webcamCues) return;
    if (!webcamStream || !msg || !msg.ready) {
      els.webcamCues.classList.add("hidden");
      return;
    }
    // The server decides which cues are on (the same ones the LLM read); this only shows them.
    const pills = Array.isArray(msg.pills) ? msg.pills : [];
    if (pills.length === 0) {
      els.webcamCues.classList.add("hidden");
      return;
    }
    els.webcamCues.innerHTML = "";
    pills.forEach((label) => {
      const span = document.createElement("span");
      span.className = "webcam-cue-pill";
      span.textContent = label;
      els.webcamCues.appendChild(span);
    });
    els.webcamCues.classList.remove("hidden");
    clearTimeout(cueFadeTimer);
    cueFadeTimer = setTimeout(() => {
      if (els.webcamCues) els.webcamCues.classList.add("hidden");
    }, 3500);
  }

  function setSoundUi(muted) {
    els.muteBtn.classList.toggle("on", !muted);
    els.muteBtn.classList.toggle("warn", !!muted);
    els.muteBtn.setAttribute("aria-pressed", muted ? "false" : "true");
    if (ui.muteLabel) ui.muteLabel.textContent = muted ? "Sound off" : "Sound on";
  }

  function setMicLevel(pct) {
    const w = `${Math.max(0, Math.min(100, pct)).toFixed(0)}%`;
    if (ui.micMeterFill) ui.micMeterFill.style.width = w;
    if (ui.micLevelFill) ui.micLevelFill.style.width = w;
  }

  // Level of the audio the server is receiving (its `vad_rms` events), so the bar confirms
  // the whole path from the mic to the app, on either transport.
  function onMicLevel(rms) {
    if (!micActive || micMuted) return;
    const db = 20 * Math.log10(Math.max(Number(rms) || 0, 1e-6));
    setMicLevel(((db + 60) / 45) * 100);
    clearTimeout(levelDecayTimer);
    levelDecayTimer = setTimeout(() => setMicLevel(0), 450);
  }

  function mediaUnavailableReason() {
    if (!window.isSecureContext) {
      return "The microphone and camera only work on a secure page. Open this app with https:// (or on this computer as localhost).";
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return "This browser does not give web pages access to the microphone or camera.";
    }
    return "";
  }

  function explainMediaError(err, kind) {
    const name = (err && err.name) || "";
    if (name === "InsecureContext") return err.message;
    if (name === "NotAllowedError" || name === "SecurityError") {
      return `Access to the ${kind} was blocked. Allow it for this site in the browser settings, then try again.`;
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") return `No ${kind} was found.`;
    if (name === "NotReadableError" || name === "AbortError") {
      return `The ${kind} is in use by another app or could not be started.`;
    }
    return `The ${kind} could not be started (${(err && err.message) || name || "unknown error"}).`;
  }

  // Open a mic or camera, preferring the remembered device and falling back to the default
  // when that device is gone (unplugged, or the browser reset its ids).
  async function getMedia(kind, baseConstraints, deviceId) {
    const blocked = mediaUnavailableReason();
    if (blocked) throw Object.assign(new Error(blocked), { name: "InsecureContext" });
    const key = kind === "microphone" ? "audio" : "video";
    if (deviceId) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          [key]: { ...baseConstraints, deviceId: { exact: deviceId } },
        });
      } catch (err) {
        if (err.name !== "OverconstrainedError" && err.name !== "NotFoundError") throw err;
      }
    }
    return navigator.mediaDevices.getUserMedia({ [key]: baseConstraints });
  }

  async function refreshDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    let devices = [];
    try {
      devices = await navigator.mediaDevices.enumerateDevices();
    } catch (_) {
      return;
    }
    const fill = (select, kind, chosen, fallbackLabel) => {
      if (!select) return;
      // Ids and labels stay blank until the page has been granted access once.
      const list = devices.filter(
        (d) => d.kind === kind && d.deviceId && d.deviceId !== "default" && d.deviceId !== "communications"
      );
      select.innerHTML = "";
      const def = document.createElement("option");
      def.value = "";
      def.textContent = "System default";
      select.appendChild(def);
      list.forEach((d, i) => {
        const opt = document.createElement("option");
        opt.value = d.deviceId;
        opt.textContent = d.label || `${fallbackLabel} ${i + 1}`;
        select.appendChild(opt);
      });
      select.value = list.some((d) => d.deviceId === chosen) ? chosen : "";
    };
    fill(ui.micSelect, "audioinput", micDeviceId, "Microphone");
    fill(ui.camSelect, "videoinput", camDeviceId, "Camera");
    const canPick = audioCtrl.canChooseOutput() && devices.some((d) => d.kind === "audiooutput");
    if (ui.speakerSelect) ui.speakerSelect.classList.toggle("hidden", !canPick);
    if (ui.speakerNote) ui.speakerNote.classList.toggle("hidden", canPick && volumeAdjustable);
    if (canPick) fill(ui.speakerSelect, "audiooutput", speakerDeviceId, "Speaker");
  }

  // iOS fixes a media element's volume at 1 (loudness is the hardware buttons), so a slider
  // there would do nothing for a WebRTC call.
  const volumeAdjustable = (() => {
    try {
      const probe = document.createElement("video");
      probe.volume = 0.5;
      return probe.volume === 0.5;
    } catch (_) {
      return false;
    }
  })();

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
    if (ui.envHint) ui.envHint.textContent = ENV_HINTS[audioEnv] || "";
    updateHint();
  }
  applyAudioEnvUi(audioEnv, { persist: false });

  function applyDumbModeUi(on) {
    const active = !!on;
    if (els.dumbModeBtn) {
      els.dumbModeBtn.textContent = active ? "Dumb AI: ON" : "Dumb AI: OFF";
      els.dumbModeBtn.classList.toggle("btn-primary", active);
      els.dumbModeBtn.classList.toggle("active", active);
      els.dumbModeBtn.classList.toggle("btn-ghost", !active);
    }
  }
  applyDumbModeUi(false);

  function applySaveChatUi(on) {
    const active = !!on;
    if (els.saveChatBtn) {
      els.saveChatBtn.textContent = active ? "Save chat: ON" : "Save chat: OFF";
      els.saveChatBtn.setAttribute("aria-pressed", active ? "true" : "false");
      els.saveChatBtn.classList.toggle("btn-primary", active);
      els.saveChatBtn.classList.toggle("active", active);
      els.saveChatBtn.classList.toggle("btn-ghost", !active);
    }
  }
  applySaveChatUi(false);

  // Close the microphone device entirely. Only needed to switch devices; the Mic button
  // itself just disables the track (see setMicMuted).
  function releaseMic({ restartWebrtc = true } = {}) {
    if (!micActive) return;
    micActive = false;
    micMuted = false;
    const wasWebrtc = webrtcCtrl.isActive();
    if (micNode) micNode.disconnect();
    if (micSink) micSink.disconnect();
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    micNode = null;
    micSink = null;
    micStream = null;
    els.rmsFill.style.width = "0%";
    const sid = getSessionId();
    if (restartWebrtc && wasWebrtc && sid) {
      webrtcCtrl.startWebRTC(sid, { userInteracted: true });
    }
    setMicUi();
    logEvent("Mic released");
  }

  function setMicMuted(muted) {
    micMuted = !!muted;
    // A disabled track keeps sending silence, so the server still hears the pause that
    // ends whatever the caller was saying.
    if (micStream) {
      micStream.getAudioTracks().forEach((t) => {
        t.enabled = !micMuted;
      });
    }
    setMicUi();
    logEvent(micMuted ? "Mic off (call stays open)" : "Mic on");
  }

  async function onMicButton() {
    if (!micActive) {
      await startMic();
      return;
    }
    setMicMuted(!micMuted);
  }

  async function switchMic() {
    if (!micActive) return;
    const wasMuted = micMuted;
    releaseMic({ restartWebrtc: false });
    await startMic();
    if (wasMuted && micActive) setMicMuted(true);
  }

  async function attachWsMicNodes() {
    if (!micStream || micNode) return;
    const audioCtx = audioCtrl.ensureAudioContext();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    const src = audioCtx.createMediaStreamSource(micStream);
    const zeroGain = audioCtx.createGain();
    zeroGain.gain.value = 0.0;
    zeroGain.connect(audioCtx.destination);
    micSink = zeroGain;

    const handlePcmBuffer = (buf) => {
      if (!micActive) return;
      if (!calibrating) {
        if (!pttRecording && audioEnv === "ptt") return;
        // Fix WS headphone barge-in: only half-duplex gate when NOT wearing headphones
        if (!pttRecording && audioEnv !== "headphones" && !audioCtrl.isMuted() && audioCtrl.isAvatarPlayingWsAudio()) {
          return;
        }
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
        if (!calibrating) {
          if (!pttRecording && audioEnv === "ptt") return;
          if (!pttRecording && audioEnv !== "headphones" && !audioCtrl.isMuted() && audioCtrl.isAvatarPlayingWsAudio()) {
            return;
          }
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
  }

  async function startMic() {
    if (micActive) return;
    try {
      onUserInteracted();
      const useAgc = audioEnv !== "headphones";
      micStream = await getMedia(
        "microphone",
        {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: useAgc,
          channelCount: 1,
        },
        micDeviceId
      );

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
          micMuted = false;
          setMicUi();
          refreshDevices();
          logEvent("Mic started over WebRTC Opus (browser AEC active)");
          return;
        }
      }

      await attachWsMicNodes();
      micActive = true;
      micMuted = false;
      setMicUi();
      refreshDevices();
    } catch (err) {
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
      updateHint(explainMediaError(err, "microphone"));
      logEvent(`Mic failed: ${err.name || ""} ${err.message}`);
    }
  }

  function currentVisionGeom() {
    const g = typeof getVisionGeometry === "function" ? getVisionGeometry() : null;
    return {
      patchAlignPx: (g && g.patchAlignPx) || 32,
      minPixels: (g && g.minPixels) || 65536,
      ambientMaxTokens: (g && g.ambientMaxTokens) || 128,
      detailMaxTokens: (g && g.detailMaxTokens) || 260,
      classifierPollMs: (g && g.classifierPollMs) || 400,
      classifierMaxEdge: (g && g.classifierMaxEdge) || 384,
      classifierBackend: (g && g.classifierBackend) || "pixel_diff",
    };
  }

  function configureWebcamTimer() {
    if (webcamTimer) {
      clearInterval(webcamTimer);
      webcamTimer = null;
    }
    if (!webcamStream) return;
    if (visionMode === "smart_kv" || visionMode === "proactive" || visionMode === "show_and_tell") {
      const geom = currentVisionGeom();
      const pollMs =
        geom.classifierBackend && geom.classifierBackend !== "pixel_diff"
          ? Math.max(250, Math.min(2000, geom.classifierPollMs))
          : 1000;
      webcamTimer = setInterval(() => {
        if (pushWebcamFrameFn) pushWebcamFrameFn({ force: false, detail: false });
      }, pollMs);
    }
  }

  async function toggleWebcam(enabled, modeOverride = null) {
    if (!enabled) {
      if (webcamTimer) clearInterval(webcamTimer);
      if (webcamStream) webcamStream.getTracks().forEach((t) => t.stop());
      webcamTimer = null;
      webcamStream = null;
      pushWebcamFrameFn = null;
      captureWebcamDataUrlFn = null;
      lastMotionGray = null;
      lastMotionSentAt = 0;
      lastDetailSentAt = 0;
      visionMode = "off";
      setCamUi(false);
      els.webcamVideo.classList.add("hidden");
      els.wireVisionImg.classList.add("hidden");
      if (els.wireVisionMeta) {
        els.wireVisionMeta.textContent = "";
        els.wireVisionMeta.classList.add("hidden");
      }
      if (els.visionToggle) els.visionToggle.checked = false;
      if (els.visionModeSelect) els.visionModeSelect.value = "off";
      if (els.vdBackend) els.vdBackend.textContent = "idle";
      if (els.vdBars) els.vdBars.innerHTML = "";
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
      webcamStream = await openCamera();
      els.webcamVideo.srcObject = webcamStream;
      els.webcamVideo.classList.remove("hidden");
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      const motionCanvas = document.createElement("canvas");
      motionCanvas.width = 32;
      motionCanvas.height = 32;
      const motionCtx = motionCanvas.getContext("2d", { willReadFrequently: true });

      const captureAligned = ({ detail = false } = {}) => {
        if (!webcamStream || els.webcamVideo.readyState < 2) return null;
        const vw = els.webcamVideo.videoWidth || 640;
        const vh = els.webcamVideo.videoHeight || 480;
        const geom = currentVisionGeom();
        const wantDetail = detail || visionMode === "show_and_tell";
        // Detail captures target exact token budget (e.g. 576x448 or 672x384 for 260 tok)
        // so server prepare_aligned_jpeg_b64 takes its zero-reencode pass-through.
        const maxEdge = wantDetail
          ? getVisionMaxEdge()
          : Math.min(getVisionMaxEdge(), geom.classifierMaxEdge);
        const [cw, ch] = snapDimensionsForVision(vw, vh, {
          maxEdge,
          maxTokens: wantDetail ? geom.detailMaxTokens : geom.ambientMaxTokens,
          alignPx: geom.patchAlignPx,
          minPixels: geom.minPixels,
        });
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw;
          canvas.height = ch;
        }
        ctx.drawImage(els.webcamVideo, 0, 0, cw, ch);
        return canvas.toDataURL("image/jpeg", 0.85);
      };
      captureWebcamDataUrlFn = captureAligned;

      const pushFrame = ({ force = true, detail = false } = {}) => {
        if (!webcamStream || els.webcamVideo.readyState < 2) return;
        const now = performance.now();
        let graySample = null;
        const geom = currentVisionGeom();
        const hasTier1 = geom.classifierBackend && geom.classifierBackend !== "pixel_diff";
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
          if (!force && lastMotionGray) {
            const meanDiff = diffSum / (1024 * 255);
            const elapsedMs = now - lastMotionSentAt;
            const minDiff = hasTier1 ? 0.012 : 0.03;
            const hbMs = hasTier1 ? 4000 : 18000;
            if (meanDiff < minDiff && elapsedMs < hbMs) {
              return;
            }
          }
        }

        const isDetail = !!(detail || force || visionMode === "show_and_tell");
        const dataUrl = captureAligned({ detail: isDetail });
        if (!dataUrl) return;
        if (graySample) {
          lastMotionGray = graySample;
          lastMotionSentAt = now;
        }
        if (isDetail) lastDetailSentAt = now;
        sendJson({ type: "webcam_frame", jpeg_b64: dataUrl, detail: isDetail });
      };
      pushWebcamFrameFn = pushFrame;
      pushFrame({ force: true, detail: true });
      configureWebcamTimer();
      sendJson({ type: "set_config", vision_enabled: true, vision_mode: visionMode });
      setCamUi(true);
      refreshDevices();
      logEvent(`Webcam vision enabled (${visionMode})`);
    } catch (err) {
      visionMode = "off";
      if (els.visionToggle) els.visionToggle.checked = false;
      if (els.visionModeSelect) els.visionModeSelect.value = "off";
      setCamUi(false);
      updateHint(explainMediaError(err, "camera"));
      logEvent(`Webcam failed: ${err.name || ""} ${err.message}`);
    }
  }

  function openCamera() {
    // Without a chosen device, ask for the one facing the caller (the front camera on a phone).
    const base = { width: { ideal: 640 }, height: { ideal: 480 } };
    return getMedia("camera", camDeviceId ? base : { ...base, facingMode: "user" }, camDeviceId);
  }

  // Swap the camera device while it is on. The old one is closed first: phones refuse to
  // open a second camera while one is running.
  async function switchCamera() {
    if (!webcamStream) return;
    webcamStream.getTracks().forEach((t) => t.stop());
    try {
      webcamStream = await openCamera();
      els.webcamVideo.srcObject = webcamStream;
      lastMotionGray = null;
      lastMotionSentAt = 0;
      lastDetailSentAt = 0;
      refreshDevices();
    } catch (err) {
      webcamStream = null;
      await toggleWebcam(false);
      updateHint(explainMediaError(err, "camera"));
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

  function renderCastStrip(characters, activeId) {
    if (els.castStrip) {
      els.castStrip.innerHTML = "";
      characters.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cast-pill" + (c.id === activeId ? " active" : "");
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
      const partners = characters.filter((c) => c.id !== activeId);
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
    els.micBtn.addEventListener("click", onMicButton);
    if (ui.camBtn) {
      ui.camBtn.addEventListener("click", () => {
        onUserInteracted();
        toggleWebcam(!webcamStream);
      });
    }
    if (ui.settingsBtn && ui.settings) {
      ui.settingsBtn.addEventListener("click", () => {
        const open = !ui.settings.classList.toggle("hidden");
        ui.settingsBtn.classList.toggle("open", open);
        ui.settingsBtn.setAttribute("aria-expanded", open ? "true" : "false");
        if (open) refreshDevices();
      });
    }
    if (ui.micSelect) {
      ui.micSelect.addEventListener("change", () => {
        micDeviceId = ui.micSelect.value;
        setStored("mic_device_id", micDeviceId);
        switchMic();
      });
    }
    if (ui.camSelect) {
      ui.camSelect.addEventListener("change", () => {
        camDeviceId = ui.camSelect.value;
        setStored("cam_device_id", camDeviceId);
        switchCamera();
      });
    }
    if (ui.speakerSelect) {
      ui.speakerSelect.addEventListener("change", async () => {
        speakerDeviceId = ui.speakerSelect.value;
        setStored("speaker_device_id", speakerDeviceId);
        onUserInteracted();
        audioCtrl.ensureAudioContext();
        await audioCtrl.setOutputDevice(speakerDeviceId);
      });
    }
    if (ui.speakerVolume) {
      ui.speakerVolume.addEventListener("input", () => {
        const pct = Number(ui.speakerVolume.value);
        audioCtrl.setVolume(pct / 100);
        setStored("speaker_volume", String(pct));
      });
    }
    if (ui.speakerTestBtn) {
      ui.speakerTestBtn.addEventListener("click", () => {
        onUserInteracted();
        audioCtrl.playTestTone();
      });
    }
    if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
      navigator.mediaDevices.addEventListener("devicechange", refreshDevices);
    }

    // Remembered speaker settings.
    const storedVolume = Number(getStored("speaker_volume", "100"));
    const volumePct = Number.isFinite(storedVolume) ? Math.max(0, Math.min(100, storedVolume)) : 100;
    audioCtrl.setVolume(volumePct / 100);
    if (ui.speakerVolume) ui.speakerVolume.value = String(volumePct);
    if (ui.speakerVolumeRow) ui.speakerVolumeRow.classList.toggle("hidden", !volumeAdjustable);
    if (ui.speakerNote && !volumeAdjustable) {
      ui.speakerNote.textContent =
        "On this device, pick the output in Control Centre and set loudness with the volume buttons.";
    }
    if (speakerDeviceId) audioCtrl.setOutputDevice(speakerDeviceId);
    setSoundUi(audioCtrl.isMuted());
    setCamUi(false);
    setMicUi();
    refreshDevices();
    els.interruptBtn.addEventListener("click", () => {
      audioCtrl.resetAudioQueue();
      sendJson({ type: "abort" });
    });
    els.muteBtn.addEventListener("click", () => {
      onUserInteracted();
      setSoundUi(audioCtrl.setMuted(!audioCtrl.isMuted()));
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
    if (els.saveChatBtn) {
      els.saveChatBtn.addEventListener("click", () => {
        const next = !els.saveChatBtn.classList.contains("active");
        applySaveChatUi(next);
        sendJson({ type: "set_config", save_conversations: next });
        logEvent(`Save conversations -> ${next ? "ON" : "OFF"}`);
        updateHint(
          next
            ? "Saving this conversation. Turn off anytime or delete it from Workshop."
            : "Not saving this conversation (memories still extract automatically).",
          { holdMs: 5000 }
        );
      });
    }
    if (els.learnChatBtn) {
      els.learnChatBtn.addEventListener("click", async () => {
        const charId = typeof getActiveCharacterId === "function" ? getActiveCharacterId() : "";
        if (!charId) {
          updateHint("No active character to save memories for yet.", { holdMs: 4000 });
          return;
        }
        const profileId = typeof getProfileId === "function" ? getProfileId() : "family";
        els.learnChatBtn.disabled = true;
        const prevLabel = els.learnChatBtn.textContent;
        els.learnChatBtn.textContent = "Learning...";
        try {
          const res = await dreamCharacterMemories(charId, profileId);
          const added = Array.isArray(res.added) ? res.added.length : 0;
          if (res.skipped && res.reason === "no_new_turns") {
            updateHint("Nothing new in this conversation to remember yet.", { holdMs: 5000 });
          } else if (res.skipped && res.reason === "memory_disabled") {
            updateHint("Memories are turned off for this character.", { holdMs: 5000 });
          } else if (added > 0) {
            updateHint(
              `Remembered ${added} new ${added === 1 ? "fact" : "facts"} in Workshop (transcript not saved).`,
              { holdMs: 6000 }
            );
            logEvent(`Learned ${added} new memory fact(s) for ${charId}`);
            onMemoriesUpdated?.();
          } else {
            updateHint("Checked this chat — no new lasting facts to add.", { holdMs: 5000 });
          }
        } catch (err) {
          const msg = String(err?.message || err || "failed");
          updateHint(
            msg.includes("409") || msg.toLowerCase().includes("active")
              ? "Wait until the character finishes speaking, then try Learn from chat again."
              : `Could not learn from this chat: ${msg}`,
            { holdMs: 6000 }
          );
          logEvent(`Learn from chat failed: ${msg}`);
        } finally {
          els.learnChatBtn.disabled = false;
          els.learnChatBtn.textContent = prevLabel || "Learn from chat";
        }
      });
    }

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
        els.calibrateBtn.textContent = "Listening...";
        if (ui.calibrateResult) ui.calibrateResult.textContent = "Listening to the room. Stay quiet for a moment.";
        try {
          const waitForRoomCalibrated = () =>
            new Promise((resolve) => {
              let settled = false;
              const finish = (ok) => {
                if (settled) return;
                settled = true;
                clearTimeout(timer);
                if (calibrateResolve === onDone) calibrateResolve = null;
                resolve(ok);
              };
              const onDone = () => finish(true);
              calibrateResolve = onDone;
              const timer = setTimeout(() => {
                sendJson({ type: "cancel_calibrate_room" });
                finish(false);
              }, 4000);
            });

          if (micActive && !micMuted) {
            // Reuses live WebRTC or AudioWorklet mic stream cleanly (safe for iOS AVAudioSession)
            calibrating = true;
            logEvent("Calibrating room noise floor via live mic stream...");
            const waitP = waitForRoomCalibrated();
            sendJson({ type: "start_calibrate_room", duration_ms: 1500 });
            const ok = await waitP;
            if (!ok && ui.calibrateResult) {
              ui.calibrateResult.textContent = "Calibration timed out before room audio arrived. Check your microphone and try again.";
            }
          } else {
            const tempStream = await getMedia("microphone", { echoCancellation: false, noiseSuppression: false, channelCount: 1 }, micDeviceId);
            const pcmChunks = [];
            const floatParts = [];
            let ctx = null;
            let src = null;
            let zero = null;
            let node = null;
            try {
              ctx = audioCtrl.ensureAudioContext();
              if (ctx.state === "suspended") await ctx.resume();
              src = ctx.createMediaStreamSource(tempStream);
              zero = ctx.createGain();
              zero.gain.value = 0.0;
              zero.connect(ctx.destination);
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
            } finally {
              if (node) {
                try {
                  node.disconnect();
                } catch (_) {}
              }
              if (zero) {
                try {
                  zero.disconnect();
                } catch (_) {}
              }
              if (src) {
                try {
                  src.disconnect();
                } catch (_) {}
              }
              tempStream.getTracks().forEach((t) => t.stop());
            }
            const totalPcm = pcmChunks.reduce((acc, a) => acc + a.length, 0);
            const totalF = floatParts.reduce((acc, a) => acc + a.length, 0);
            if (totalPcm === 0 && totalF === 0) {
              if (ui.calibrateResult) {
                ui.calibrateResult.textContent = "No microphone audio captured for calibration. Check your microphone and try again.";
              }
              return;
            }
            const waitP = waitForRoomCalibrated();
            if (totalPcm > 0) {
              const merged = new Int16Array(totalPcm);
              let off = 0;
              for (const c of pcmChunks) {
                merged.set(c, off);
                off += c.length;
              }
              sendJson({ type: "calibrate_room", pcm16_b64: int16BufferToBase64(merged.buffer), sample_rate: 16000 });
            } else {
              const flat = new Float32Array(totalF);
              let foff = 0;
              for (const p of floatParts) {
                flat.set(p, foff);
                foff += p.length;
              }
              sendJson({ type: "calibrate_room", pcm16_b64: downsampleTo16kPcm16(flat, ctx.sampleRate), sample_rate: 16000 });
            }
            logEvent("Sent 1.5s room silence sample for VAD calibration");
            const ok = await waitP;
            if (!ok && ui.calibrateResult) {
              ui.calibrateResult.textContent = "Calibration timed out before the server responded. Try again.";
            }
          }
        } catch (err) {
          if (ui.calibrateResult) ui.calibrateResult.textContent = explainMediaError(err, "microphone");
          logEvent(`Room calibration failed: ${err.message}`);
        } finally {
          calibrating = false;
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
        if (!micActive) await startMic();
        else if (micMuted) setMicMuted(false);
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
        if (pushWebcamFrameFn && performance.now() - lastDetailSentAt > 1200) {
          pushWebcamFrameFn({ force: true, detail: true });
        }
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
      if (pushWebcamFrameFn && performance.now() - lastDetailSentAt > 1200) {
        pushWebcamFrameFn({ force: true, detail: true });
      }
      els.textInput.value = "";
      sendJson({ type: "text_turn", text });
    });

    if (els.showTellBtn) {
      els.showTellBtn.addEventListener("click", () => {
        onUserInteracted();
        if (!webcamStream || !captureWebcamDataUrlFn) return;
        const dataUrl = captureWebcamDataUrlFn({ detail: true });
        if (!dataUrl) return;
        const typed = els.textInput ? els.textInput.value.trim() : "";
        if (typed && els.textInput) els.textInput.value = "";
        sendJson({ type: "show_and_tell", jpeg_b64: dataUrl, text: typed });
        logEvent(typed ? `Show & Tell sent with prompt: "${typed}"` : "Show & Tell detail frame sent");
      });
    }

    els.portraitInput.addEventListener("change", () => {
      const file = els.portraitInput.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        sendJson({ type: "set_config", portrait_b64: reader.result });
        logEvent(`Uploaded custom portrait (${file.name})`);
      };
      reader.readAsDataURL(file);
      els.portraitInput.value = "";
    });
  }

  return {
    bindEvents,
    toggleWebcam,
    setVisionMode,
    renderVisionCues,
    refreshWebcamTimer: configureWebcamTimer,
    pushWebcamFrame: (opts = { force: true }) => {
      if (pushWebcamFrameFn) pushWebcamFrameFn(opts);
    },
    renderCastStrip,
    applyAudioEnvUi,
    hasMicNode: () => !!micNode,
    getActiveMicMedia: () => {
      if (!micActive || !micStream) return { micTrack: null, micMediaStream: null };
      const track = micStream.getAudioTracks().find((t) => t.readyState === "live") || null;
      return track
        ? { micTrack: track, micMediaStream: micStream }
        : { micTrack: null, micMediaStream: null };
    },
    ensureMicTransportFallback: async () => {
      if (!micActive || micNode || !micStream) return false;
      await attachWsMicNodes();
      return !!micNode;
    },
    onMicLevel,
    refreshCallHint: () => updateHint(),
    renderPersonaWelcome,
    isWebcamActive: () => !!webcamStream,
    getVisionMode: () => visionMode,
    onRoomCalibrated: (msg) => {
      if (calibrateResolve) {
        const done = calibrateResolve;
        calibrateResolve = null;
        done();
      }
      if (!ui.calibrateResult) return;
      const db = Number(msg && msg.ambient_db);
      const room = !Number.isFinite(db)
        ? ""
        : db <= -50
          ? "The room is quiet. "
          : db <= -38
            ? "There is some background noise. "
            : "The room is noisy. ";
      ui.calibrateResult.textContent = `${room}Listening has been adjusted to match. Measure again if you move somewhere else.`;
    },
    onHistoryCleared: (reason = "") => {
      updateHint(
        reason === "conversation_deleted"
          ? "Saved conversation deleted. Starting fresh."
          : "New conversation started. Memories saved in the Workshop are kept.",
        { holdMs: 6000 }
      );
    },
    getAudioEnv: () => audioEnv,
    hasStoredAudioEnv: () => !!storedAudioEnv,
  };
}
