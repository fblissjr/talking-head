// How long the last caption stays up after the final frame of a turn has played.
const CAPTION_LINGER_SEC = 0.6;

export function createAudioController({ avatarImgEl, videoStatsEl, avatarVideoEl, onCaption, onFrameShown, onPlaybackEnd }) {
  let audioCtx = null;
  let masterGainNode = null;
  // Listener volume (0..1) and the momentary duck applied while the caller may be cutting in.
  // The gain node carries their product; the <video> used by WebRTC carries the volume only
  // (its ducking happens on the server).
  let outputVolume = 1.0;
  let duckGain = 1.0;
  let outputDeviceId = "";

  function targetGain() {
    return audioMuted ? 0.0 : outputVolume * duckGain;
  }
  let recordDestNode = null;
  let pcmPlayerNode = null;
  let pcmPlayerLoading = false;
  let pcmPlayerAvailable = true;
  const pcmPlayerPending = [];
  let nextAudioTime = 0;
  let turnClockOrigin = null;
  const activeAudioSources = new Set();
  const pendingFrames = [];
  let audioMuted = false;
  let wsTurnInFlight = false;
  let wsTurnAudioStarted = false;
  // When the current reply's last scheduled audio ends, in media-clock seconds.
  let turnEnd = null;
  let wsWorkletPlaying = false;
  // Caption cues for the WebSocket transport. A cue names the offset (ms into the turn's
  // audio) where its clause starts; it is pinned to the play time of the first frame at or
  // past that offset, so the text appears with the words even when playback stalls.
  const captionCues = [];
  let captionHideAt = null;

  function showCaption(text) {
    if (typeof onCaption === "function") onCaption(text);
  }

  function clearCaptions() {
    captionCues.length = 0;
    captionHideAt = null;
    showCaption(null);
  }
  let wsPlaybackCooldownUntil = 0;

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
              wsPlaybackCooldownUntil = Math.max(wsPlaybackCooldownUntil, performance.now() + 700);
            }
          }
        };
        node.connect(masterGainNode || audioCtx.destination);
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
      masterGainNode = audioCtx.createGain();
      masterGainNode.gain.value = targetGain();
      masterGainNode.connect(audioCtx.destination);
      if (outputDeviceId && typeof audioCtx.setSinkId === "function") {
        audioCtx.setSinkId(outputDeviceId).catch(() => {});
      }
      const delta = audioCtx.currentTime - prevNow;
      nextAudioTime = audioCtx.currentTime;
      if (turnClockOrigin != null) turnClockOrigin += delta;
      for (const f of pendingFrames) f.playAt += delta;
      for (const cue of captionCues) {
        if (cue.playAt != null) cue.playAt += delta;
      }
      if (captionHideAt != null) captionHideAt += delta;
      if (turnEnd != null) turnEnd.at += delta;
      ensurePcmPlayer();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
    return audioCtx;
  }

  function resetAudioQueue() {
    for (const src of activeAudioSources) {
      try {
        src.stop();
        src.disconnect();
      } catch (_) {}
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
    turnEnd = null;
    wsTurnAudioStarted = false;
    clearCaptions();
    nextAudioTime = mediaClockSec() - 1.0;
    duckGain = 1.0;
    if (audioCtx && masterGainNode) {
      masterGainNode.gain.cancelScheduledValues(audioCtx.currentTime);
      masterGainNode.gain.setValueAtTime(targetGain(), audioCtx.currentTime);
    }
  }

  function setDuckGain(gain) {
    duckGain = Math.max(0.05, Math.min(1.0, Number(gain) || 1.0));
    const target = targetGain();
    if (audioCtx && masterGainNode) {
      const t = audioCtx.currentTime;
      masterGainNode.gain.cancelScheduledValues(t);
      masterGainNode.gain.setValueAtTime(masterGainNode.gain.value, t);
      masterGainNode.gain.linearRampToValueAtTime(target, t + 0.05);
    }
    // WebRTC video element audio is ducked server-side by MediaSyncBridge.set_duck_gain().
  }

  function isAvatarPlayingWsAudio() {
    // A turn only counts once its audio has started arriving. Before that the avatar is
    // silent (transcribing, thinking), and gating the mic there dropped whatever the caller
    // said next.
    if (wsTurnInFlight && wsTurnAudioStarted) return true;
    if (wsWorkletPlaying) return true;
    if (pcmPlayerPending.length > 0) return true;
    if (activeAudioSources.size > 0) return true;
    if (performance.now() < wsPlaybackCooldownUntil) return true;
    if (audioCtx && nextAudioTime > audioCtx.currentTime - 0.5) return true;
    return false;
  }

  function schedulePcm16Base64(b64, sampleRate) {
    const now = mediaClockSec();
    if (!b64) return { playAt: null, duration: 0 };
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const samples = bytes.length / 2;
    if (samples === 0) return { playAt: null, duration: 0 };
    const duration = samples / sampleRate;

    if (audioMuted) {
      if (nextAudioTime < now + 0.015) nextAudioTime = now + 0.03;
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

    if (nextAudioTime < ctxNow + 0.015) nextAudioTime = ctxNow + 0.03;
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
    src.connect(masterGainNode || audioCtx.destination);
    activeAudioSources.add(src);
    src.onended = () => {
      activeAudioSources.delete(src);
      src.disconnect();
    };
    src.start(playAt);
    nextAudioTime += buffer.duration;
    return { playAt, duration: buffer.duration };
  }

  function handleWsFrame(msg, activeTurnId) {
    const statsText = msg.is_idle
      ? `idle · ${msg.backend}`
      : `${msg.backend} · ${msg.render_ms}ms (${msg.fps} fps)`;
    if (msg.is_idle) {
      const now = mediaClockSec();
      if (pendingFrames.length === 0 && now >= nextAudioTime - 0.02 && msg.jpeg_b64) {
        avatarImgEl.src = `data:image/jpeg;base64,${msg.jpeg_b64}`;
        videoStatsEl.textContent = statsText;
      }
      return;
    }
    if (msg.turn_id !== activeTurnId) return;
    if (msg.pcm16_b64) wsTurnAudioStarted = true;
    const { playAt } = schedulePcm16Base64(msg.pcm16_b64, msg.sample_rate || 24000);
    let framePlayAt = playAt;
    if (framePlayAt == null) {
      if (turnClockOrigin == null) turnClockOrigin = mediaClockSec() + 0.03;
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
    const frameEndMs = (msg.pts_ms || 0) + (msg.duration_ms || 40);
    for (const cue of captionCues) {
      if (cue.playAt == null && cue.turnId === msg.turn_id && cue.startMs < frameEndMs) {
        cue.playAt = framePlayAt;
      }
    }
    if (msg.is_turn_final) {
      const frameEnd = framePlayAt + (msg.duration_ms || 40) / 1000.0;
      captionHideAt = frameEnd + CAPTION_LINGER_SEC;
      // A settle frame (the mouth closing after speech) can be the final one; playback ends
      // with the audio, not with that visual tail.
      turnEnd = { turnId: msg.turn_id, at: msg.is_settle ? nextAudioTime : Math.max(frameEnd, nextAudioTime) };
    }
  }

  function addCaptionCue(turnId, startMs, text) {
    captionHideAt = null;
    captionCues.push({ turnId, startMs: Number(startMs) || 0, text, playAt: null });
  }

  function setCaptionEnd(turnId, endMs) {
    // Fallback for renderers that never flag a final frame.
    if (captionHideAt == null && turnClockOrigin != null) {
      captionHideAt = turnClockOrigin + (Number(endMs) || 0) / 1000.0 + CAPTION_LINGER_SEC;
    }
  }

  function pumpCaptions(now) {
    let due = null;
    while (captionCues.length > 0 && captionCues[0].playAt != null && captionCues[0].playAt <= now + 0.004) {
      due = captionCues.shift();
    }
    if (due) showCaption(due.text);
    if (captionHideAt != null && captionCues.length === 0 && now >= captionHideAt) {
      captionHideAt = null;
      showCaption(null);
    }
  }

  function pumpVideoQueue() {
    const now = mediaClockSec();
    let latestDue = null;
    while (pendingFrames.length > 0 && pendingFrames[0].playAt <= now + 0.004) {
      latestDue = pendingFrames.shift();
    }
    if (latestDue) {
      avatarImgEl.src = `data:image/jpeg;base64,${latestDue.jpeg_b64}`;
      videoStatsEl.textContent = latestDue.statsText;
      onFrameShown?.(latestDue.turnId);
    }
    if (turnEnd && now >= turnEnd.at) {
      const ended = turnEnd.turnId;
      turnEnd = null;
      onPlaybackEnd?.(ended);
    }
    pumpCaptions(now);
    requestAnimationFrame(pumpVideoQueue);
  }
  requestAnimationFrame(pumpVideoQueue);

  return {
    getAudioContext: () => audioCtx,
    getMasterGainNode: () => masterGainNode,
    getRecordingAudioStream: () => {
      ensureAudioContext();
      if (!audioCtx || !masterGainNode || typeof audioCtx.createMediaStreamDestination !== "function") {
        return null;
      }
      if (!recordDestNode) {
        recordDestNode = audioCtx.createMediaStreamDestination();
        masterGainNode.connect(recordDestNode);
      }
      return recordDestNode.stream;
    },
    ensureAudioContext,
    resetAudioQueue,
    setDuckGain,
    isAvatarPlayingWsAudio,
    handleWsFrame,
    addCaptionCue,
    setCaptionEnd,
    setTurnInFlight: (val) => {
      wsTurnInFlight = !!val;
      if (!val) {
        wsPlaybackCooldownUntil = Math.max(wsPlaybackCooldownUntil, performance.now() + 700);
      }
    },
    isMuted: () => audioMuted,
    setMuted: (muted) => {
      audioMuted = !!muted;
      avatarVideoEl.muted = audioMuted;
      if (audioCtx && masterGainNode) {
        const t = audioCtx.currentTime;
        masterGainNode.gain.cancelScheduledValues(t);
        masterGainNode.gain.setValueAtTime(targetGain(), t);
      }
      return audioMuted;
    },
    setVolume: (value) => {
      outputVolume = Math.max(0.0, Math.min(1.0, Number(value)));
      if (!Number.isFinite(outputVolume)) outputVolume = 1.0;
      try {
        // iOS ignores this (volume there is the hardware buttons); harmless elsewhere.
        avatarVideoEl.volume = outputVolume;
      } catch (_) {}
      if (audioCtx && masterGainNode) {
        const t = audioCtx.currentTime;
        masterGainNode.gain.cancelScheduledValues(t);
        masterGainNode.gain.setValueAtTime(targetGain(), t);
      }
      return outputVolume;
    },
    // Whether this browser lets a page pick the output device at all (Safari does not).
    canChooseOutput: () =>
      typeof HTMLMediaElement !== "undefined" && "setSinkId" in HTMLMediaElement.prototype,
    setOutputDevice: async (deviceId) => {
      outputDeviceId = deviceId || "";
      let applied = false;
      try {
        if (typeof avatarVideoEl.setSinkId === "function") {
          await avatarVideoEl.setSinkId(outputDeviceId);
          applied = true;
        }
      } catch (_) {}
      try {
        if (audioCtx && typeof audioCtx.setSinkId === "function") {
          await audioCtx.setSinkId(outputDeviceId);
          applied = true;
        }
      } catch (_) {}
      return applied;
    },
    // A short tone through the same volume and output device the character's voice uses.
    playTestTone: () => {
      const ctx = ensureAudioContext();
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      const t = ctx.currentTime;
      osc.type = "sine";
      osc.frequency.setValueAtTime(587.33, t);
      osc.frequency.setValueAtTime(783.99, t + 0.22);
      env.gain.setValueAtTime(0.0001, t);
      env.gain.exponentialRampToValueAtTime(0.25, t + 0.03);
      env.gain.exponentialRampToValueAtTime(0.0001, t + 0.6);
      osc.connect(env);
      env.connect(masterGainNode || ctx.destination);
      osc.start(t);
      osc.stop(t + 0.65);
    },
    suspendIfIdle: (micNodeActive) => {
      if (audioCtx && !micNodeActive && audioCtx.state === "running") {
        audioCtx.suspend().catch(() => {});
      }
    },
  };
}
