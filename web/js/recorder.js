/** Browser highlight clip recorder (canvas + mixed Web Audio / WebRTC audio -> MP4/WebM). */

export function createClipRecorder({ els, audioCtrl, webrtcCtrl, logEvent }) {
  let recording = false;
  let mediaRecorder = null;
  let drawTimer = null;
  let autoStopTimer = null;
  let chunks = [];
  let lastClipUrl = null;

  function pickMimeType() {
    if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) {
      return "";
    }
    const candidates = [
      "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
      "video/mp4",
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm",
    ];
    return candidates.find((c) => MediaRecorder.isTypeSupported(c)) || "";
  }

  function updateButtonUi(active) {
    if (!els.recordClipBtn) return;
    els.recordClipBtn.textContent = active ? "Stop & Save Clip" : "Record Clip";
    els.recordClipBtn.classList.toggle("active", active);
  }

  function stop() {
    if (!recording) return;
    recording = false;
    if (drawTimer) {
      clearInterval(drawTimer);
      drawTimer = null;
    }
    if (autoStopTimer) {
      clearTimeout(autoStopTimer);
      autoStopTimer = null;
    }
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      try {
        mediaRecorder.stop();
      } catch (_) {}
    }
    updateButtonUi(false);
  }

  function start() {
    if (typeof MediaRecorder === "undefined") {
      logEvent("Highlight clip recording not supported by this browser.");
      return false;
    }
    audioCtrl?.ensureAudioContext?.();

    function resolveCanvasSize() {
      const vid = els.avatarVideo;
      const img = els.avatarImg;
      let sw = 0;
      let sh = 0;
      if (webrtcCtrl?.isActive() && vid && vid.readyState >= 2 && vid.videoWidth > 0) {
        sw = vid.videoWidth;
        sh = vid.videoHeight;
      } else if (img && img.naturalWidth > 0) {
        sw = img.naturalWidth;
        sh = img.naturalHeight;
      }
      if (!sw || !sh) return [512, 512];
      const maxEdge = 720;
      const scale = Math.min(1.0, maxEdge / Math.max(sw, sh));
      const w = Math.max(2, Math.round((sw * scale) / 2) * 2);
      const h = Math.max(2, Math.round((sh * scale) / 2) * 2);
      return [w, h];
    }

    const [cw, ch] = resolveCanvasSize();
    const canvas = document.createElement("canvas");
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    if (!ctx || typeof canvas.captureStream !== "function") {
      logEvent("Canvas captureStream unavailable in this browser.");
      return false;
    }

    const drawSourceFit = (source, sw, sh) => {
      const scale = Math.min(canvas.width / sw, canvas.height / sh);
      const dw = sw * scale;
      const dh = sh * scale;
      const dx = (canvas.width - dw) / 2;
      const dy = (canvas.height - dh) / 2;
      ctx.drawImage(source, dx, dy, dw, dh);
    };

    const drawFrame = () => {
      ctx.fillStyle = "#0e1320";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const vid = els.avatarVideo;
      const img = els.avatarImg;
      if (webrtcCtrl?.isActive() && vid && vid.readyState >= 2 && vid.videoWidth > 0) {
        drawSourceFit(vid, vid.videoWidth, vid.videoHeight);
      } else if (img && img.naturalWidth > 0) {
        drawSourceFit(img, img.naturalWidth, img.naturalHeight);
      }
      const capText = (els.caption?.textContent || "").trim();
      if (capText) {
        ctx.fillStyle = "rgba(9, 13, 24, 0.72)";
        ctx.fillRect(24, canvas.height - 62, canvas.width - 48, 44);
        ctx.fillStyle = "#f2f5fc";
        ctx.font = "600 15px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(capText.slice(-76), canvas.width / 2, canvas.height - 34);
      }
    };
    drawFrame();
    drawTimer = setInterval(drawFrame, Math.round(1000 / 24));

    const outStream = new MediaStream();
    const vStream = canvas.captureStream(24);
    vStream.getVideoTracks().forEach((t) => outStream.addTrack(t));

    const webrtcAudioTracks =
      webrtcCtrl?.isActive() && els.avatarVideo?.srcObject
        ? els.avatarVideo.srcObject.getAudioTracks()
        : [];
    if (webrtcAudioTracks.length > 0) {
      outStream.addTrack(webrtcAudioTracks[0]);
    } else {
      const audioStream = audioCtrl?.getRecordingAudioStream?.();
      if (audioStream) {
        audioStream.getAudioTracks().forEach((t) => outStream.addTrack(t));
      }
    }

    const mimeType = pickMimeType();
    chunks = [];
    try {
      mediaRecorder = mimeType
        ? new MediaRecorder(outStream, { mimeType })
        : new MediaRecorder(outStream);
    } catch (err) {
      clearInterval(drawTimer);
      drawTimer = null;
      logEvent(`Clip recorder failed to start: ${err.message}`);
      return false;
    }

    mediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) chunks.push(ev.data);
    };
    mediaRecorder.onstop = () => {
      outStream.getTracks().forEach((t) => {
        try {
          if (t.kind === "video") t.stop();
        } catch (_) {}
      });
      if (chunks.length === 0) return;
      const finalType = mediaRecorder.mimeType || mimeType || "video/webm";
      const ext = finalType.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(chunks, { type: finalType });
      chunks = [];
      if (lastClipUrl) URL.revokeObjectURL(lastClipUrl);
      const url = URL.createObjectURL(blob);
      lastClipUrl = url;
      const filename = `talking-head-clip-${Date.now()}.${ext}`;
      if (els.downloadClipLink) {
        els.downloadClipLink.href = url;
        els.downloadClipLink.download = filename;
        els.downloadClipLink.textContent = `Download .${ext}`;
        els.downloadClipLink.classList.remove("hidden");
      }
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      logEvent(`Saved highlight clip (${(blob.size / 1024).toFixed(0)} KiB .${ext})`);
    };

    recording = true;
    mediaRecorder.start(250);
    updateButtonUi(true);
    autoStopTimer = setTimeout(() => {
      if (recording) stop();
    }, 30000);
    logEvent(`Recording highlight clip (${mimeType || "default"})...`);
    return true;
  }

  return {
    isRecording: () => recording,
    toggle: () => (recording ? stop() : start()),
    stop,
  };
}
