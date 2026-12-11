import { profileHeaders, triggerAuthReload } from "./api.js";

export function createWebRTCController({ avatarVideoEl, audioCtrl, logEvent, onStateChange }) {
  let pc = null;
  let webrtcActive = false;
  let webrtcFailedOnce = false;
  let currentSessionId = null;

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

  async function stopWebRTC({ notifyServer = false } = {}) {
    webrtcActive = false;
    if (pc) {
      try {
        pc.onconnectionstatechange = null;
        pc.oniceconnectionstatechange = null;
        pc.ontrack = null;
        pc.close();
      } catch (_) {}
      pc = null;
    }
    avatarVideoEl.onloadeddata = null;
    avatarVideoEl.onplaying = null;
    avatarVideoEl.srcObject = null;
    avatarVideoEl.classList.remove("is-live");
    onStateChange?.(false);
    if (notifyServer && currentSessionId) {
      fetch(`/api/webrtc/${encodeURIComponent(currentSessionId)}`, {
        method: "DELETE",
        redirect: "manual",
        headers: profileHeaders(),
      }).catch(() => {});
    }
  }

  async function startWebRTC(sid, { micTrack = null, micMediaStream = null, userInteracted = false, micNodeActive = false } = {}) {
    currentSessionId = sid;
    if (!window.RTCPeerConnection || !sid) return false;
    await stopWebRTC({ notifyServer: false });

    const peer = new RTCPeerConnection();
    pc = peer;
    const remoteStream = new MediaStream();

    if (micTrack) {
      peer.addTransceiver(micTrack, {
        direction: "sendrecv",
        streams: micMediaStream ? [micMediaStream] : [],
      });
    } else {
      peer.addTransceiver("audio", { direction: "recvonly" });
    }
    peer.addTransceiver("video", { direction: "recvonly" });

    peer.ontrack = (ev) => {
      remoteStream.addTrack(ev.track);
      if (avatarVideoEl.srcObject !== remoteStream) {
        avatarVideoEl.srcObject = remoteStream;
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
        redirect: "manual",
        headers: { ...profileHeaders(), "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sid,
          sdp: peer.localDescription.sdp,
          type: peer.localDescription.type,
        }),
      });
      if (resp.type === "opaqueredirect" || resp.status === 401 || resp.status === 403) {
        triggerAuthReload();
        return false;
      }
      if (!resp.ok) {
        const msg = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${msg.slice(0, 160)}`);
      }
      const answer = await resp.json();
      if (pc !== peer) return false;
      await peer.setRemoteDescription(answer);

      const connected = await new Promise((resolve) => {
        if (isPeerConnected(peer)) return resolve(true);
        if (isPeerFailed(peer)) return resolve(false);
        const timer = setTimeout(() => resolve(false), 2500);
        const onState = () => {
          if (pc !== peer) {
            clearTimeout(timer);
            return resolve(false);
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
        throw new Error(`ICE did not connect (conn=${peer.connectionState}, ice=${peer.iceConnectionState})`);
      }

      webrtcActive = true;
      webrtcFailedOnce = false;
      audioCtrl.suspendIfIdle(micNodeActive);

      avatarVideoEl.srcObject = remoteStream;
      avatarVideoEl.muted = audioCtrl.isMuted() || !userInteracted;
      const revealVideoIfReady = () => {
        if (pc !== peer || !webrtcActive) return;
        if (avatarVideoEl.videoWidth > 0 && avatarVideoEl.videoHeight > 0) {
          avatarVideoEl.classList.add("is-live");
        }
      };
      avatarVideoEl.onloadeddata = revealVideoIfReady;
      avatarVideoEl.onplaying = revealVideoIfReady;
      await avatarVideoEl.play().catch(async () => {
        avatarVideoEl.muted = true;
        await avatarVideoEl.play().catch(() => {});
        logEvent("Tap anywhere or turn the mic on to unmute WebRTC speaker audio");
      });
      revealVideoIfReady();

      setTimeout(() => {
        if (pc === peer && webrtcActive && avatarVideoEl.videoWidth === 0) {
          logEvent("WebRTC video decoded 0 frames after 3.5s; falling back to WS-PTS");
          stopWebRTC({ notifyServer: true });
        }
      }, 3500);

      const onDrop = () => {
        if (pc === peer && webrtcActive && isPeerFailed(peer)) {
          logEvent(`WebRTC dropped (conn=${peer.connectionState}); falling back to WS-PTS`);
          stopWebRTC({ notifyServer: true });
        }
      };
      peer.onconnectionstatechange = onDrop;
      peer.oniceconnectionstatechange = onDrop;

      onStateChange?.(true);
      logEvent("WebRTC media connected (browser <video> AEC enabled)");
      return true;
    } catch (err) {
      webrtcFailedOnce = true;
      logEvent(`WebRTC unavailable (${err.message}); using WS-PTS AudioWorklet`);
      await stopWebRTC({ notifyServer: true });
      return false;
    }
  }

  return {
    getPeerConnection: () => (webrtcActive ? pc : null),
    isActive: () => webrtcActive,
    hasFailedOnce: () => webrtcFailedOnce,
    startWebRTC,
    stopWebRTC,
  };
}
