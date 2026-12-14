import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createWebRTCController } from "../../web/js/webrtc.js";

describe("web/js/webrtc.js", () => {
  const prevWindow = globalThis.window;
  const prevRtc = globalThis.RTCPeerConnection;
  const prevStream = globalThis.MediaStream;
  const prevFetch = globalThis.fetch;

  let peers = [];

  class FakePeerConnection {
    constructor() {
      this.iceGatheringState = "complete";
      this.connectionState = "new";
      this.iceConnectionState = "new";
      this.localDescription = { sdp: "v=0", type: "offer" };
      this.closed = false;
      this.onicegatheringstatechange = null;
      this.onconnectionstatechange = null;
      this.oniceconnectionstatechange = null;
      this.ontrack = null;
      peers.push(this);
    }

    addTransceiver() {}

    async createOffer() {
      return { sdp: "v=0", type: "offer" };
    }

    async setLocalDescription(desc) {
      this.localDescription = desc;
    }

    async setRemoteDescription() {
      this.connectionState = "connected";
      this.iceConnectionState = "connected";
    }

    close() {
      this.closed = true;
      this.connectionState = "closed";
      this.iceConnectionState = "closed";
    }
  }

  class FakeMediaStream {
    addTrack() {}
  }

  beforeEach(() => {
    peers = [];
    globalThis.RTCPeerConnection = FakePeerConnection;
    globalThis.MediaStream = FakeMediaStream;
    globalThis.window = {
      RTCPeerConnection: FakePeerConnection,
      location: { reload() {} },
    };
  });

  afterEach(() => {
    globalThis.window = prevWindow;
    globalThis.RTCPeerConnection = prevRtc;
    globalThis.MediaStream = prevStream;
    globalThis.fetch = prevFetch;
  });

  test("superseded startWebRTC rejects cleanly without killing winner peer or poisoning hasFailedOnce", async () => {
    const deleteCalls = [];
    let resolveOffer1 = null;
    const offer1Gate = new Promise((res) => {
      resolveOffer1 = res;
    });

    globalThis.fetch = async (url, init = {}) => {
      if (init.method === "DELETE") {
        deleteCalls.push(url);
        return { ok: true, status: 200 };
      }
      const body = JSON.parse(init.body || "{}");
      if (body.session_id === "sid-1") {
        await offer1Gate;
        // Simulate server answering 503 for the superseded connection
        return { ok: false, status: 503, text: async () => "stale session" };
      }
      return { ok: true, status: 200, json: async () => ({ sdp: "ans", type: "answer" }) };
    };

    const classSet = new Set();
    const avatarVideoEl = {
      srcObject: null,
      muted: true,
      videoWidth: 512,
      videoHeight: 512,
      onloadeddata: null,
      onplaying: null,
      classList: {
        add: (c) => classSet.add(c),
        remove: (c) => classSet.delete(c),
      },
      play: async () => {},
    };
    const audioCtrl = {
      suspendIfIdle() {},
      isMuted: () => false,
    };

    const ctrl = createWebRTCController({
      avatarVideoEl,
      audioCtrl,
      logEvent: () => {},
      onStateChange: () => {},
    });

    const p1 = ctrl.startWebRTC("sid-1");
    await Promise.resolve();
    const p2 = ctrl.startWebRTC("sid-2");
    const ok2 = await p2;
    expect(ok2).toBe(true);
    expect(ctrl.isActive()).toBe(true);
    expect(ctrl.hasFailedOnce()).toBe(false);

    // Release slow/failing offer 1 after peer2 already won.
    resolveOffer1();
    const ok1 = await p1;
    expect(ok1).toBe(false);

    // Winner peer2 must stay untouched!
    expect(ctrl.isActive()).toBe(true);
    expect(ctrl.hasFailedOnce()).toBe(false);
    expect(ctrl.getPeerConnection()).toBe(peers[1]);
    expect(peers[0].closed).toBe(true);
    expect(peers[1].closed).toBe(false);
    expect(deleteCalls).toEqual([]);
  });

  test("superseded startWebRTC while play() is pending and 401 clean up peer without marking active", async () => {
    let rejectPlay1 = null;
    let calls = 0;
    const stateChanges = [];

    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ sdp: "ans", type: "answer" }),
    });

    const avatarVideoEl = {
      srcObject: null,
      muted: true,
      videoWidth: 512,
      videoHeight: 512,
      onloadeddata: null,
      onplaying: null,
      classList: { add() {}, remove() {} },
      play: () => {
        calls += 1;
        if (calls === 1) {
          return new Promise((_, rej) => {
            rejectPlay1 = rej;
          });
        }
        return Promise.resolve();
      },
    };
    const audioCtrl = { suspendIfIdle() {}, isMuted: () => false };
    const ctrl = createWebRTCController({
      avatarVideoEl,
      audioCtrl,
      logEvent: () => {},
      onStateChange: (v) => stateChanges.push(v),
    });

    const p1 = ctrl.startWebRTC("sid-play-1");
    await new Promise((r) => setTimeout(r, 15));
    await ctrl.stopWebRTC({ notifyServer: false });
    expect(ctrl.getPeerConnection()).toBe(null);

    rejectPlay1(new Error("autoplay aborted"));
    const ok1 = await p1;
    expect(ok1).toBe(false);
    expect(ctrl.isActive()).toBe(false);
    expect(stateChanges.includes(true)).toBe(false);
    expect(peers[0].closed).toBe(true);

    // 401 closes peer and clears pc
    globalThis.fetch = async () => ({ ok: false, status: 401, type: "basic" });
    const ok401 = await ctrl.startWebRTC("sid-401");
    expect(ok401).toBe(false);
    expect(ctrl.getPeerConnection()).toBe(null);
    expect(peers[1].closed).toBe(true);
  });
});
