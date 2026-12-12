import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createTurnTiming } from "../../web/js/turn_timing.js";

describe("web/js/turn_timing.js", () => {
  const origPerfNow = performance.now.bind(performance);
  let clockMs = 1000;

  beforeEach(() => {
    clockMs = 1000;
    performance.now = () => clockMs;
  });

  afterEach(() => {
    performance.now = origPerfNow;
  });

  test("reports WS-PTS first_frame_ms and playback_end_ms once on playback end", () => {
    const sent = [];
    const tt = createTurnTiming({
      sendJson: (p) => sent.push(p),
      getPeerConnection: () => null,
    });

    tt.onTurnStart("t1");
    clockMs += 184.26;
    tt.onFrameShown("t1");
    clockMs += 50;
    tt.onFrameShown("t1"); // second frame must not overwrite firstFrameMs
    clockMs += 900.14;
    tt.onPlaybackEnd("t1");
    tt.onPlaybackEnd("t1"); // duplicate end must be ignored

    expect(sent).toEqual([
      {
        type: "client_turn_timing",
        turn_id: "t1",
        first_frame_ms: 184.3,
        playback_end_ms: 1134.4,
      },
    ]);
  });

  test("aborted turn reports first_frame_ms without playback_end_ms", () => {
    const sent = [];
    const tt = createTurnTiming({
      sendJson: (p) => sent.push(p),
      getPeerConnection: () => null,
    });

    tt.onTurnStart("t2");
    clockMs += 120.0;
    tt.onFrameShown("t2");
    clockMs += 300.0;
    tt.onTurnAborted("t2");
    tt.onPlaybackEnd("t2"); // already done; ignored

    expect(sent).toEqual([
      {
        type: "client_turn_timing",
        turn_id: "t2",
        first_frame_ms: 120,
      },
    ]);
  });

  test("starting a new turn flushes prior unfinished turn with first_frame_ms only", () => {
    const sent = [];
    const tt = createTurnTiming({
      sendJson: (p) => sent.push(p),
      getPeerConnection: () => null,
    });

    tt.onTurnStart("t1");
    clockMs += 95;
    tt.onFrameShown("t1");
    clockMs += 200;
    tt.onTurnStart("t2");

    expect(sent).toEqual([
      { type: "client_turn_timing", turn_id: "t1", first_frame_ms: 95 },
    ]);
  });

  test("never emits empty payload when aborted before any frame was shown", () => {
    const sent = [];
    const tt = createTurnTiming({
      sendJson: (p) => sent.push(p),
      getPeerConnection: () => null,
    });

    tt.onTurnStart("t_empty");
    tt.onTurnAborted("t_empty");
    expect(sent).toEqual([]);
  });

  test("computes WebRTC audio and video average jitter-buffer deltas on turn_complete", async () => {
    const sent = [];
    let callIdx = 0;
    const statsSnapshots = [
      new Map([
        ["a", { type: "inbound-rtp", kind: "audio", jitterBufferDelay: 1.0, jitterBufferEmittedCount: 100 }],
        ["v", { type: "inbound-rtp", kind: "video", jitterBufferDelay: 2.0, jitterBufferEmittedCount: 50 }],
      ]),
      new Map([
        ["a", { type: "inbound-rtp", kind: "audio", jitterBufferDelay: 1.5, jitterBufferEmittedCount: 110 }],
        ["v", { type: "inbound-rtp", kind: "video", jitterBufferDelay: 2.6, jitterBufferEmittedCount: 60 }],
      ]),
    ];
    const pc = {
      async getStats() {
        return statsSnapshots[Math.min(callIdx++, statsSnapshots.length - 1)];
      },
    };
    const tt = createTurnTiming({
      sendJson: (p) => sent.push(p),
      getPeerConnection: () => pc,
    });

    tt.onTurnStart("t_rtc");
    await new Promise((r) => setTimeout(r, 0)); // settle initial jitterSnapshot()
    await tt.onTurnComplete("t_rtc");

    expect(sent).toEqual([
      {
        type: "client_turn_timing",
        turn_id: "t_rtc",
        rtc_audio_jitter_ms: 50,
        rtc_video_jitter_ms: 60,
      },
    ]);
  });
});
