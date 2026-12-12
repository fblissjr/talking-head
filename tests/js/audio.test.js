import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createAudioController } from "../../web/js/audio.js";

function makePcm16B64(numSamples, value = 1000) {
  const buf = new ArrayBuffer(numSamples * 2);
  const view = new DataView(buf);
  for (let i = 0; i < numSamples; i++) view.setInt16(i * 2, value, true);
  return Buffer.from(buf).toString("base64");
}

describe("web/js/audio.js", () => {
  const origPerfNow = performance.now.bind(performance);
  const origRaf = globalThis.requestAnimationFrame;
  const origWindow = globalThis.window;

  let clockSec = 10.0;
  let rafQueue = [];
  let gainLog = [];
  let startedSources = [];
  let mockCtx = null;

  function stepRaf() {
    const batch = rafQueue.splice(0, rafQueue.length);
    for (const cb of batch) cb(clockSec * 1000);
  }

  beforeEach(() => {
    clockSec = 10.0;
    rafQueue = [];
    gainLog = [];
    startedSources = [];

    performance.now = () => clockSec * 1000.0;
    globalThis.requestAnimationFrame = (cb) => {
      rafQueue.push(cb);
      return rafQueue.length;
    };

    class FakeAudioContext {
      constructor() {
        this.state = "running";
        this.destination = { kind: "dest" };
        this.audioWorklet = null; // exercise AudioBufferSourceNode path deterministically
        mockCtx = this;
      }
      get currentTime() {
        return clockSec;
      }
      resume() {
        this.state = "running";
      }
      createGain() {
        const gain = {
          value: 1.0,
          cancelScheduledValues: (t) => gainLog.push(["cancel", t]),
          setValueAtTime: (v, t) => {
            gain.value = v;
            gainLog.push(["set", v, t]);
          },
          linearRampToValueAtTime: (v, t) => {
            gain.value = v;
            gainLog.push(["ramp", v, t]);
          },
        };
        return { gain, connect: () => {} };
      }
      createBuffer(_ch, length, sampleRate) {
        const data = new Float32Array(length);
        return {
          duration: length / sampleRate,
          getChannelData: () => data,
        };
      }
      createBufferSource() {
        const src = {
          buffer: null,
          connect: () => {},
          disconnect: () => {},
          start: (when) => {
            src.startedAt = when;
            startedSources.push(src);
          },
          stop: () => {
            src.stopped = true;
          },
        };
        return src;
      }
    }

    globalThis.window = { AudioContext: FakeAudioContext };
  });

  afterEach(() => {
    performance.now = origPerfNow;
    globalThis.requestAnimationFrame = origRaf;
    globalThis.window = origWindow;
  });

  test("schedules WS-PTS frames, pins/releases captions, and fires onPlaybackEnd once", () => {
    const avatarImgEl = { src: "" };
    const videoStatsEl = { textContent: "" };
    const avatarVideoEl = { muted: false, volume: 1.0 };
    const captions = [];
    const shownTurns = [];
    const endedTurns = [];

    const audio = createAudioController({
      avatarImgEl,
      videoStatsEl,
      avatarVideoEl,
      onCaption: (t) => captions.push(t),
      onFrameShown: (tid) => shownTurns.push(tid),
      onPlaybackEnd: (tid) => endedTurns.push(tid),
    });

    // Stale turn_id frame must be ignored.
    audio.handleWsFrame(
      { turn_id: "old", is_idle: false, pts_ms: 0, duration_ms: 40, jpeg_b64: "OLD" },
      "t1"
    );
    stepRaf();
    expect(shownTurns).toEqual([]);

    // Queue caption cue and two 40ms frames (960 samples @ 24kHz = 0.04s each).
    const pcm40ms = makePcm16B64(960);
    audio.addCaptionCue("t1", 0, "Hello world!");
    audio.handleWsFrame(
      {
        turn_id: "t1",
        is_idle: false,
        pts_ms: 0,
        duration_ms: 40,
        sample_rate: 24000,
        pcm16_b64: pcm40ms,
        jpeg_b64: "FRAME1",
        backend: "mock",
        render_ms: 4,
        fps: 25,
      },
      "t1"
    );
    audio.handleWsFrame(
      {
        turn_id: "t1",
        is_idle: false,
        pts_ms: 40,
        duration_ms: 40,
        sample_rate: 24000,
        pcm16_b64: pcm40ms,
        jpeg_b64: "FRAME2",
        is_turn_final: true,
        backend: "mock",
        render_ms: 4,
        fps: 25,
      },
      "t1"
    );

    expect(startedSources.length).toBe(2);
    expect(audio.isAvatarPlayingWsAudio()).toBe(true);

    // Advance past first frame playAt (10.03s): frame 1 and caption appear, playback not ended yet.
    clockSec = 10.035;
    stepRaf();
    expect(avatarImgEl.src).toBe("data:image/jpeg;base64,FRAME1");
    expect(shownTurns).toEqual(["t1"]);
    expect(captions).toEqual(["Hello world!"]);
    expect(endedTurns).toEqual([]);

    // Advance past final frame + audio end (10.03 + 0.08 = 10.11s): onPlaybackEnd fires once.
    clockSec = 10.12;
    stepRaf();
    expect(avatarImgEl.src).toBe("data:image/jpeg;base64,FRAME2");
    expect(endedTurns).toEqual(["t1"]);

    // Subsequent ticks must not re-fire onPlaybackEnd; caption lingers 0.6s then clears.
    clockSec = 10.3;
    stepRaf();
    expect(endedTurns).toEqual(["t1"]);
    expect(captions).toEqual(["Hello world!"]);

    clockSec = 10.8;
    stepRaf();
    expect(captions).toEqual(["Hello world!", null]);
  });

  test("settle final frame ends playback at audio end rather than waiting for visual settle tail", () => {
    const ended = [];
    const audio = createAudioController({
      avatarImgEl: { src: "" },
      videoStatsEl: { textContent: "" },
      avatarVideoEl: { muted: false, volume: 1.0 },
      onPlaybackEnd: (tid) => ended.push(tid),
    });

    // Spoken audio frame: 40ms starting at 10.03 -> nextAudioTime = 10.07.
    audio.handleWsFrame(
      {
        turn_id: "t2",
        is_idle: false,
        pts_ms: 0,
        duration_ms: 40,
        sample_rate: 24000,
        pcm16_b64: makePcm16B64(960),
        jpeg_b64: "SPK",
      },
      "t2"
    );
    // Silent visual settle frame 200ms later marked is_turn_final + is_settle.
    audio.handleWsFrame(
      {
        turn_id: "t2",
        is_idle: false,
        pts_ms: 200,
        duration_ms: 40,
        is_settle: true,
        is_turn_final: true,
        jpeg_b64: "SETTLE",
      },
      "t2"
    );

    clockSec = 10.075; // past audio end (10.07), well before settle frame end (10.27)
    stepRaf();
    expect(ended).toEqual(["t2"]);
  });

  test("setDuckGain ramps gain node, setMuted forces 0, and resetAudioQueue clears state", () => {
    const captions = [];
    const audio = createAudioController({
      avatarImgEl: { src: "" },
      videoStatsEl: { textContent: "" },
      avatarVideoEl: { muted: false, volume: 1.0 },
      onCaption: (t) => captions.push(t),
    });

    audio.ensureAudioContext();
    audio.setVolume(0.8);
    audio.setDuckGain(0.25);
    const lastRamp = gainLog.filter((e) => e[0] === "ramp").at(-1);
    expect(lastRamp[1]).toBeCloseTo(0.2, 5); // 0.8 * 0.25

    audio.setMuted(true);
    expect(mockCtx).not.toBeNull();
    expect(audio.getMasterGainNode().gain.value).toBe(0.0);

    audio.setMuted(false);
    audio.resetAudioQueue();
    expect(audio.getMasterGainNode().gain.value).toBeCloseTo(0.8, 5); // duck reset to 1.0
    expect(captions.at(-1)).toBeNull();
  });
});
