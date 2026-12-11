// The browser's own timings for each reply, sent back as `client_turn_timing` so the server can
// store them with the turn (docs/FOUNDATION_PLAN.md, section M). All times are milliseconds after
// this browser received the turn's `turn_start`; the server adds its own offset to that event.
//
// WS-PTS calls: when the first spoken frame was shown and when the reply's audio ended.
// WebRTC calls: the browser does not see individual turns in the media, so it reports the
// receiver's average jitter-buffer delay, audio and video, over the turn.

// Turns remembered at once. Reasoned: one reply plays at a time; a few cover overlap and aborts.
const MAX_TURNS = 8;

export function createTurnTiming({ sendJson, getPeerConnection }) {
  const turns = new Map();

  async function jitterSnapshot() {
    const pc = getPeerConnection();
    if (!pc) return null;
    try {
      const out = {};
      const stats = await pc.getStats();
      stats.forEach((s) => {
        if (s.type === "inbound-rtp" && (s.kind === "audio" || s.kind === "video")) {
          out[s.kind] = { delay: s.jitterBufferDelay || 0, count: s.jitterBufferEmittedCount || 0 };
        }
      });
      return out;
    } catch (_) {
      return null;
    }
  }

  function averageJitterMs(before, after, kind) {
    const a = before?.[kind];
    const b = after?.[kind];
    if (!a || !b) return undefined;
    const count = b.count - a.count;
    if (count <= 0) return undefined;
    return ((b.delay - a.delay) / count) * 1000.0;
  }

  function send(turnId, fields) {
    const payload = { type: "client_turn_timing", turn_id: turnId };
    let any = false;
    for (const [k, v] of Object.entries(fields)) {
      if (typeof v === "number" && Number.isFinite(v)) {
        payload[k] = Math.round(v * 10) / 10;
        any = true;
      }
    }
    if (any) sendJson(payload);
  }

  function onTurnStart(turnId) {
    if (!turnId) return;
    // A new reply replaces any still playing, so those report what they have.
    for (const id of turns.keys()) finish(id, undefined);
    const t = { start: performance.now(), firstFrameMs: null, done: false, rtcBefore: null };
    turns.set(turnId, t);
    while (turns.size > MAX_TURNS) turns.delete(turns.keys().next().value);
    jitterSnapshot().then((snap) => {
      t.rtcBefore = snap;
    });
  }

  function onFrameShown(turnId) {
    const t = turns.get(turnId);
    if (t && t.firstFrameMs == null) t.firstFrameMs = performance.now() - t.start;
  }

  function finish(turnId, playbackEndMs) {
    const t = turns.get(turnId);
    if (!t || t.done) return;
    t.done = true;
    send(turnId, { first_frame_ms: t.firstFrameMs ?? undefined, playback_end_ms: playbackEndMs });
  }

  // WS-PTS: the reply's last scheduled audio has played.
  function onPlaybackEnd(turnId) {
    const t = turns.get(turnId);
    if (t) finish(turnId, performance.now() - t.start);
  }

  // An interrupted reply still reports when its first frame was shown, but no playback end.
  function onTurnAborted(turnId) {
    finish(turnId, undefined);
  }

  // WebRTC: the turn's text is done. Its audio may still be playing, so this covers the part of
  // the reply that streamed while the turn ran.
  async function onTurnComplete(turnId) {
    const t = turns.get(turnId);
    if (!t || !t.rtcBefore) return;
    const after = await jitterSnapshot();
    send(turnId, {
      rtc_audio_jitter_ms: averageJitterMs(t.rtcBefore, after, "audio"),
      rtc_video_jitter_ms: averageJitterMs(t.rtcBefore, after, "video"),
    });
  }

  return { onTurnStart, onFrameShown, onPlaybackEnd, onTurnAborted, onTurnComplete };
}
