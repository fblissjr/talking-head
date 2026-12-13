import { describe, expect, test } from "bun:test";
import { createXrayController } from "../../web/js/xray.js";

function makeXray() {
  const chipCallerVoice = { textContent: "--", title: "" };
  const ctrl = createXrayController({
    els: { chipCallerVoice },
    sendJson: () => {},
  });
  return { ctrl, chipCallerVoice };
}

describe("xray updateCallerAcoustics audio probe margins", () => {
  test("sorts audio_probes margins descending, stars fired probes, and keeps acoustics", () => {
    const { ctrl, chipCallerVoice } = makeXray();
    ctrl.updateCallerAcoustics({
      voice_cues: ["laughing or chuckling"],
      acoustics: { f0_median_hz: 142.3, words_per_sec: 3.1, voiced_ratio: 0.72 },
      audio_probes: {
        backend: "local_cuda",
        embed_ms: 68.4,
        fired: ["laughing"],
        margins: {
          excited: -0.012,
          laughing: 0.142,
          sigh_yawn: 0.031,
        },
      },
    });
    expect(chipCallerVoice.textContent).toBe("laughing or chuckling");
    expect(chipCallerVoice.title).toContain("f0=142Hz");
    expect(chipCallerVoice.title).toContain(
      "probes(local_cuda 68ms): laughing=+0.142*, sigh_yawn=+0.031, excited=-0.012"
    );
  });

  test("shows neutral (probes) with calibration tooltip on empty-STT clips with probe margins", () => {
    const { ctrl, chipCallerVoice } = makeXray();
    ctrl.updateCallerAcoustics({
      text: "",
      backend: "heylook_audio",
      audio_probes: {
        backend: "local_cuda",
        embed_ms: 52.0,
        fired: [],
        margins: {
          cough_sneeze: 0.041,
          music_background: -0.025,
        },
      },
    });
    expect(chipCallerVoice.textContent).toBe("neutral (probes)");
    expect(chipCallerVoice.title).toBe(
      "probes(local_cuda 52ms): cough_sneeze=+0.041, music_background=-0.025"
    );
  });

  test("shows skipped_reason when audio probes were skipped without margins", () => {
    const { ctrl, chipCallerVoice } = makeXray();
    ctrl.updateCallerAcoustics({
      text: "",
      backend: "heylook_audio",
      audio_probes: {
        backend: "local_cuda",
        skipped_reason: "too_short",
        margins: {},
      },
    });
    expect(chipCallerVoice.textContent).toBe("neutral (too_short)");
    expect(chipCallerVoice.title).toBe("probes: skipped (too_short)");
  });

  test("resets caller voice chip on text_input turns", () => {
    const { ctrl, chipCallerVoice } = makeXray();
    chipCallerVoice.textContent = "laughing or chuckling";
    chipCallerVoice.title = "previous";
    ctrl.updateCallerAcoustics({ backend: "text_input", text: "hi" });
    expect(chipCallerVoice.textContent).toBe("--");
    expect(chipCallerVoice.title).toBe("");
  });
});
