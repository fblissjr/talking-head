import { describe, expect, test } from "bun:test";
import { describeCloneDeliveryOverrides } from "../../web/js/workshop.js";

describe("describeCloneDeliveryOverrides", () => {
  test("returns empty message when delivery is completely neutral", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 0.0,
      voiceFx: "none",
      ttsInstruct: "",
      ttsProsody: {},
      dumbMode: false,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([]);
    expect(res.dumbModeActive).toBe(false);
    expect(res.message).toBe("");
  });

  test("flags stacked pitch, speed, FX, style, prosody, and Dumb AI mode on CustomVoice", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.15,
      pitch: 2.0,
      voiceFx: "warm",
      ttsInstruct: "Rapid enthusiastic energy",
      ttsProsody: { amused: 0.4 },
      dumbMode: true,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([
      "pitch +2 st (shifts vocal formants)",
      "speed 1.15x",
      "warm effect",
      "speaking style",
      "prosody sliders",
    ]);
    expect(res.dumbModeActive).toBe(true);
    expect(res.message).toContain("pitch +2 st");
    expect(res.message).toContain("Dumb AI mode");
  });

  test("omits style/prosody/Dumb AI warnings when clone model is Base (no style or prosody)", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 2.0,
      voiceFx: "none",
      ttsInstruct: "Ignored on Base",
      ttsProsody: { warm: 0.5 },
      dumbMode: true,
      supportsStyle: false,
      supportsProsody: false,
    });
    expect(res.resettable).toEqual(["pitch +2 st (shifts vocal formants)"]);
    expect(res.dumbModeActive).toBe(false);
    expect(res.message).not.toContain("speaking style");
    expect(res.message).not.toContain("Dumb AI");
  });

  test("warns about Dumb AI mode alone without offering resettable delivery list", () => {
    const res = describeCloneDeliveryOverrides({
      speed: 1.0,
      pitch: 0.0,
      voiceFx: "none",
      ttsInstruct: "",
      ttsProsody: {},
      dumbMode: true,
      supportsStyle: true,
      supportsProsody: true,
    });
    expect(res.resettable).toEqual([]);
    expect(res.dumbModeActive).toBe(true);
    expect(res.message).toContain("Dumb AI mode is on");
  });
});
