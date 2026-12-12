import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { getStored, setStored } from "../../web/js/storage.js";

function makeLocalStorage() {
  const store = new Map();
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => {
      store.set(k, String(v));
    },
    removeItem: (k) => {
      store.delete(k);
    },
    _map: store,
  };
}

describe("web/js/storage.js", () => {
  const prevWindow = globalThis.window;

  beforeEach(() => {
    globalThis.window = { localStorage: makeLocalStorage() };
  });

  afterEach(() => {
    globalThis.window = prevWindow;
  });

  test("persists allowlisted keys with talking_head. prefix", () => {
    setStored("active_character", "babushka");
    setStored("profile_id", "kids");
    setStored("speaker_volume", 80);

    expect(globalThis.window.localStorage._map.get("talking_head.active_character")).toBe("babushka");
    expect(getStored("active_character")).toBe("babushka");
    expect(getStored("profile_id", "family")).toBe("kids");
    expect(getStored("speaker_volume")).toBe("80");
  });

  test("ignores non-allowlisted keys and returns fallback", () => {
    setStored("secret_token", "nope");
    expect(globalThis.window.localStorage._map.size).toBe(0);
    expect(getStored("secret_token", "default")).toBe("default");
  });

  test("removes stored entry when set to null or undefined", () => {
    setStored("active_character", "dirk");
    expect(getStored("active_character")).toBe("dirk");
    setStored("active_character", null);
    expect(getStored("active_character", "fallback")).toBe("fallback");

    setStored("xray_open", "true");
    setStored("xray_open", undefined);
    expect(getStored("xray_open", "false")).toBe("false");
  });

  test("swallows localStorage exceptions gracefully", () => {
    globalThis.window = {
      localStorage: {
        getItem() {
          throw new Error("SecurityError");
        },
        setItem() {
          throw new Error("QuotaExceededError");
        },
        removeItem() {
          throw new Error("SecurityError");
        },
      },
    };
    expect(() => setStored("active_character", "dirk")).not.toThrow();
    expect(() => setStored("active_character", null)).not.toThrow();
    expect(getStored("active_character", "dirk")).toBe("dirk");
  });
});
