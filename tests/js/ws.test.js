import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createWsClient } from "../../web/js/ws.js";

describe("web/js/ws.js", () => {
  const prevLocation = globalThis.location;
  const prevWebSocket = globalThis.WebSocket;
  const prevFetch = globalThis.fetch;
  const prevWindow = globalThis.window;
  const prevSessionStorage = globalThis.sessionStorage;

  let sockets = [];

  class FakeWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;

    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.CONNECTING;
      this.sent = [];
      this.closed = false;
      sockets.push(this);
    }

    send(data) {
      this.sent.push(data);
    }

    close() {
      this.closed = true;
      this.readyState = FakeWebSocket.CLOSED;
      this.onclose?.();
    }
  }

  beforeEach(() => {
    sockets = [];
    globalThis.location = { protocol: "https:", host: "head.local:8765" };
    globalThis.WebSocket = FakeWebSocket;
    globalThis.fetch = async () => ({ status: 200, type: "basic" });
    const ss = new Map();
    globalThis.sessionStorage = {
      getItem: (k) => (ss.has(k) ? ss.get(k) : null),
      setItem: (k, v) => ss.set(k, String(v)),
    };
    globalThis.window = {
      location: {
        reloadCalls: 0,
        reload() {
          this.reloadCalls += 1;
        },
      },
    };
  });

  afterEach(() => {
    globalThis.location = prevLocation;
    globalThis.WebSocket = prevWebSocket;
    globalThis.fetch = prevFetch;
    globalThis.window = prevWindow;
    globalThis.sessionStorage = prevSessionStorage;
  });

  test("builds wss URL with profile_id and character_id and dispatches JSON messages", () => {
    const received = [];
    let opened = 0;
    const client = createWsClient({
      getProfileId: () => "family",
      getCharacterId: () => "babushka",
      onOpen: () => {
        opened += 1;
      },
      onMessage: (msg) => received.push(msg),
    });

    client.connect();
    expect(sockets.length).toBe(1);
    expect(sockets[0].url).toBe("wss://head.local:8765/ws/session?profile_id=family&character_id=babushka");

    // sendJson ignored while still CONNECTING
    client.sendJson({ type: "ping" });
    expect(sockets[0].sent.length).toBe(0);

    sockets[0].readyState = FakeWebSocket.OPEN;
    sockets[0].onopen();
    expect(opened).toBe(1);

    client.sendJson({ type: "set_config", dumb_mode: true });
    expect(JSON.parse(sockets[0].sent[0])).toEqual({ type: "set_config", dumb_mode: true });

    sockets[0].onmessage({ data: JSON.stringify({ type: "session_ready", session_id: "s1" }) });
    expect(received).toEqual([{ type: "session_ready", session_id: "s1" }]);
  });

  test("manual reconnect closes active socket and reconnects immediately without auth probe", () => {
    let fetchCalls = 0;
    globalThis.fetch = async () => {
      fetchCalls += 1;
      return { status: 200, type: "basic" };
    };
    const client = createWsClient({
      getProfileId: () => "family",
      getCharacterId: () => "",
    });

    client.connect();
    sockets[0].readyState = FakeWebSocket.OPEN;
    client.reconnect();

    expect(sockets[0].closed).toBe(true);
    expect(sockets.length).toBe(2);
    expect(fetchCalls).toBe(0);
  });

  test("unexpected close with 401 triggers throttled auth reload", async () => {
    globalThis.fetch = async () => ({ status: 401, type: "basic" });
    const client = createWsClient({});
    client.connect();

    sockets[0].onclose();
    await Promise.resolve();
    await Promise.resolve();
    expect(globalThis.window.location.reloadCalls).toBe(1);

    // Second close within 5s is throttled
    sockets[0].onclose();
    await Promise.resolve();
    await Promise.resolve();
    expect(globalThis.window.location.reloadCalls).toBe(1);
  });

  test("includes resume_session_id on reconnect unless clearResume is set", () => {
    let resumeId = "conv-42";
    const client = createWsClient({
      getProfileId: () => "family",
      getCharacterId: () => "dirk",
      getResumeSessionId: () => resumeId,
    });

    client.connect();
    expect(sockets[0].url).toBe(
      "wss://head.local:8765/ws/session?profile_id=family&character_id=dirk&resume_session_id=conv-42"
    );

    sockets[0].readyState = FakeWebSocket.OPEN;
    client.reconnect({ clearResume: true });
    expect(sockets[1].url).toBe("wss://head.local:8765/ws/session?profile_id=family&character_id=dirk");

    // Next normal connect picks resume_session_id back up if set.
    client.connect();
    expect(sockets[2].url).toBe(
      "wss://head.local:8765/ws/session?profile_id=family&character_id=dirk&resume_session_id=conv-42"
    );
  });
});
