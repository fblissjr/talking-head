function triggerWsAuthReload() {
  try {
    const last = Number(sessionStorage.getItem("th_auth_reload_ts") || "0");
    const now = Date.now();
    if (now - last > 5000) {
      sessionStorage.setItem("th_auth_reload_ts", String(now));
      window.location.reload();
    }
  } catch {
    window.location.reload();
  }
}

export function createWsClient({
  onOpen,
  onClose,
  onMessage,
  getProfileId,
  getCharacterId,
  getResumeSessionId,
}) {
  let ws = null;
  let reconnectTimer = null;
  let manualClose = false;
  let skipResumeOnNextConnect = false;

  async function handleClose(closedSock) {
    if (closedSock !== ws) return;
    onClose?.();
    if (manualClose) {
      manualClose = false;
      connect();
      return;
    }
    try {
      const probe = await fetch("/api/me", { redirect: "manual", cache: "no-store" });
      if (closedSock !== ws) return;
      if (probe.status === 401 || probe.status === 403 || probe.type === "opaqueredirect") {
        triggerWsAuthReload();
        return;
      }
    } catch {
      // Network hiccup; fall through to standard reconnect timer.
    }
    if (closedSock !== ws) return;
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connect, 1500);
  }

  function connect() {
    clearTimeout(reconnectTimer);
    const prev = ws;
    if (prev) {
      prev.onopen = null;
      prev.onclose = null;
      prev.onmessage = null;
      if (prev.readyState === WebSocket.OPEN || prev.readyState === WebSocket.CONNECTING) {
        try {
          prev.close();
        } catch (_) {}
      }
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const pid = typeof getProfileId === "function" ? getProfileId() : "";
    const cid = typeof getCharacterId === "function" ? getCharacterId() : "";
    const rid =
      !skipResumeOnNextConnect && typeof getResumeSessionId === "function"
        ? getResumeSessionId()
        : "";
    skipResumeOnNextConnect = false;
    const params = new URLSearchParams();
    if (pid) params.set("profile_id", pid);
    // The server starts the session as this character instead of its configured default.
    if (cid) params.set("character_id", cid);
    if (rid) params.set("resume_session_id", rid);
    const qs = params.toString() ? `?${params}` : "";
    const sock = new WebSocket(`${proto}://${location.host}/ws/session${qs}`);
    ws = sock;

    sock.onopen = () => {
      if (sock !== ws) return;
      onOpen?.();
    };
    sock.onclose = () => {
      handleClose(sock);
    };
    sock.onmessage = (ev) => {
      if (sock !== ws) return;
      const msg = JSON.parse(ev.data);
      onMessage?.(msg);
    };
  }

  function reconnect({ clearResume = false } = {}) {
    skipResumeOnNextConnect = !!clearResume;
    clearTimeout(reconnectTimer);
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      manualClose = true;
      ws.close();
      return;
    }
    connect();
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  return { connect, reconnect, sendJson };
}
