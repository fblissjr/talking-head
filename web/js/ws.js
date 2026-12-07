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

export function createWsClient({ onOpen, onClose, onMessage }) {
  let ws = null;

  async function handleClose(ev) {
    onClose?.();
    if (ev && ev.code === 4401) {
      triggerWsAuthReload();
      return;
    }
    try {
      const probe = await fetch("/api/me", { redirect: "manual", cache: "no-store" });
      if (probe.status === 401 || probe.status === 403 || probe.type === "opaqueredirect") {
        triggerWsAuthReload();
        return;
      }
    } catch {
      // Network hiccup; fall through to standard reconnect timer.
    }
    setTimeout(connect, 1500);
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/session`);

    ws.onopen = () => {
      onOpen?.();
    };
    ws.onclose = (ev) => {
      handleClose(ev);
    };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      onMessage?.(msg);
    };
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  return { connect, sendJson };
}
