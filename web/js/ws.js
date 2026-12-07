export function createWsClient({ onOpen, onClose, onMessage }) {
  let ws = null;

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/session`);

    ws.onopen = () => {
      onOpen?.();
    };
    ws.onclose = () => {
      onClose?.();
      setTimeout(connect, 1500);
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
