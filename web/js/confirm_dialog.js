/** Accessible native <dialog> confirmation helper (falls back to window.confirm in minimal DOMs). */

export function confirmAction({
  title = "Confirm action",
  message = "",
  confirmLabel = "Delete",
  cancelLabel = "Cancel",
} = {}) {
  const dialog = typeof document !== "undefined" ? document.getElementById("confirm-dialog") : null;
  if (!dialog || typeof dialog.showModal !== "function") {
    return Promise.resolve(
      typeof window !== "undefined" && typeof window.confirm === "function"
        ? window.confirm(message || title)
        : true
    );
  }

  const titleEl = document.getElementById("confirm-dialog-title");
  const msgEl = document.getElementById("confirm-dialog-message");
  const cancelBtn = document.getElementById("confirm-dialog-cancel");
  const okBtn = document.getElementById("confirm-dialog-ok");

  if (titleEl) titleEl.textContent = title;
  if (msgEl) msgEl.textContent = message;
  if (cancelBtn) cancelBtn.textContent = cancelLabel;
  if (okBtn) okBtn.textContent = confirmLabel;

  return new Promise((resolve) => {
    const onClose = () => {
      const val = dialog.returnValue;
      dialog.returnValue = "";
      resolve(val === "confirm");
    };
    dialog.addEventListener("close", onClose, { once: true });
    dialog.returnValue = "";
    dialog.showModal();
    if (cancelBtn) cancelBtn.focus();
  });
}
