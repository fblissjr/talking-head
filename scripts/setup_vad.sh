#!/usr/bin/env bash
# Optional Silero VAD v5/v6 + Pipecat Smart Turn v3.2 ONNX setup.
#
# Installs `onnxruntime` into ./.venv and downloads the lightweight CPU ONNX
# weights into ./models/vad/ (~10 MB total).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
VAD_DIR="${REPO_ROOT}/models/vad"

mkdir -p "${VAD_DIR}"

if [ -x "${VENV_DIR}/bin/python" ]; then
  echo "==> Installing [vad] extra (onnxruntime) into ${VENV_DIR}"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_DIR}/bin/python" -e "${REPO_ROOT}[vad]"
  else
    "${VENV_DIR}/bin/pip" install -e "${REPO_ROOT}[vad]"
  fi
elif command -v uv >/dev/null 2>&1; then
  echo "==> Installing [vad] extra via uv sync"
  uv sync --extra vad
else
  echo "NOTE: No .venv or uv found; skipping Python onnxruntime install."
fi

SILERO_URL="https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256="f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SMART_TURN_URL="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
SMART_TURN_SHA256="2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "${file}" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "${file}" | awk '{print $1}')"
  else
    echo "ERROR: neither sha256sum nor shasum found to verify ${file}" >&2
    return 1
  fi
  [ "${actual}" = "${expected}" ]
}

download_verified() {
  local name="$1"
  local url="$2"
  local dest="$3"
  local expected_sha="$4"

  if [ -f "${dest}" ]; then
    if verify_sha256 "${dest}" "${expected_sha}"; then
      echo "    (${name} already exists with matching sha256; skipping)"
      return 0
    fi
    echo "==> Existing ${name} failed sha256 verification; re-downloading..." >&2
    rm -f "${dest}"
  fi

  local tmp="${dest}.tmp.$$"
  echo "==> Downloading ${name}..."
  if ! curl -fsSL "${url}" -o "${tmp}"; then
    rm -f "${tmp}"
    echo "ERROR: failed to download ${name}" >&2
    return 1
  fi
  if ! verify_sha256 "${tmp}" "${expected_sha}"; then
    rm -f "${tmp}"
    echo "ERROR: ${name} sha256 mismatch (expected ${expected_sha})" >&2
    return 1
  fi
  mv "${tmp}" "${dest}"
}

download_verified "silero_vad.onnx" "${SILERO_URL}" "${VAD_DIR}/silero_vad.onnx" "${SILERO_SHA256}"
download_verified "smart-turn-v3.2-cpu.onnx" "${SMART_TURN_URL}" "${VAD_DIR}/smart-turn-v3.2-cpu.onnx" "${SMART_TURN_SHA256}"

cat <<EOF

===========================================================================
Silero VAD + Smart Turn v3.2 weights are ready in: ${VAD_DIR}

Enable them in your local talking-head.toml:
  [vad]
  backend = "silero_smart_turn"
  silero_onnx_path = "models/vad/silero_vad.onnx"
  smart_turn_onnx_path = "models/vad/smart-turn-v3.2-cpu.onnx"
===========================================================================
EOF
