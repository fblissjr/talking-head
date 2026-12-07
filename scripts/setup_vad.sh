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
SMART_TURN_URL="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"

if [ ! -f "${VAD_DIR}/silero_vad.onnx" ]; then
  echo "==> Downloading silero_vad.onnx..."
  curl -fsSL "${SILERO_URL}" -o "${VAD_DIR}/silero_vad.onnx"
else
  echo "    (silero_vad.onnx already exists; skipping)"
fi

if [ ! -f "${VAD_DIR}/smart-turn-v3.2-cpu.onnx" ]; then
  echo "==> Downloading smart-turn-v3.2-cpu.onnx..."
  curl -fsSL "${SMART_TURN_URL}" -o "${VAD_DIR}/smart-turn-v3.2-cpu.onnx"
else
  echo "    (smart-turn-v3.2-cpu.onnx already exists; skipping)"
fi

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
