#!/usr/bin/env bash
# Setup script for the RTX 4090 Ubuntu renderer worker using Soul-AILab/SoulX-FlashHead (1.3B Lite).
#
# Profile on single RTX 4090 (24 GB VRAM):
#   - ~5.8-9 GB peak VRAM @ 512x512, 25 FPS (~27.5 FPS steady-state)
#   - Single portrait photo input (drag-and-drop any face from the X-Ray UI)
#   - Code & 1.3B DiT: Apache-2.0; Lite LTX VAE: Open-RAIL-M
#
# Usage (from the talking-head repo root on your Ubuntu RTX 4090 box):
#   bash scripts/setup_4090_flashhead.sh [target_dir]
#   # Note: if flash_attn lacks a prebuilt wheel for Python 3.14, run with PYTHON_VERSION=3.12:
#   PYTHON_VERSION=3.12 bash scripts/setup_4090_flashhead.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK_DIR="${1:-${REPO_ROOT}/vendor/flashhead-stack}"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
CUDA_TAG="${CUDA_TAG:-cu128}"
VENV_DIR="${STACK_DIR}/.venv"
FLASHHEAD_DIR="${STACK_DIR}/SoulX-FlashHead"
CKPT_ROOT="${STACK_DIR}/checkpoints"

echo "==> Setting up SoulX-FlashHead-1.3B Lite RTX 4090 renderer (Python ${PYTHON_VERSION}, ${CUDA_TAG}) in: ${STACK_DIR}"
mkdir -p "${STACK_DIR}" "${CKPT_ROOT}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on your Ubuntu RTX 4090 machine." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "==> Creating Python ${PYTHON_VERSION} venv at ${VENV_DIR}"
if command -v uv >/dev/null 2>&1; then
  uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
  PIP_INSTALL="uv pip install --python ${VENV_DIR}/bin/python"
else
  "python${PYTHON_VERSION}" -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
  PIP_INSTALL="${VENV_DIR}/bin/pip install"
fi

echo "==> Cloning Soul-AILab/SoulX-FlashHead into ${FLASHHEAD_DIR}"
if [ ! -d "${FLASHHEAD_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/Soul-AILab/SoulX-FlashHead.git "${FLASHHEAD_DIR}"
else
  echo "    (already cloned; skipping)"
fi

echo "==> Installing latest CUDA PyTorch (${CUDA_TAG}) + FlashHead dependencies"
if ! ${PIP_INSTALL} torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"; then
  echo "    Stable ${CUDA_TAG} wheel unavailable for Python ${PYTHON_VERSION}; trying nightly/${CUDA_TAG}..."
  ${PIP_INSTALL} --pre torch torchvision --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"
fi
"${VENV_DIR}/bin/python" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA not available'"

${PIP_INSTALL} ninja packaging wheel "huggingface_hub[cli]>=0.26.0"
${PIP_INSTALL} -r "${FLASHHEAD_DIR}/requirements.txt"
${PIP_INSTALL} flash-attn --no-build-isolation || \
  echo "    NOTE: flash-attn build/wheel skipped for Python ${PYTHON_VERSION}; re-run with PYTHON_VERSION=3.12 or install a matching cp${PYTHON_VERSION//./} wheel."

${PIP_INSTALL} -e "${REPO_ROOT}"

echo "==> Downloading SoulX-FlashHead-1_3B Lite + wav2vec2-base-960h checkpoints"
HF_CLI="${VENV_DIR}/bin/hf"
if [ ! -x "${HF_CLI}" ]; then
  HF_CLI="${VENV_DIR}/bin/huggingface-cli"
fi
"${HF_CLI}" download Soul-AILab/SoulX-FlashHead-1_3B \
  --local-dir "${CKPT_ROOT}/SoulX-FlashHead-1_3B"
"${HF_CLI}" download facebook/wav2vec2-base-960h \
  --local-dir "${CKPT_ROOT}/wav2vec2-base-960h"

cat <<EOF

===========================================================================
SoulX-FlashHead-1.3B Lite RTX 4090 environment (Python ${PYTHON_VERSION}) is ready!

1. Add these keys to talking-head.toml on this 4090 box:
   [renderer]
   host = "0.0.0.0"
   port = 8766
   backend = "flashhead_lite"
   target_fps = 25
   flashhead_repo_dir = "${FLASHHEAD_DIR}"
   flashhead_ckpt_dir = "${CKPT_ROOT}/SoulX-FlashHead-1_3B"
   flashhead_wav2vec_dir = "${CKPT_ROOT}/wav2vec2-base-960h"
   flashhead_portrait = "/path/to/ms_sterling.png"

2. Launch the 4090 renderer worker (first startup runs a ~60s CUDA warmup):
   ${VENV_DIR}/bin/talking-head-renderer --config talking-head.toml

3. Upload any single portrait photo live from the X-Ray UI!
===========================================================================
EOF
