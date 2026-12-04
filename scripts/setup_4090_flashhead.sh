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

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK_DIR="${1:-${REPO_ROOT}/vendor/flashhead-stack}"
VENV_DIR="${STACK_DIR}/.venv-flashhead"
FLASHHEAD_DIR="${STACK_DIR}/SoulX-FlashHead"
CKPT_ROOT="${STACK_DIR}/checkpoints"

echo "==> Setting up SoulX-FlashHead-1.3B Lite RTX 4090 renderer in: ${STACK_DIR}"
mkdir -p "${STACK_DIR}" "${CKPT_ROOT}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on your Ubuntu RTX 4090 machine." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "==> Creating isolated Python 3.10 venv at ${VENV_DIR}"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.10 "${VENV_DIR}"
  PIP_INSTALL="uv pip install --python ${VENV_DIR}/bin/python"
else
  python3.10 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
  PIP_INSTALL="${VENV_DIR}/bin/pip install"
fi

echo "==> Cloning Soul-AILab/SoulX-FlashHead into ${FLASHHEAD_DIR}"
if [ ! -d "${FLASHHEAD_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/Soul-AILab/SoulX-FlashHead.git "${FLASHHEAD_DIR}"
else
  echo "    (already cloned; skipping)"
fi

echo "==> Installing CUDA 12.8 PyTorch + FlashAttention + FlashHead deps"
${PIP_INSTALL} "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu128
${PIP_INSTALL} ninja packaging wheel
${PIP_INSTALL} -r "${FLASHHEAD_DIR}/requirements.txt"
${PIP_INSTALL} "flash_attn==2.8.0.post2" --no-build-isolation || \
  echo "    NOTE: flash_attn wheel build failed; install a prebuilt flash_attn wheel matching PyTorch 2.7.1 + cu128."

echo "==> Installing talking-head renderer dependencies"
${PIP_INSTALL} "fastapi>=0.115.0" "uvicorn[standard]>=0.32.0" "httpx>=0.28.0" \
  "websockets>=14.0" "pydantic>=2.10.0" "Pillow>=11.0.0" "tomli>=2.0.1" \
  "huggingface_hub[cli]>=0.25.0"
${PIP_INSTALL} --no-deps -e "${REPO_ROOT}"

echo "==> Downloading SoulX-FlashHead-1_3B Lite + wav2vec2-base-960h checkpoints"
HF_CLI="${VENV_DIR}/bin/huggingface-cli"
"${HF_CLI}" download Soul-AILab/SoulX-FlashHead-1_3B \
  --local-dir "${CKPT_ROOT}/SoulX-FlashHead-1_3B"
"${HF_CLI}" download facebook/wav2vec2-base-960h \
  --local-dir "${CKPT_ROOT}/wav2vec2-base-960h"

cat <<EOF

===========================================================================
SoulX-FlashHead-1.3B Lite RTX 4090 environment is ready!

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
