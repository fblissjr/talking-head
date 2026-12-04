#!/usr/bin/env bash
# Setup script for the RTX 4090 Ubuntu renderer worker using TMElyralab/MuseTalk v1.5.
#
# Why a dedicated Python 3.10 venv:
#   Upstream MuseTalk v1.5 relies on mmcv/mmpose/mmdet (DWPose) which break on
#   Python 3.12+ and PyTorch 2.6+. Isolating the 4090 renderer worker in a clean
#   Python 3.10 venv keeps MuseTalk rock-solid while the Mac orchestrator runs on
#   modern Python 3.12+.
#
# Usage (from the talking-head repo root on your Ubuntu RTX 4090 box):
#   bash scripts/setup_4090_musetalk.sh [target_dir]
#
# Default target_dir: ./vendor/musetalk-stack

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK_DIR="${1:-${REPO_ROOT}/vendor/musetalk-stack}"
VENV_DIR="${STACK_DIR}/.venv-py310"
MUSETALK_DIR="${STACK_DIR}/MuseTalk"

echo "==> Setting up MuseTalk 1.5 RTX 4090 renderer in: ${STACK_DIR}"
mkdir -p "${STACK_DIR}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on your Ubuntu RTX 4090 machine." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "WARNING: ffmpeg not found. Install with: sudo apt-get update && sudo apt-get install -y ffmpeg" >&2
fi

echo "==> Creating isolated Python 3.10 venv at ${VENV_DIR}"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.10 "${VENV_DIR}"
  PIP_INSTALL="uv pip install --python ${VENV_DIR}/bin/python"
else
  python3.10 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
  PIP_INSTALL="${VENV_DIR}/bin/pip install"
fi

echo "==> Cloning TMElyralab/MuseTalk into ${MUSETALK_DIR}"
if [ ! -d "${MUSETALK_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git "${MUSETALK_DIR}"
else
  echo "    (already cloned; skipping)"
fi

echo "==> Installing CUDA PyTorch + MuseTalk 1.5 dependencies"
# PyTorch 2.0.1 / 2.1.2 cu118 matches upstream MuseTalk + openmim mmcv wheels cleanly.
${PIP_INSTALL} "torch==2.0.1" "torchvision==0.15.2" "torchaudio==2.0.2" \
  --index-url https://download.pytorch.org/whl/cu118
${PIP_INSTALL} -r "${MUSETALK_DIR}/requirements.txt"
${PIP_INSTALL} --no-cache-dir -U openmim
"${VENV_DIR}/bin/mim" install mmengine
"${VENV_DIR}/bin/mim" install "mmcv==2.0.1"
"${VENV_DIR}/bin/mim" install "mmdet==3.1.0"
"${VENV_DIR}/bin/mim" install "mmpose==1.1.0"

echo "==> Installing talking-head renderer dependencies into the Py 3.10 venv"
${PIP_INSTALL} "fastapi>=0.115.0" "uvicorn[standard]>=0.32.0" "httpx>=0.28.0" \
  "websockets>=14.0" "pydantic>=2.10.0" "Pillow>=11.0.0" "soundfile>=0.12.1" \
  "tomli>=2.0.1" "huggingface_hub[cli]>=0.25.0"
${PIP_INSTALL} --no-deps -e "${REPO_ROOT}"

echo "==> Downloading MuseTalk v1.5 weights (MIT core + SD-VAE + Whisper + DWPose + BiSeNet)"
MODELS_DIR="${MUSETALK_DIR}/models"
mkdir -p "${MODELS_DIR}/musetalkV15" "${MODELS_DIR}/sd-vae" "${MODELS_DIR}/whisper" \
         "${MODELS_DIR}/dwpose" "${MODELS_DIR}/face-parse-bisent"

HF_CLI="${VENV_DIR}/bin/huggingface-cli"
"${HF_CLI}" download TMElyralab/MuseTalk \
  --include "musetalkV15/*" \
  --local-dir "${MODELS_DIR}"
"${HF_CLI}" download stabilityai/sd-vae-ft-mse \
  --include "config.json" "diffusion_pytorch_model.bin" \
  --local-dir "${MODELS_DIR}/sd-vae"
"${HF_CLI}" download openai/whisper-tiny \
  --include "config.json" "pytorch_model.bin" "preprocessor_config.json" \
  --local-dir "${MODELS_DIR}/whisper"
"${HF_CLI}" download yzd-v/DWPose \
  --include "dw-ll_ucoco_384.pth" \
  --local-dir "${MODELS_DIR}/dwpose"

if [ ! -f "${MODELS_DIR}/face-parse-bisent/79999_iter.pth" ]; then
  echo "    Downloading face-parse-bisent weights..."
  "${HF_CLI}" download ManyOtherFunctions/face-parse-bisent \
    --include "79999_iter.pth" "resnet18-5c106cde.pth" \
    --local-dir "${MODELS_DIR}/face-parse-bisent" || \
    echo "    NOTE: If face-parse-bisent download failed, talking-head-prep-avatar falls back to feathered elliptical masks automatically."
fi

cat <<EOF

===========================================================================
MuseTalk 1.5 RTX 4090 environment is ready!

1. Prep a 5-15s idle portrait loop MP4 (from MiniMax H3 or Gemini Omni 1.2):
   ${VENV_DIR}/bin/talking-head-prep-avatar \\
     --video /path/to/ms_sterling_idle.mp4 \\
     --out-dir ${STACK_DIR}/avatars/teacher \\
     --musetalk-repo ${MUSETALK_DIR}

   Inspect ${STACK_DIR}/avatars/teacher/preview_inpaint.jpg to confirm the face box.

2. Add these keys to talking-head.toml on this 4090 box:
   [renderer]
   host = "0.0.0.0"
   port = 8766
   backend = "musetalk"
   target_fps = 25
   musetalk_repo_dir = "${MUSETALK_DIR}"
   musetalk_avatar_dir = "${STACK_DIR}/avatars"
   musetalk_version = "v15"

3. Launch the 4090 renderer worker:
   ${VENV_DIR}/bin/talking-head-renderer --config talking-head.toml

4. On your Mac, verify all endpoints before opening the browser:
   uv run talking-head-check --config talking-head.toml --probe-tts
===========================================================================
EOF
