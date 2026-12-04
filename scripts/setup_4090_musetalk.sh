#!/usr/bin/env bash
# Setup script for the RTX 4090 Ubuntu renderer worker using TMElyralab/MuseTalk v1.5
# on modern Python 3.14 + latest CUDA PyTorch (zero OpenMMLab / mmcv / mmpose).
#
# Why this works cleanly on Python 3.14:
#   - Live MuseTalk 1.5 inference only uses torch + diffusers + transformers + opencv.
#   - Offline avatar prep (`talking-head-prep-avatar`) uses OpenCV's built-in YuNet
#     face detector (~230 KB ONNX) instead of legacy mmcv/mmpose DWPose.
#
# Usage (from the talking-head repo root on your Ubuntu RTX 4090 box):
#   bash scripts/setup_4090_musetalk.sh [target_dir]
#   PYTHON_VERSION=3.14 CUDA_TAG=cu134 bash scripts/setup_4090_musetalk.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STACK_DIR="${1:-${REPO_ROOT}/vendor/musetalk-stack}"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
CUDA_TAG="${CUDA_TAG:-cu134}"
VENV_DIR="${STACK_DIR}/.venv"
MUSETALK_DIR="${STACK_DIR}/MuseTalk"

echo "==> Setting up MuseTalk 1.5 RTX 4090 renderer (Python ${PYTHON_VERSION}, ${CUDA_TAG}) in: ${STACK_DIR}"
mkdir -p "${STACK_DIR}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on your Ubuntu RTX 4090 machine." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "WARNING: ffmpeg not found. Install with: sudo apt-get update && sudo apt-get install -y ffmpeg" >&2
fi

echo "==> Preparing Python ${PYTHON_VERSION} venv at ${VENV_DIR}"
if command -v uv >/dev/null 2>&1; then
  if [ ! -x "${VENV_DIR}/bin/python" ]; then
    uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
  else
    echo "    (reusing existing venv at ${VENV_DIR})"
  fi
  PIP_INSTALL="uv pip install --python ${VENV_DIR}/bin/python"
else
  if [ ! -x "${VENV_DIR}/bin/python" ]; then
    "python${PYTHON_VERSION}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
  else
    echo "    (reusing existing venv at ${VENV_DIR})"
  fi
  PIP_INSTALL="${VENV_DIR}/bin/pip install"
fi

echo "==> Cloning TMElyralab/MuseTalk into ${MUSETALK_DIR}"
if [ ! -d "${MUSETALK_DIR}/.git" ]; then
  git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git "${MUSETALK_DIR}"
else
  echo "    (already cloned; skipping)"
fi

echo "==> Installing latest CUDA PyTorch (${CUDA_TAG}) for Python ${PYTHON_VERSION}"
if ! "${VENV_DIR}/bin/python" -c "import torch; assert '+${CUDA_TAG}' in torch.__version__ and torch.cuda.is_available()" >/dev/null 2>&1; then
  REINSTALL_FLAGS=""
  if command -v uv >/dev/null 2>&1; then
    REINSTALL_FLAGS="--reinstall-package torch --reinstall-package torchvision"
  else
    REINSTALL_FLAGS="--force-reinstall"
  fi
  if ! ${PIP_INSTALL} ${REINSTALL_FLAGS} torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"; then
    echo "    Stable ${CUDA_TAG} wheel unavailable for Python ${PYTHON_VERSION}; trying nightly/${CUDA_TAG}..."
    ${PIP_INSTALL} --pre ${REINSTALL_FLAGS} torch torchvision --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"
  fi
  ${PIP_INSTALL} torchaudio --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" --no-deps || true
fi

echo "==> Verifying CUDA PyTorch build (refusing silent +cpu fallback)"
"${VENV_DIR}/bin/python" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA not available — check CUDA_TAG or NVIDIA driver'"

echo "==> Installing clean MuseTalk 1.5 runtime + talking-head dependencies (no mmcv/mmpose)"
${PIP_INSTALL} \
  "diffusers>=0.32.0" \
  "transformers>=4.48.0" \
  "accelerate>=1.0.0" \
  "einops>=0.8.0" \
  "omegaconf>=2.3.0" \
  "opencv-python-headless>=4.10.0" \
  "soundfile>=0.13.0" \
  "librosa>=0.11.0" \
  "scipy>=1.14.0" \
  "huggingface_hub>=0.26.0"

${PIP_INSTALL} -e "${REPO_ROOT}"

echo "==> Downloading MuseTalk v1.5 weights + OpenCV YuNet face detector"
MODELS_DIR="${MUSETALK_DIR}/models"
mkdir -p "${MODELS_DIR}/musetalkV15" "${MODELS_DIR}/sd-vae" "${MODELS_DIR}/whisper" \
         "${MODELS_DIR}/yunet" "${MODELS_DIR}/face-parse-bisent"

HF_CLI="${VENV_DIR}/bin/hf"
if [ ! -x "${HF_CLI}" ]; then
  HF_CLI="${VENV_DIR}/bin/huggingface-cli"
fi

"${HF_CLI}" download TMElyralab/MuseTalk \
  --include "musetalkV15/*" \
  --local-dir "${MODELS_DIR}"
"${HF_CLI}" download stabilityai/sd-vae-ft-mse \
  config.json diffusion_pytorch_model.bin \
  --local-dir "${MODELS_DIR}/sd-vae"
"${HF_CLI}" download openai/whisper-tiny \
  config.json pytorch_model.bin preprocessor_config.json \
  --local-dir "${MODELS_DIR}/whisper"

if [ ! -f "${MODELS_DIR}/yunet/face_detection_yunet_2023mar.onnx" ]; then
  echo "    Downloading OpenCV YuNet face detector (~230 KB, MIT)..."
  curl -fsSL \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    -o "${MODELS_DIR}/yunet/face_detection_yunet_2023mar.onnx"
fi

if [ ! -f "${MODELS_DIR}/face-parse-bisent/79999_iter.pth" ]; then
  echo "    Downloading optional face-parse-bisent weights..."
  "${HF_CLI}" download ManyOtherFunctions/face-parse-bisent \
    79999_iter.pth resnet18-5c106cde.pth \
    --local-dir "${MODELS_DIR}/face-parse-bisent" || \
    echo "    NOTE: face-parse-bisent skipped; talking-head-prep-avatar falls back to feathered elliptical masks automatically."
fi

cat <<EOF

===========================================================================
MuseTalk 1.5 RTX 4090 environment (Python ${PYTHON_VERSION}) is ready!

1. Prep a 5-12s idle portrait loop MP4 (from MiniMax H3 or Gemini Omni 1.2):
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
