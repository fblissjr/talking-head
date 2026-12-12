#!/usr/bin/env bash
# Unified RTX 4090 (Linux / CUDA) setup for talking-head.
#
# Installs ONE clean Python 3.14 venv at ./.venv with latest CUDA PyTorch
# matching your local CUDA toolkit (auto-detected from nvcc, e.g. cu135 / cu134)
# and runtime dependencies for SoulX-FlashHead-1.3B Lite plus OpenCV YuNet face
# detection (used by Workshop media ingest).
#
# Zero legacy pins and zero source builds:
#   - Uses PyTorch built-in FlashAttention-2 / cuDNN SDPA (no flash-attn or xformers)
#   - Uses single-GPU shims in flashhead_backend.py (no xfuser / yunchang / gradio / mediapipe)
#   - Uses OpenCV built-in YuNet for Workshop face cropping (no mmcv / mmpose)
#
# Usage (from the talking-head repo root on your RTX 4090 box):
#   bash scripts/setup_4090.sh              # env + FlashHead Lite + YuNet
#   bash scripts/setup_4090.sh flashhead    # env + SoulX-FlashHead-1.3B Lite + YuNet
#   bash scripts/setup_4090.sh yunet        # env + OpenCV YuNet face detector only
#   bash scripts/setup_4090.sh portrait     # env + Grounding DINO tiny (Workshop portrait cropping)
#   bash scripts/setup_4090.sh speaker      # env + Wespeaker ResNet34-LM (Workshop second-voice check)
#   CUDA_TAG=cu134 bash scripts/setup_4090.sh flashhead
#   MODEL_STORE=/path/to/models bash scripts/setup_4090.sh
#
# MODEL_STORE (optional): keep model weights outside the repo. Each model goes to
# ${MODEL_STORE}/<name> (Hugging Face <org>_<repo> or opencv_yunet) and its repo path
# becomes a symlink to it, so talking-head.toml and the code keep using the local paths.
# Weights already in place are moved there on the first run with it set.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-all}"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

case "${TARGET}" in
  all|flashhead|yunet|portrait|speaker) ;;
  musetalk)
    echo "ERROR: MuseTalk 1.5 has been retired. Use: $0 [all|flashhead|yunet|portrait|speaker]" >&2
    exit 1
    ;;
  *)
    echo "Usage: $0 [all|flashhead|yunet|portrait|speaker]" >&2
    exit 1
    ;;
esac

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Run this script on your Linux CUDA machine." >&2
  exit 1
fi
echo "==> Detected GPU:"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

# Auto-detect local CUDA toolkit major.minor -> PyTorch wheel tag (e.g. 13.5 -> cu135)
if [ -z "${CUDA_TAG:-}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    _NVCC_VER="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' | head -n1)"
    CUDA_TAG="cu${_NVCC_VER/./}"
  else
    CUDA_TAG="cu134"
  fi
fi

echo "==> Preparing unified Python ${PYTHON_VERSION} venv at ${VENV_DIR} (PyTorch ${CUDA_TAG})"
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

echo "==> Ensuring latest CUDA PyTorch (${CUDA_TAG}) is installed"
if ! "${VENV_DIR}/bin/python" -c "import torch; assert '+${CUDA_TAG}' in torch.__version__ and torch.cuda.is_available()" >/dev/null 2>&1; then
  REINSTALL_FLAGS=""
  if command -v uv >/dev/null 2>&1; then
    REINSTALL_FLAGS="--reinstall-package torch --reinstall-package torchvision"
  else
    REINSTALL_FLAGS="--force-reinstall"
  fi
  if ! ${PIP_INSTALL} ${REINSTALL_FLAGS} torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"; then
    echo "    Stable ${CUDA_TAG} wheel unavailable for Python ${PYTHON_VERSION}; installing nightly/${CUDA_TAG}..."
    ${PIP_INSTALL} --pre ${REINSTALL_FLAGS} torch torchvision --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"
  fi
fi

echo "==> Installing talking-head + unified CUDA renderer + WebRTC AEC dependencies"
${PIP_INSTALL} -e "${REPO_ROOT}[renderer-cuda,webrtc]"

echo "==> Verifying CUDA PyTorch build (refusing silent +cpu fallback)"
"${VENV_DIR}/bin/python" -c "
import torch, torchvision, diffusers, transformers
print('    torch:       ', torch.__version__, 'cuda:', torch.version.cuda, 'cudnn:', torch.backends.cudnn.version())
print('    torchvision: ', torchvision.__version__)
print('    diffusers:   ', diffusers.__version__, 'transformers:', transformers.__version__)
assert torch.cuda.is_available(), 'CUDA unavailable after dependency install'
"

HF_CLI="${VENV_DIR}/bin/hf"
if [ ! -x "${HF_CLI}" ]; then
  HF_CLI="${VENV_DIR}/bin/huggingface-cli"
fi

MODEL_STORE="${MODEL_STORE:-}"
# Make sure a model folder exists at <vendor path>. With MODEL_STORE set, it lives at
# ${MODEL_STORE}/<name> with a symlink at <vendor path>; an existing real folder there is moved
# into the store first. Without MODEL_STORE, it is a plain folder as before.
model_dir() {
  local vendor_path="$1" store_name="$2"
  if [ -z "${MODEL_STORE}" ]; then
    mkdir -p "${vendor_path}"
    return
  fi
  local dest="${MODEL_STORE%/}/${store_name}"
  if [ -L "${vendor_path}" ]; then
    if [ "$(readlink -f "${vendor_path}")" != "$(readlink -f "${dest}" 2>/dev/null || echo "${dest}")" ]; then
      echo "    NOTE: ${vendor_path} already links to $(readlink "${vendor_path}"); leaving it" >&2
    fi
    mkdir -p "$(readlink -f "${vendor_path}")"
    return
  fi
  mkdir -p "${MODEL_STORE%/}"
  if [ -d "${vendor_path}" ]; then
    if [ -e "${dest}" ]; then
      echo "ERROR: both ${vendor_path} and ${dest} exist; merge them by hand, then re-run" >&2
      exit 1
    fi
    echo "    Moving ${vendor_path} -> ${dest}"
    mv -- "${vendor_path}" "${dest}"
  fi
  mkdir -p "${dest}" "$(dirname "${vendor_path}")"
  ln -s "${dest}" "${vendor_path}"
  echo "    ${vendor_path} -> ${dest}"
}

if [ "${TARGET}" = "all" ] || [ "${TARGET}" = "flashhead" ]; then
  FH_STACK="${REPO_ROOT}/vendor/flashhead-stack"
  FH_REPO="${FH_STACK}/SoulX-FlashHead"
  FH_CKPT="${FH_STACK}/checkpoints"
  mkdir -p "${FH_CKPT}"
  model_dir "${FH_CKPT}/SoulX-FlashHead-1_3B" "Soul-AILab_SoulX-FlashHead-1_3B"
  model_dir "${FH_CKPT}/wav2vec2-base-960h" "facebook_wav2vec2-base-960h"

  echo "==> Setting up SoulX-FlashHead-1.3B Lite in ${FH_STACK}"
  if [ ! -d "${FH_REPO}/.git" ]; then
    git clone --depth 1 https://github.com/Soul-AILab/SoulX-FlashHead.git "${FH_REPO}"
  else
    echo "    (SoulX-FlashHead already cloned; skipping)"
  fi
  "${HF_CLI}" download Soul-AILab/SoulX-FlashHead-1_3B \
    --local-dir "${FH_CKPT}/SoulX-FlashHead-1_3B"
  "${HF_CLI}" download facebook/wav2vec2-base-960h \
    --local-dir "${FH_CKPT}/wav2vec2-base-960h"
fi

if [ "${TARGET}" = "all" ] || [ "${TARGET}" = "flashhead" ] || [ "${TARGET}" = "yunet" ]; then
  YUNET_DIR="${REPO_ROOT}/models/yunet"
  echo "==> Setting up OpenCV YuNet face detector in ${YUNET_DIR}"
  model_dir "${YUNET_DIR}" "opencv_yunet"
  YUNET_FILE="face_detection_yunet_2026may.onnx"
  if [ ! -f "${YUNET_DIR}/${YUNET_FILE}" ]; then
    echo "    Downloading OpenCV YuNet face detector (~230 KB, MIT)..."
    curl -fsSL \
      "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/${YUNET_FILE}" \
      -o "${YUNET_DIR}/${YUNET_FILE}"
  else
    echo "    (${YUNET_FILE} already present; skipping)"
  fi
fi

if [ "${TARGET}" = "all" ] || [ "${TARGET}" = "portrait" ]; then
  GDINO_DIR="${REPO_ROOT}/models/IDEA-Research_grounding-dino-tiny"
  echo "==> Setting up the portrait face detector (Grounding DINO tiny, Apache-2.0) in ${GDINO_DIR}"
  model_dir "${GDINO_DIR}" "IDEA-Research_grounding-dino-tiny"
  "${HF_CLI}" download IDEA-Research/grounding-dino-tiny \
    --local-dir "${GDINO_DIR}" --exclude "pytorch_model.bin"
fi

if [ "${TARGET}" = "all" ] || [ "${TARGET}" = "speaker" ]; then
  SPEAKER_DIR="${REPO_ROOT}/models/Wespeaker_wespeaker-voxceleb-resnet34-LM"
  echo "==> Setting up the second-voice check (Wespeaker ResNet34-LM, CC-BY-4.0) in ${SPEAKER_DIR}"
  model_dir "${SPEAKER_DIR}" "Wespeaker_wespeaker-voxceleb-resnet34-LM"
  "${HF_CLI}" download Wespeaker/wespeaker-voxceleb-resnet34-LM \
    --local-dir "${SPEAKER_DIR}" --include "voxceleb_resnet34_LM.onnx" "config.yaml" "README.md"
fi

cat <<EOF

===========================================================================
talking-head RTX 4090 environment is ready in: ${VENV_DIR}

Launch the renderer worker (uses PyTorch built-in Flash/cuDNN SDPA):
  ${VENV_DIR}/bin/talking-head-renderer --config talking-head.toml

FlashHead Lite [renderer] keys:
  backend = "flashhead_lite"
  flashhead_repo_dir = "vendor/flashhead-stack/SoulX-FlashHead"
  flashhead_ckpt_dir = "vendor/flashhead-stack/checkpoints/SoulX-FlashHead-1_3B"
  flashhead_wav2vec_dir = "vendor/flashhead-stack/checkpoints/wav2vec2-base-960h"
  flashhead_portrait = "assets/uploads/portrait.jpg"
===========================================================================
EOF
