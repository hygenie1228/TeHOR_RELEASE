#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

SEG_DIR="${DATA_DIR}/segmentation"
SD21_DIR="${DATA_DIR}/stable-diffusion-2-1"
CLIP_DIR="${DATA_DIR}/clip-vit-large-patch14"

mkdir -p "${SEG_DIR}" "${SD21_DIR}" "${CLIP_DIR}"

echo "[1/5] Downloading GroundingDINO checkpoint..."
wget -c \
  -O "${SEG_DIR}/groundingdino_swint_ogc.pth" \
  "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"

echo "[2/5] Downloading SAM-HQ checkpoint..."
wget -c \
  -O "${SEG_DIR}/sam_hq_vit_h.pth" \
  "https://huggingface.co/lkeab/hq-sam/resolve/main/sam_hq_vit_h.pth"

echo "[3/5] Downloading Stable Diffusion 2.1..."
if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI is not installed."
  echo "Install it with: pip install -U \"huggingface_hub[cli]\""
  exit 1
fi

hf download "sd2-community/stable-diffusion-2-1" \
  --repo-type model \
  --local-dir "${SD21_DIR}"

echo "[4/5] Downloading CLIP ViT-L/14 checkpoint..."
hf download "openai/clip-vit-large-patch14" \
  --repo-type model \
  --local-dir "${CLIP_DIR}"

echo "[5/5] Downloading and extracting LHM prior model..."
LHM_ARCHIVE_URL="https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/LHM_prior_model.tar"
LHM_ARCHIVE_PATH="${ROOT_DIR}/LHM_prior_model.tar"

wget -c -O "${LHM_ARCHIVE_PATH}" "${LHM_ARCHIVE_URL}"
tar -xvf "${LHM_ARCHIVE_PATH}" -C "${ROOT_DIR}"

if [ -d "${ROOT_DIR}/pretrained_models" ]; then
  rm -rf "${DATA_DIR}/pretrained_models"
  mv "${ROOT_DIR}/pretrained_models" "${DATA_DIR}/"
fi

rm -rf "${ROOT_DIR}/gfpgan" "${DATA_DIR}/gfpgan"
rm -f "${LHM_ARCHIVE_PATH}"

echo "Download complete."
