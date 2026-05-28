#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ln -sfn "${ROOT_DIR}/data/pretrained_models" "${ROOT_DIR}/thirdparties/LHM/pretrained_models"
ln -sfn "${ROOT_DIR}/thirdparties/LHM/pretrained_models/human_model_files" "${ROOT_DIR}/data/human_model_files"
rm -rf "${ROOT_DIR}/thirdparties/LHM/LHM/runners/infer"
cp -r "${ROOT_DIR}/engine/LHM/runners/infer" "${ROOT_DIR}/thirdparties/LHM/LHM/runners/infer"
rm -rf "${ROOT_DIR}/thirdparties/LHM/LHM/utils/hf_hub.py"
cp -r "${ROOT_DIR}/engine/LHM/utils/hf_hub.py" "${ROOT_DIR}/thirdparties/LHM/LHM/utils/hf_hub.py"